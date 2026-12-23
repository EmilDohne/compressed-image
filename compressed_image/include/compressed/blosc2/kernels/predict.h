#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "compressed/blosc2/kernels/residual.h"
#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace blosc2
    {
        namespace detail
        {
            // ##########################################################################
            // 2D prediction: a pass over a whole chunk run by `compress_bytes` / `decompress` outside blosc2 (blosc2
            // filters only see one block), whose folded residuals blosc2 then stores with `residual`'s raw bit planes.
            // MED / LOCO-I from the left, upper and upper-left neighbours `Stride` apart (2: the same colour of a Bayer
            // mosaic), in the fmap domain for floats. The vertical prediction restarts every `s_predict_strip_rows`
            // rows (the first `Stride` rows of a strip predict from the left only), so strips decode in parallel; that
            // cost nothing in the lab (1024 mosaics, every cpu codec within +-0.3%). The chunk header records it in the
            // meta bytes of the unused filter slots (see `s_predict_meta`), which blosc2 ignores, under
            // `s_planes_filter_id`.
            // ##########################################################################

            constexpr size_t s_predict_strip_rows = 64;

            /// MED / LOCO-I: min(w, n) if nw >= max(w, n), max(w, n) if nw <= min(w, n), else w + n - nw (which then
            /// lies between them, so the modular sum is exact). Written as selects: branch-free scalar, and the forward
            /// row loop vectorizes.
            template<typename U>
            inline U med_predict(const U w, const U n, const U nw)
            {
                const U lo = w < n ? w : n;
                const U hi = w < n ? n : w;
                const U gradient = static_cast<U>(w + n - nw);
                const U upper = nw >= hi ? lo : gradient;
                return nw <= lo ? hi : upper;
            }

            /// The prediction of element `i` (row `r` of its strip, column `c`) from the mapped values `m`.
            template<typename U, size_t Stride, typename Map>
            inline U predict_at(
                const Map& m,
                const size_t i,
                const size_t width,
                const size_t strip_row,
                const size_t c)
            {
                if (strip_row < Stride)
                {
                    return c >= Stride ? m(i - Stride) : U{0};
                }
                if (c < Stride)
                {
                    return m(i - Stride * width);
                }
                return med_predict<U>(m(i - Stride), m(i - Stride * width), m(i - Stride * width - Stride));
            }

            /// Residuals of the rows [row_begin, row_end) of the `n` elements at `src` (rows of `width`, counted from
            /// the chunk start; `row_begin` a multiple of `s_predict_strip_rows`).
            template<typename U, bool Fmap, bool Signmag, size_t Stride>
            void predict_forward_rows(
                const U* src,
                U* dest,
                const size_t n,
                const size_t width,
                const size_t row_begin,
                const size_t row_end)
            {
                const auto m = [](const U x) { return map_value<U, Fmap>(x); };
                for (size_t r = row_begin; r < row_end; ++r)
                {
                    const size_t begin = r * width;
                    const size_t count = std::min(n, begin + width) - begin;
                    const U* row = src + begin;
                    U* out = dest + begin;
                    const size_t head = std::min(count, Stride);
                    if (r % s_predict_strip_rows < Stride)
                    {
                        for (size_t c = 0; c < head; ++c)
                        {
                            out[c] = fold<U, Signmag>(m(row[c]));
                        }
                        for (size_t c = Stride; c < count; ++c)
                        {
                            out[c] = fold<U, Signmag>(static_cast<U>(m(row[c]) - m(row[c - Stride])));
                        }
                        continue;
                    }
                    const U* up = row - Stride * width;
                    for (size_t c = 0; c < head; ++c)
                    {
                        out[c] = fold<U, Signmag>(static_cast<U>(m(row[c]) - m(up[c])));
                    }
                    // Restrict-qualified so the compiler vectorizes the loop (src and dest never overlap); it does not
                    // for bytes (promotion to int), so those take SSE2 16 at a time.
                    const U* __restrict cur = row;
                    const U* __restrict above = up;
                    U* __restrict res = out;
                    size_t c = Stride;
#if defined(__x86_64__) || defined(_M_X64)
                    if constexpr (sizeof(U) == 1 && !Fmap && !Signmag)
                    {
                        const __m128i zero = _mm_setzero_si128();
                        for (; c + 16 <= count; c += 16)
                        {
                            const auto load = [](const U* p)
                            { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); };
                            const __m128i west = load(cur + c - Stride);
                            const __m128i north = load(above + c);
                            const __m128i diagonal = load(above + c - Stride);
                            const __m128i lo = _mm_min_epu8(west, north);
                            const __m128i hi = _mm_max_epu8(west, north);
                            const __m128i gradient = _mm_sub_epi8(_mm_add_epi8(west, north), diagonal);
                            const __m128i above_hi = _mm_cmpeq_epi8(_mm_max_epu8(diagonal, hi), diagonal);
                            const __m128i below_lo = _mm_cmpeq_epi8(_mm_min_epu8(diagonal, lo), diagonal);
                            __m128i p = _mm_or_si128(_mm_and_si128(above_hi, lo), _mm_andnot_si128(above_hi, gradient));
                            p = _mm_or_si128(_mm_and_si128(below_lo, hi), _mm_andnot_si128(below_lo, p));
                            const __m128i residual = _mm_sub_epi8(load(cur + c), p);
                            const __m128i folded =
                                _mm_xor_si128(_mm_add_epi8(residual, residual), _mm_cmpgt_epi8(zero, residual));
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(res + c), folded);
                        }
                    }
#endif
                    for (; c < count; ++c)
                    {
                        const U p = med_predict<U>(m(cur[c - Stride]), m(above[c]), m(above[c - Stride]));
                        res[c] = fold<U, Signmag>(static_cast<U>(m(cur[c]) - p));
                    }
                }
            }

#if defined(COMPRESSED_RESIDUAL_AVX2)
#if defined(__GNUC__)
// std::array<__m128i, N> drops __m128i's alignment attribute from the template argument; the arrays live in registers.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-attributes"
#endif
            /// SSE4.1 operations on 16-byte vectors of U (1, 2 or 4 bytes) for `med_backward_simd`.
            template<typename U>
            struct med_lanes;

            template<>
            struct med_lanes<uint8_t>
            {
                COMPRESSED_AVX2_INLINE static __m128i min(const __m128i a, const __m128i b)
                {
                    return _mm_min_epu8(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i max(const __m128i a, const __m128i b)
                {
                    return _mm_max_epu8(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i eq(const __m128i a, const __m128i b)
                {
                    return _mm_cmpeq_epi8(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i add(const __m128i a, const __m128i b)
                {
                    return _mm_add_epi8(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i sub(const __m128i a, const __m128i b)
                {
                    return _mm_sub_epi8(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i lo(const __m128i a, const __m128i b)
                {
                    return _mm_unpacklo_epi8(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i hi(const __m128i a, const __m128i b)
                {
                    return _mm_unpackhi_epi8(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i set1(const uint8_t v)
                {
                    return _mm_set1_epi8(static_cast<char>(v));
                }
                COMPRESSED_AVX2_INLINE static __m128i half(const __m128i a)
                {
                    return _mm_and_si128(_mm_srli_epi16(a, 1), _mm_set1_epi8(0x7f));
                }
                template<int Lane>
                COMPRESSED_AVX2_INLINE static __m128i insert(const __m128i a, const uint8_t v)
                {
                    return _mm_insert_epi8(a, v, Lane);
                }
            };

            template<>
            struct med_lanes<uint16_t>
            {
                COMPRESSED_AVX2_INLINE static __m128i min(const __m128i a, const __m128i b)
                {
                    return _mm_min_epu16(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i max(const __m128i a, const __m128i b)
                {
                    return _mm_max_epu16(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i eq(const __m128i a, const __m128i b)
                {
                    return _mm_cmpeq_epi16(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i add(const __m128i a, const __m128i b)
                {
                    return _mm_add_epi16(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i sub(const __m128i a, const __m128i b)
                {
                    return _mm_sub_epi16(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i lo(const __m128i a, const __m128i b)
                {
                    return _mm_unpacklo_epi16(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i hi(const __m128i a, const __m128i b)
                {
                    return _mm_unpackhi_epi16(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i set1(const uint16_t v)
                {
                    return _mm_set1_epi16(static_cast<short>(v));
                }
                COMPRESSED_AVX2_INLINE static __m128i half(const __m128i a)
                {
                    return _mm_srli_epi16(a, 1);
                }
                template<int Lane>
                COMPRESSED_AVX2_INLINE static __m128i insert(const __m128i a, const uint16_t v)
                {
                    return _mm_insert_epi16(a, v, Lane);
                }
            };

            template<>
            struct med_lanes<uint32_t>
            {
                COMPRESSED_AVX2_INLINE static __m128i min(const __m128i a, const __m128i b)
                {
                    return _mm_min_epu32(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i max(const __m128i a, const __m128i b)
                {
                    return _mm_max_epu32(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i eq(const __m128i a, const __m128i b)
                {
                    return _mm_cmpeq_epi32(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i add(const __m128i a, const __m128i b)
                {
                    return _mm_add_epi32(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i sub(const __m128i a, const __m128i b)
                {
                    return _mm_sub_epi32(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i lo(const __m128i a, const __m128i b)
                {
                    return _mm_unpacklo_epi32(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i hi(const __m128i a, const __m128i b)
                {
                    return _mm_unpackhi_epi32(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m128i set1(const uint32_t v)
                {
                    return _mm_set1_epi32(static_cast<int>(v));
                }
                COMPRESSED_AVX2_INLINE static __m128i half(const __m128i a)
                {
                    return _mm_srli_epi32(a, 1);
                }
                template<int Lane>
                COMPRESSED_AVX2_INLINE static __m128i insert(const __m128i a, const uint32_t v)
                {
                    return _mm_insert_epi32(a, static_cast<int>(v), Lane);
                }
            };

            /// Transpose L x L elements held in L vectors: log2(L) rounds of interleaving vector i with i + L / 2.
            template<typename U>
            COMPRESSED_AVX2_INLINE void transpose_lanes(std::array<__m128i, 16 / sizeof(U)>& v)
            {
                using ops = med_lanes<U>;
                constexpr size_t lanes = 16 / sizeof(U);
                for (size_t round = 1; round < lanes; round *= 2)
                {
                    std::array<__m128i, lanes> out{};
                    for (size_t i = 0; i < lanes / 2; ++i)
                    {
                        out[2 * i] = ops::lo(v[i], v[i + lanes / 2]);
                        out[2 * i + 1] = ops::hi(v[i], v[i + lanes / 2]);
                    }
                    v = out;
                }
            }

            /// \brief The MED inverse of 16 / sizeof(U) rows at once, one row per lane: lane k works `k` columns behind
            /// lane k - 1, so at each step every lane's left, upper and upper-left neighbours are already decoded (the
            /// upper ones come from lane k - Stride a step or `Stride` steps earlier, lane < Stride's from `above`).
            ///
            /// Decodes columns [first, last) of the skewed tile range in place (mapped domain), tiles of `lanes` steps:
            /// residuals are loaded row-wise and transposed so a vector is one step. Lane k's row is `rows[k]`;
            /// `above[i]` is the row Stride - i above row 0. Requires first >= lanes - 1 + Stride and every row decoded
            /// left of the skew; returns the first step not done.
            template<typename U, bool Signmag, size_t Stride>
            COMPRESSED_AVX2_TARGET size_t med_backward_simd(
                const std::array<U*, 16 / sizeof(U)>& rows,
                const std::array<const U*, Stride>& above,
                const size_t first,
                const size_t width)
            {
                using ops = med_lanes<U>;
                constexpr size_t lanes = 16 / sizeof(U);
                const auto gather = [&](const size_t t, const bool north)
                {
                    std::array<U, lanes> v{};
                    for (size_t k = 0; k < lanes; ++k)
                    {
                        const U* row = north ? (k < Stride ? above[k] : rows[k - Stride]) : rows[k];
                        v[k] = row[t - k];
                    }
                    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(v.data()));
                };
                // History of the last Stride steps: values (the left neighbours) and north vectors (the upper-left).
                std::array<__m128i, Stride> values{};
                std::array<__m128i, Stride> norths{};
                for (size_t j = 0; j < Stride; ++j)
                {
                    values[j] = gather(first - Stride + j, false);
                    norths[j] = gather(first - Stride + j, true);
                }
                const __m128i one = ops::set1(1);
                const __m128i sign = ops::set1(static_cast<U>(sign_bit<U>));
                const __m128i zero = _mm_setzero_si128();
                size_t t0 = first;
                for (; t0 + lanes <= width; t0 += lanes)
                {
                    std::array<__m128i, lanes> tile{};
                    for (size_t k = 0; k < lanes; ++k)
                    {
                        tile[k] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[k] + t0 - k));
                    }
                    transpose_lanes<U>(tile);
                    for (size_t j = 0; j < lanes; ++j)
                    {
                        const size_t t = t0 + j;
                        const size_t slot = j % Stride;
                        __m128i north = _mm_slli_si128(values[slot], static_cast<int>(Stride * sizeof(U)));
                        north = ops::template insert<0>(north, above[0][t]);
                        if constexpr (Stride == 2)
                        {
                            north = ops::template insert<1>(north, above[1][t - 1]);
                        }
                        const __m128i left = values[slot];
                        const __m128i diagonal = norths[slot];
                        const __m128i low = ops::min(left, north);
                        const __m128i high = ops::max(left, north);
                        const __m128i gradient = ops::sub(ops::add(left, north), diagonal);
                        const __m128i above_high = ops::eq(ops::max(diagonal, high), diagonal);
                        const __m128i below_low = ops::eq(ops::min(diagonal, low), diagonal);
                        __m128i predicted = _mm_blendv_epi8(gradient, low, above_high);
                        predicted = _mm_blendv_epi8(predicted, high, below_low);
                        const __m128i code = tile[j];
                        const __m128i negative = ops::sub(zero, _mm_and_si128(code, one));
                        __m128i residual = _mm_xor_si128(ops::half(code), negative);
                        if constexpr (Signmag)
                        {
                            residual =
                                _mm_or_si128(ops::sub(residual, negative), _mm_and_si128(ops::eq(code, one), sign));
                        }
                        const __m128i value = ops::add(residual, predicted);
                        values[slot] = value;
                        norths[slot] = north;
                        tile[j] = value;
                    }
                    transpose_lanes<U>(tile);
                    for (size_t k = 0; k < lanes; ++k)
                    {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(rows[k] + t0 - k), tile[k]);
                    }
                }
                return t0;
            }

            /// AVX2 operations on 32-byte vectors of U for `med_backward_avx2`.
            template<typename U>
            struct med_lanes256;

            template<>
            struct med_lanes256<uint8_t>
            {
                COMPRESSED_AVX2_INLINE static __m256i min(const __m256i a, const __m256i b)
                {
                    return _mm256_min_epu8(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i max(const __m256i a, const __m256i b)
                {
                    return _mm256_max_epu8(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i eq(const __m256i a, const __m256i b)
                {
                    return _mm256_cmpeq_epi8(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i gt(const __m256i a, const __m256i b)
                {
                    return _mm256_cmpgt_epi8(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i add(const __m256i a, const __m256i b)
                {
                    return _mm256_add_epi8(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i sub(const __m256i a, const __m256i b)
                {
                    return _mm256_sub_epi8(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i set1(const int v)
                {
                    return _mm256_set1_epi8(static_cast<char>(v));
                }
                COMPRESSED_AVX2_INLINE static __m256i half(const __m256i a)
                {
                    return _mm256_and_si256(_mm256_srli_epi16(a, 1), _mm256_set1_epi8(0x7f));
                }
                /// MED as min(lo + (hi - nw), hi) in saturating arithmetic: the exact LOCO-I select with a 4-op chain.
                COMPRESSED_AVX2_INLINE static __m256i med(const __m256i w, const __m256i n, const __m256i nw)
                {
                    const __m256i lo = _mm256_min_epu8(w, n);
                    const __m256i hi = _mm256_max_epu8(w, n);
                    return _mm256_min_epu8(_mm256_adds_epu8(lo, _mm256_subs_epu8(hi, nw)), hi);
                }
            };

            template<>
            struct med_lanes256<uint16_t>
            {
                COMPRESSED_AVX2_INLINE static __m256i min(const __m256i a, const __m256i b)
                {
                    return _mm256_min_epu16(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i max(const __m256i a, const __m256i b)
                {
                    return _mm256_max_epu16(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i eq(const __m256i a, const __m256i b)
                {
                    return _mm256_cmpeq_epi16(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i gt(const __m256i a, const __m256i b)
                {
                    return _mm256_cmpgt_epi16(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i add(const __m256i a, const __m256i b)
                {
                    return _mm256_add_epi16(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i sub(const __m256i a, const __m256i b)
                {
                    return _mm256_sub_epi16(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i set1(const int v)
                {
                    return _mm256_set1_epi16(static_cast<short>(v));
                }
                COMPRESSED_AVX2_INLINE static __m256i half(const __m256i a)
                {
                    return _mm256_srli_epi16(a, 1);
                }
                /// MED as min(lo + (hi - nw), hi) in saturating arithmetic: the exact LOCO-I select with a 4-op chain.
                COMPRESSED_AVX2_INLINE static __m256i med(const __m256i w, const __m256i n, const __m256i nw)
                {
                    const __m256i lo = _mm256_min_epu16(w, n);
                    const __m256i hi = _mm256_max_epu16(w, n);
                    return _mm256_min_epu16(_mm256_adds_epu16(lo, _mm256_subs_epu16(hi, nw)), hi);
                }
            };

            template<>
            struct med_lanes256<uint32_t>
            {
                COMPRESSED_AVX2_INLINE static __m256i min(const __m256i a, const __m256i b)
                {
                    return _mm256_min_epu32(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i max(const __m256i a, const __m256i b)
                {
                    return _mm256_max_epu32(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i eq(const __m256i a, const __m256i b)
                {
                    return _mm256_cmpeq_epi32(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i gt(const __m256i a, const __m256i b)
                {
                    return _mm256_cmpgt_epi32(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i add(const __m256i a, const __m256i b)
                {
                    return _mm256_add_epi32(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i sub(const __m256i a, const __m256i b)
                {
                    return _mm256_sub_epi32(a, b);
                }
                COMPRESSED_AVX2_INLINE static __m256i set1(const int v)
                {
                    return _mm256_set1_epi32(v);
                }
                COMPRESSED_AVX2_INLINE static __m256i half(const __m256i a)
                {
                    return _mm256_srli_epi32(a, 1);
                }
                COMPRESSED_AVX2_INLINE static __m256i med(const __m256i w, const __m256i n, const __m256i nw)
                {
                    const __m256i lo = min(w, n);
                    const __m256i hi = max(w, n);
                    const __m256i gradient = sub(add(w, n), nw);
                    const __m256i predicted = _mm256_blendv_epi8(gradient, lo, eq(max(nw, hi), nw));
                    return _mm256_blendv_epi8(predicted, hi, eq(min(nw, lo), nw));
                }
            };

            /// The rows of `med_backward_avx2` per 128-bit half (and steps per tile).
            template<typename U>
            constexpr size_t s_med_half = 16 / sizeof(U);

            /// One step of `med_backward_avx2` (step t, history `value` / `north` of step t - Stride): returns the
            /// decoded values of the step's lanes from their residual codes.
            template<typename U, bool Signmag, size_t Stride>
            COMPRESSED_AVX2_INLINE __m256i med_step_avx2(
                __m256i& value,
                __m256i& north,
                const __m256i code,
                const std::array<const U*, Stride>& above,
                const size_t t,
                const bool head,
                const __m256i iota)
            {
                using ops = med_lanes256<U>;
                constexpr int shift = static_cast<int>(Stride * sizeof(U));
                uint64_t first_rows = 0;
                for (size_t i = 0; i < Stride; ++i)
                {
                    first_rows |= static_cast<uint64_t>(above[i][static_cast<ptrdiff_t>(t) - static_cast<ptrdiff_t>(i)])
                                  << (i * 8 * sizeof(U));
                }
                const __m256i carry = _mm256_permute2x128_si256(value, value, 0x08);
                const __m256i up = _mm256_or_si256(
                    _mm256_alignr_epi8(value, carry, 16 - shift),
                    _mm256_set_m128i(_mm_setzero_si128(), _mm_cvtsi64_si128(static_cast<long long>(first_rows))));
                __m256i left = value;
                __m256i diagonal = north;
                if (head)
                {
                    // Lanes at column < Stride (k > t - Stride) predict from north: MED(n, n, n) = n.
                    const __m256i first_columns =
                        ops::gt(iota, ops::set1(static_cast<int>(t) - static_cast<int>(Stride)));
                    left = _mm256_blendv_epi8(left, up, first_columns);
                    diagonal = _mm256_blendv_epi8(diagonal, up, first_columns);
                }
                const __m256i predicted = ops::med(left, up, diagonal);
                const __m256i one = ops::set1(1);
                const __m256i negative = ops::sub(_mm256_setzero_si256(), _mm256_and_si256(code, one));
                __m256i residual = _mm256_xor_si256(ops::half(code), negative);
                if constexpr (Signmag)
                {
                    residual = _mm256_or_si256(
                        ops::sub(residual, negative),
                        _mm256_and_si256(ops::eq(code, one), ops::set1(static_cast<int>(sign_bit<U>))));
                }
                value = ops::add(residual, predicted);
                north = up;
                return value;
            }

            /// \brief `med_backward_simd` on 256-bit vectors, 32 / sizeof(U) rows at once, and over every column: the
            /// skew's ragged edges run in the vector loop too (the scalar edges were as costly as the vectors on
            /// 1-2 K-wide rows). Each half of the rows is transposed with the 128-bit `transpose_lanes`.
            ///
            /// Lanes left of their row's start or right of its end compute garbage that no valid lane reads (columns <
            /// Stride take the north value, as `predict_at` does), and edge tiles store only their valid columns. Loads
            /// and blended stores reach up to `lanes` columns before a row and `lanes + half` after it, so every row
            /// pointer needs that much memory around it that no other thread writes and that is not changed between a
            /// tile's load and store: the rows of one strip, padded scratch rows for the last and the spare lanes.
            template<typename U, bool Signmag, size_t Stride>
            COMPRESSED_AVX2_TARGET void med_backward_avx2(
                const std::array<U*, 32 / sizeof(U)>& rows,
                const std::array<const U*, Stride>& above,
                const size_t width)
            {
                constexpr size_t half = s_med_half<U>;
                constexpr size_t lanes = 2 * half;
                const auto at = [](auto* row, const size_t t, const size_t k)
                { return row + static_cast<ptrdiff_t>(t) - static_cast<ptrdiff_t>(k); };
                std::array<U, lanes> iota_values{};
                for (size_t k = 0; k < lanes; ++k)
                {
                    iota_values[k] = static_cast<U>(k);
                }
                const __m256i iota = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(iota_values.data()));
                // 16 zero bytes, 16 set, 16 zero: windows of it mask the valid columns of an edge tile's row.
                alignas(16) static constexpr std::array<uint8_t, 48> window = {
                    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,
                    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0};
                __m256i value0 = _mm256_setzero_si256();
                __m256i north0 = _mm256_setzero_si256();
                [[maybe_unused]] __m256i value1 = _mm256_setzero_si256();
                [[maybe_unused]] __m256i north1 = _mm256_setzero_si256();
                const size_t steps = width + lanes - 1;
                const size_t head_steps = lanes - 1 + Stride;
                for (size_t t0 = 0; t0 < steps; t0 += half)
                {
                    std::array<__m128i, half> low{};
                    std::array<__m128i, half> high{};
                    for (size_t k = 0; k < half; ++k)
                    {
                        low[k] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(at(rows[k], t0, k)));
                        high[k] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(at(rows[half + k], t0, half + k)));
                    }
                    const bool edge = t0 < lanes || t0 + half > width;
                    const std::array<__m128i, half> low_in = low;
                    const std::array<__m128i, half> high_in = high;
                    transpose_lanes<U>(low);
                    transpose_lanes<U>(high);
                    const bool head = t0 < head_steps;
                    // Unrolled by Stride with the history in named locals: indexing an array of them by `j % Stride`
                    // kept the dependency chain in memory (store-forwarding on every step).
                    for (size_t j = 0; j < half; j += Stride)
                    {
                        {
                            const __m256i v = med_step_avx2<U, Signmag, Stride>(
                                value0,
                                north0,
                                _mm256_set_m128i(high[j], low[j]),
                                above,
                                t0 + j,
                                head,
                                iota);
                            low[j] = _mm256_castsi256_si128(v);
                            high[j] = _mm256_extracti128_si256(v, 1);
                        }
                        if constexpr (Stride == 2)
                        {
                            const __m256i v = med_step_avx2<U, Signmag, Stride>(
                                value1,
                                north1,
                                _mm256_set_m128i(high[j + 1], low[j + 1]),
                                above,
                                t0 + j + 1,
                                head,
                                iota);
                            low[j + 1] = _mm256_castsi256_si128(v);
                            high[j + 1] = _mm256_extracti128_si256(v, 1);
                        }
                    }
                    transpose_lanes<U>(low);
                    transpose_lanes<U>(high);
                    const auto store = [&](const size_t k, __m128i v, const __m128i original)
                    {
                        U* p = at(rows[k], t0, k);
                        if (edge)
                        {
                            // Valid elements e of this row: 0 <= t0 - k + e < width.
                            const auto clamp = [](const ptrdiff_t x)
                            { return std::clamp<ptrdiff_t>(x, 0, static_cast<ptrdiff_t>(half)); };
                            const ptrdiff_t lo = clamp(static_cast<ptrdiff_t>(k) - static_cast<ptrdiff_t>(t0)) *
                                                 static_cast<ptrdiff_t>(sizeof(U));
                            const ptrdiff_t hi = clamp(static_cast<ptrdiff_t>(width + k) - static_cast<ptrdiff_t>(t0)) *
                                                 static_cast<ptrdiff_t>(sizeof(U));
                            const __m128i from =
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(window.data() + 16 - lo));
                            const __m128i to =
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(window.data() + 32 - hi));
                            // SSE2 select (the mask bytes are 0 or 0xFF): a lambda does not inherit the avx2 target on
                            // gcc / clang, so `_mm_blendv_epi8` would not compile here.
                            const __m128i mask = _mm_and_si128(from, to);
                            v = _mm_or_si128(_mm_and_si128(mask, v), _mm_andnot_si128(mask, original));
                        }
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
                    };
                    for (size_t k = 0; k < half; ++k)
                    {
                        store(k, low[k], low_in[k]);
                        store(half + k, high[k], high_in[k]);
                    }
                }
            }
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif

            /// Inverse of `predict_forward_rows`, in place (`data` holds the residuals of the rows). Decodes in the
            /// mapped domain, then unmaps the rows, so `row_begin` must start a strip (`s_predict_strip_rows`). Each
            /// pixel depends on its left neighbour, so a row is one dependency chain; 4 rows run interleaved, each 2
            /// columns behind the one above, to keep several chains in flight.
            template<typename U, bool Fmap, bool Signmag, size_t Stride>
            void predict_backward_rows(
                U* data,
                const size_t n,
                const size_t width,
                const size_t row_begin,
                const size_t row_end)
            {
                constexpr size_t rows_per_group = 4;
                constexpr size_t lag = 2;
                const auto row_count = [&](const size_t r) { return std::min(n, (r + 1) * width) - r * width; };
                // One row on its own: first rows of a strip (left only), partial rows, leftover rows.
                const auto serial_row = [&](const size_t r)
                {
                    U* row = data + r * width;
                    const size_t count = row_count(r);
                    if (r % s_predict_strip_rows < Stride)
                    {
                        for (size_t c = 0; c < count; ++c)
                        {
                            row[c] =
                                static_cast<U>(unfold<U, Signmag>(row[c]) + (c >= Stride ? row[c - Stride] : U{0}));
                        }
                        return;
                    }
                    const U* up = row - Stride * width;
                    for (size_t c = 0; c < std::min(count, Stride); ++c)
                    {
                        row[c] = static_cast<U>(unfold<U, Signmag>(row[c]) + up[c]);
                    }
                    for (size_t c = Stride; c < count; ++c)
                    {
                        row[c] = static_cast<U>(
                            unfold<U, Signmag>(row[c]) + med_predict<U>(row[c - Stride], up[c], up[c - Stride]));
                    }
                };
                // `rows_per_group` full rows that all predict from above, row k `k * lag` columns behind row 0.
                const auto group = [&](const size_t r)
                {
                    std::array<std::array<U, Stride>, rows_per_group> left{};
                    const auto step = [&](const size_t k, const size_t c)
                    {
                        U* row = data + (r + k) * width;
                        const U* up = row - Stride * width;
                        const U predicted =
                            c < Stride ? up[c] : med_predict<U>(left[k][c % Stride], up[c], up[c - Stride]);
                        const U value = static_cast<U>(unfold<U, Signmag>(row[c]) + predicted);
                        row[c] = value;
                        left[k][c % Stride] = value;
                    };
                    const size_t skew = (rows_per_group - 1) * lag;
                    const size_t steady = std::max(skew + Stride, std::min(width, skew + Stride));
                    for (size_t t = 0; t < std::min(steady, width + skew); ++t)
                    {
                        for (size_t k = 0; k < rows_per_group; ++k)
                        {
                            if (t >= k * lag && t - k * lag < width)
                            {
                                step(k, t - k * lag);
                            }
                        }
                    }
                    // Unrolled over the rows with constant indices, so each row's left neighbours stay in registers.
                    std::array<U*, rows_per_group> rows{};
                    for (size_t k = 0; k < rows_per_group; ++k)
                    {
                        // Shifted so index t is the row's column t - k * lag.
                        rows[k] = data + (r + k) * width - k * lag;
                    }
                    const auto steady_step = [&]<size_t... K>(std::index_sequence<K...>, const size_t t)
                    {
                        (
                            [&]
                            {
                                U* row = rows[K];
                                const U* up = row - Stride * width;
                                const size_t lane = (t - K * lag) % Stride;
                                const U north = up[t];
                                const U value = static_cast<U>(
                                    unfold<U, Signmag>(row[t]) + med_predict<U>(left[K][lane], north, up[t - Stride]));
                                row[t] = value;
                                left[K][lane] = value;
                            }(),
                            ...);
                    };
                    for (size_t t = steady; t < width; ++t)
                    {
                        steady_step(std::make_index_sequence<rows_per_group>{}, t);
                    }
                    for (size_t t = std::max(steady, width); t < width + skew; ++t)
                    {
                        for (size_t k = 1; k < rows_per_group; ++k)
                        {
                            if (t - k * lag < width && t >= k * lag)
                            {
                                step(k, t - k * lag);
                            }
                        }
                    }
                };
#if defined(COMPRESSED_RESIDUAL_AVX2)
                // SIMD: one row per lane, `lanes` rows at once (fewer at a strip's end: the spare lanes run on a
                // scratch row and are discarded). Columns left of the skew and right of the last whole tile go scalar.
                constexpr size_t lanes = 16 / sizeof(U);
                constexpr size_t first = lanes - 1 + Stride;
                const bool simd = has_avx2() && width >= first + lanes;
                // ponytail: one scratch row per thread for the spare lanes, kept for the process.
                thread_local std::vector<U> spare;
                if (simd && spare.size() < width)
                {
                    spare.resize(width);
                }
                // AVX2: twice the lanes, every column in vectors. The last row of a group decodes in a padded copy (its
                // tail tiles would touch the next row, which may be another strip's), the spare lanes in a padded row.
                constexpr size_t wide = 2 * s_med_half<U>;
                constexpr size_t pad = wide + 2 * s_med_half<U>;
                const bool avx2 = simd && width >= 2 * wide + s_med_half<U>;
                // ponytail: two padded scratch rows per thread, kept for the process.
                thread_local std::vector<U> wide_spare;
                thread_local std::vector<U> wide_last;
                if (avx2 && wide_spare.size() < width + 2 * pad)
                {
                    wide_spare.resize(width + 2 * pad);
                    wide_last.resize(width + 2 * pad);
                }
                const auto scalar_columns = [&](const size_t r, const size_t begin, const size_t end)
                {
                    U* row = data + r * width;
                    const U* up = row - Stride * width;
                    for (size_t c = begin; c < end; ++c)
                    {
                        const U predicted = c < Stride ? up[c] : med_predict<U>(row[c - Stride], up[c], up[c - Stride]);
                        row[c] = static_cast<U>(unfold<U, Signmag>(row[c]) + predicted);
                    }
                };
#endif
                for (size_t r = row_begin; r < row_end;)
                {
                    const size_t strip_row = r % s_predict_strip_rows;
#if defined(COMPRESSED_RESIDUAL_AVX2)
                    if (avx2 && strip_row >= Stride)
                    {
                        size_t active = 0;
                        while (active < wide && r + active < row_end && strip_row + active < s_predict_strip_rows &&
                               row_count(r + active) == width)
                        {
                            ++active;
                        }
                        if (active > 1)
                        {
                            U* last = wide_last.data() + pad;
                            U* const last_row = data + (r + active - 1) * width;
                            std::copy_n(last_row, width, last);
                            std::array<U*, wide> rows{};
                            for (size_t k = 0; k < wide; ++k)
                            {
                                if (k + 1 < active)
                                {
                                    rows[k] = data + (r + k) * width;
                                }
                                else
                                {
                                    rows[k] = k + 1 == active ? last : wide_spare.data() + pad;
                                }
                            }
                            std::array<const U*, Stride> above{};
                            for (size_t i = 0; i < Stride; ++i)
                            {
                                above[i] = data + (r - Stride + i) * width;
                            }
                            med_backward_avx2<U, Signmag, Stride>(rows, above, width);
                            std::copy_n(last, width, last_row);
                            r += active;
                            continue;
                        }
                    }
                    if (simd && strip_row >= Stride)
                    {
                        size_t active = 0;
                        while (active < lanes && r + active < row_end && strip_row + active < s_predict_strip_rows &&
                               row_count(r + active) == width)
                        {
                            ++active;
                        }
                        if (active > 1)
                        {
                            std::array<U*, lanes> rows{};
                            for (size_t k = 0; k < lanes; ++k)
                            {
                                rows[k] = k < active ? data + (r + k) * width : spare.data();
                            }
                            std::array<const U*, Stride> above{};
                            for (size_t i = 0; i < Stride; ++i)
                            {
                                above[i] = data + (r - Stride + i) * width;
                            }
                            for (size_t k = 0; k < active; ++k)
                            {
                                scalar_columns(r + k, 0, first - k);
                            }
                            const size_t done = med_backward_simd<U, Signmag, Stride>(rows, above, first, width);
                            for (size_t k = 0; k < active; ++k)
                            {
                                scalar_columns(r + k, done - k, width);
                            }
                            r += active;
                            continue;
                        }
                    }
#endif
                    const size_t last = r + rows_per_group - 1;
                    if (strip_row >= Stride && last < row_end && strip_row + rows_per_group <= s_predict_strip_rows &&
                        row_count(last) == width && width > Stride)
                    {
                        group(r);
                        r += rows_per_group;
                    }
                    else
                    {
                        serial_row(r);
                        ++r;
                    }
                }
                if constexpr (Fmap)
                {
                    const size_t end = std::min(n, row_end * width);
                    for (size_t i = row_begin * width; i < end; ++i)
                    {
                        data[i] = unmap_value<U, Fmap>(data[i]);
                    }
                }
            }

            /// Runs `run.template operator()<U, Fmap, Signmag, Stride>()` for a `residual` meta byte (see
            /// `meta_dispatch`) and a predictor; false if either is unknown.
            template<typename Run>
            bool predict_dispatch(const uint8_t meta, const uint8_t predictor, Run&& run)
            {
                if (predictor != 1 && predictor != 2)
                {
                    return false;
                }
                return meta_dispatch(
                    meta,
                    [&]<typename U, bool Fmap, bool Signmag>()
                    {
                        if (predictor == 1)
                        {
                            run.template operator()<U, Fmap, Signmag, 1>();
                        }
                        else
                        {
                            run.template operator()<U, Fmap, Signmag, 2>();
                        }
                    });
            }
        } // namespace detail
    } // namespace blosc2
} // namespace NAMESPACE_COMPRESSED_IMAGE
