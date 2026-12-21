#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define COMPRESSED_RESIDUAL_SSE2 1
#endif

// x86-64 always compiles the AVX2 bit-plane kernels and picks them at runtime (`has_avx2`), so builds without
// /arch:AVX2 or -mavx2 (the wheels) get them too. gcc / clang need the target attribute on every function that uses
// AVX2 intrinsics; MSVC allows them anywhere.
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define COMPRESSED_RESIDUAL_AVX2 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define COMPRESSED_AVX2_TARGET
#define COMPRESSED_AVX2_INLINE __forceinline
#else
#define COMPRESSED_AVX2_TARGET __attribute__((target("avx2")))
#define COMPRESSED_AVX2_INLINE inline __attribute__((always_inline, target("avx2")))
#endif
#endif

#include "compressed/macros.h"

#include "blosc2.h"

namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace blosc2
    {
        // ##########################################################################
        // residual: a blosc2 user filter (runs per block on blosc2's thread pool)
        //
        // The cpu counterpart of the gpu 1D pipeline head `[fmap] + delta + signmag|zigzag` (CLAUDE.md finding #11),
        // fused into one pass. Each element becomes the sign-folded difference to its left neighbour inside the
        // block (the first one is taken against 0, so every block decodes on its own), with floats first mapped to
        // the monotonic integer order (fmap). With the `planes` flag the residuals are then stored as bit planes, so
        // small residuals leave the high planes all zero (the gpu pipelines' bitshuffle tail, done here because
        // blosc2's BITSHUFFLE doubled decode times).
        //
        // Bijective over all bit patterns (NaN payloads, +-Inf, -0.0, denormals, INT_MIN residuals); bytes past the
        // last whole element are copied. The filter id and the meta layout are part of the stored format: never
        // change their meaning, add a new id or meta bit instead.
        // ##########################################################################

        /// The blosc2 filter id of `residual` (the first user-defined id).
        constexpr inline uint8_t s_residual_filter_id = BLOSC2_USER_REGISTERED_FILTERS_START;
        /// The same filter under the next id, for chunks whose meta uses `s_residual_raw` or `s_predict_meta`: libraries
        /// before Dec 2026 do not register it, so blosc2 refuses such chunks there instead of decoding them wrongly.
        constexpr inline uint8_t s_planes_filter_id = BLOSC2_USER_REGISTERED_FILTERS_START + 1;
        /// Marks a chunk that stores the difference to its parent channel's chunk (cross-channel colour prediction,
        /// `cpu_chunk::parent`): ints c - p, floats fmap^-1(fmap(c) - fmap(p)). An identity filter in slot
        /// `s_colour_slot` (free in every pipeline we write): libraries before Dec 2026 do not register it, so blosc2
        /// refuses such chunks there instead of returning the differences.
        constexpr inline uint8_t s_colour_filter_id = BLOSC2_USER_REGISTERED_FILTERS_START + 2;
        constexpr inline int s_colour_slot = 3;

        /// `residual` meta: bits 0-3 the typesize (1, 2, 4 or 8), plus these flags.
        constexpr inline uint8_t s_residual_fmap = 0x10;
        /// `residual` meta flag: fold the residuals as sign-magnitude ((|r| << 1) | sign) instead of zigzag.
        constexpr inline uint8_t s_residual_signmag = 0x20;
        /// `residual` meta flag: store the residuals as bit planes (see `to_planes_scalar`) instead of as elements.
        constexpr inline uint8_t s_residual_planes = 0x40;
        /// `residual` meta flag (with `s_residual_planes`): store the values themselves as bit planes, no delta and no
        /// fold (fmap and signmag are ignored). Wins on sparse small integers (counting detectors) and noisy data where a
        /// delta doubles the noise. Only written under `s_planes_filter_id`.
        constexpr inline uint8_t s_residual_raw = 0x80;

        /// Filter slot whose meta byte names the 2D predictor of a chunk (`detail::predict_forward_rows`): 0 none, 1
        /// MED, 2 MED from neighbours 2 apart (Bayer mosaics). The slots before it hold the row width (little endian,
        /// 24 bits). Their filters are BLOSC_NOFILTER, so blosc2 itself ignores these bytes. Only read in chunks whose
        /// last filter is `s_planes_filter_id` (older chunks have zeros there).
        constexpr inline int s_predict_meta = 3;
        /// The 2D predictors (`s_predict_meta` values).
        constexpr inline uint8_t s_predict_none = 0;
        constexpr inline uint8_t s_predict_med = 1;
        constexpr inline uint8_t s_predict_bayer = 2;

        namespace detail
        {
            template <typename U>
            constexpr U sign_bit = static_cast<U>(static_cast<U>(1) << (sizeof(U) * 8 - 1));

            /// IEEE-754 order map: negative -> flip all bits, positive -> set the sign bit.
            template <typename U>
            inline U fmap_forward(const U x)
            {
                const U negative = static_cast<U>(static_cast<U>(0) - static_cast<U>(x >> (sizeof(U) * 8 - 1)));
                return static_cast<U>(x ^ static_cast<U>(negative | sign_bit<U>));
            }

            template <typename U>
            inline U fmap_backward(const U m)
            {
                const U positive = static_cast<U>(static_cast<U>(m >> (sizeof(U) * 8 - 1)) - 1);
                return static_cast<U>(m ^ static_cast<U>(positive | sign_bit<U>));
            }

            template <typename U, bool Fmap>
            inline U map_value(const U x)
            {
                if constexpr (Fmap)
                {
                    return fmap_forward(x);
                }
                else
                {
                    return x;
                }
            }

            template <typename U, bool Fmap>
            inline U unmap_value(const U m)
            {
                if constexpr (Fmap)
                {
                    return fmap_backward(m);
                }
                else
                {
                    return m;
                }
            }

            /// Whether this cpu and OS run AVX2 code (checked once).
            inline bool has_avx2()
            {
#if defined(COMPRESSED_RESIDUAL_AVX2)
                static const bool value = []
                {
#if defined(_MSC_VER) && !defined(__clang__)
                    std::array<int, 4> r{};
                    __cpuid(r.data(), 0);
                    if (r[0] < 7)
                    {
                        return false;
                    }
                    __cpuid(r.data(), 1);
                    constexpr int osxsave = 1 << 27;
                    constexpr int avx = 1 << 28;
                    // The OS must save the ymm registers (XCR0 bits 1 and 2).
                    if ((r[2] & osxsave) == 0 || (r[2] & avx) == 0 || (_xgetbv(0) & 6) != 6)
                    {
                        return false;
                    }
                    __cpuidex(r.data(), 7, 0);
                    return (r[1] & (1 << 5)) != 0;
#else
                    // libgcc / compiler-rt also check that the OS saves the ymm registers.
                    __builtin_cpu_init();
                    return __builtin_cpu_supports("avx2") != 0;
#endif
                }();
                return value;
#else
                return false;
#endif
            }

            template <typename U, bool Signmag>
            inline U fold(const U r)
            {
                const U negative = static_cast<U>(static_cast<U>(0) - static_cast<U>(r >> (sizeof(U) * 8 - 1)));
                if constexpr (Signmag)
                {
                    const U magnitude = static_cast<U>(static_cast<U>(r ^ negative) - negative);
                    return static_cast<U>(static_cast<U>(magnitude << 1) | static_cast<U>(negative & 1));
                }
                else
                {
                    return static_cast<U>(static_cast<U>(r << 1) ^ negative);
                }
            }

            template <typename U, bool Signmag>
            inline U unfold(const U u)
            {
                const U negative = static_cast<U>(static_cast<U>(0) - static_cast<U>(u & 1));
                const U magnitude = static_cast<U>(u >> 1);
                if constexpr (Signmag)
                {
                    // -magnitude for odd codes; code 1 (no negative zero) is INT_MIN.
                    const U r = static_cast<U>(static_cast<U>(magnitude ^ negative) - negative);
                    return static_cast<U>(r | (u == 1 ? sign_bit<U> : static_cast<U>(0)));
                }
                else
                {
                    return static_cast<U>(magnitude ^ negative);
                }
            }

#if defined(COMPRESSED_RESIDUAL_SSE2)
            /// SSE2 lane ops for 16- and 32-bit elements (8 / 4 per vector).
            template <typename U>
            struct sse2_lanes;

            template <>
            struct sse2_lanes<uint16_t>
            {
                static __m128i add(__m128i a, __m128i b) { return _mm_add_epi16(a, b); }
                static __m128i sub(__m128i a, __m128i b) { return _mm_sub_epi16(a, b); }
                static __m128i srl(__m128i a, int n) { return _mm_srli_epi16(a, n); }
                static __m128i sra_sign(__m128i a) { return _mm_srai_epi16(a, 15); }
                static __m128i sll1(__m128i a) { return _mm_slli_epi16(a, 1); }
                static __m128i eq(__m128i a, __m128i b) { return _mm_cmpeq_epi16(a, b); }
                static __m128i set1(uint16_t v) { return _mm_set1_epi16(static_cast<short>(v)); }
                /// Inclusive prefix sum inside the vector.
                static __m128i scan(__m128i r)
                {
                    r = _mm_add_epi16(r, _mm_slli_si128(r, 2));
                    r = _mm_add_epi16(r, _mm_slli_si128(r, 4));
                    return _mm_add_epi16(r, _mm_slli_si128(r, 8));
                }
                /// The last lane in every lane.
                static __m128i broadcast_last(__m128i r)
                {
                    const __m128i high = _mm_shufflehi_epi16(r, 0xFF);
                    return _mm_unpackhi_epi64(high, high);
                }
            };

            template <>
            struct sse2_lanes<uint32_t>
            {
                static __m128i add(__m128i a, __m128i b) { return _mm_add_epi32(a, b); }
                static __m128i sub(__m128i a, __m128i b) { return _mm_sub_epi32(a, b); }
                static __m128i srl(__m128i a, int n) { return _mm_srli_epi32(a, n); }
                static __m128i sra_sign(__m128i a) { return _mm_srai_epi32(a, 31); }
                static __m128i sll1(__m128i a) { return _mm_slli_epi32(a, 1); }
                static __m128i eq(__m128i a, __m128i b) { return _mm_cmpeq_epi32(a, b); }
                static __m128i set1(uint32_t v) { return _mm_set1_epi32(static_cast<int>(v)); }
                static __m128i scan(__m128i r)
                {
                    r = _mm_add_epi32(r, _mm_slli_si128(r, 4));
                    return _mm_add_epi32(r, _mm_slli_si128(r, 8));
                }
                static __m128i broadcast_last(__m128i r)
                {
                    return _mm_shuffle_epi32(r, 0xFF);
                }
            };

            /// The vector versions of fmap / fold / unfold above, bit for bit.
            template <typename U, bool Fmap, bool Signmag>
            struct sse2_residual
            {
                using L = sse2_lanes<U>;
                static constexpr int bits = sizeof(U) * 8;

                static __m128i map(__m128i x)
                {
                    if constexpr (Fmap)
                    {
                        return _mm_xor_si128(x, _mm_or_si128(L::sra_sign(x), L::set1(sign_bit<U>)));
                    }
                    else
                    {
                        return x;
                    }
                }

                static __m128i unmap(__m128i m)
                {
                    if constexpr (Fmap)
                    {
                        const __m128i positive = L::sub(L::srl(m, bits - 1), L::set1(1));
                        return _mm_xor_si128(m, _mm_or_si128(positive, L::set1(sign_bit<U>)));
                    }
                    else
                    {
                        return m;
                    }
                }

                static __m128i fold(__m128i r)
                {
                    const __m128i negative = L::sra_sign(r);
                    if constexpr (Signmag)
                    {
                        const __m128i magnitude = L::sub(_mm_xor_si128(r, negative), negative);
                        return _mm_or_si128(L::sll1(magnitude), L::srl(negative, bits - 1));
                    }
                    else
                    {
                        return _mm_xor_si128(L::sll1(r), negative);
                    }
                }

                static __m128i unfold(__m128i u)
                {
                    const __m128i one = L::set1(1);
                    const __m128i negative = L::sub(_mm_setzero_si128(), _mm_and_si128(u, one));
                    const __m128i magnitude = L::srl(u, 1);
                    if constexpr (Signmag)
                    {
                        const __m128i r = L::sub(_mm_xor_si128(magnitude, negative), negative);
                        return _mm_or_si128(r, _mm_and_si128(L::eq(u, one), L::set1(sign_bit<U>)));
                    }
                    else
                    {
                        return _mm_xor_si128(magnitude, negative);
                    }
                }
            };
#endif

            template <typename U, bool Fmap, bool Signmag>
            void residual_forward(const uint8_t* src, uint8_t* dest, const size_t length)
            {
                const size_t n = length / sizeof(U);
                const U* in = reinterpret_cast<const U*>(src);
                U* out = reinterpret_cast<U*>(dest);
                auto map = [](const U x)
                {
                    if constexpr (Fmap)
                    {
                        return fmap_forward(x);
                    }
                    else
                    {
                        return x;
                    }
                };
                if (n > 0)
                {
                    out[0] = fold<U, Signmag>(map(in[0]));
                }
                size_t i = 1;
#if defined(COMPRESSED_RESIDUAL_SSE2)
                if constexpr (sizeof(U) == 2 || sizeof(U) == 4)
                {
                    using V = sse2_residual<U, Fmap, Signmag>;
                    constexpr size_t lanes = 16 / sizeof(U);
                    for (; i + lanes <= n; i += lanes)
                    {
                        const __m128i cur = V::map(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i)));
                        const __m128i prev = V::map(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i - 1)));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), V::fold(V::L::sub(cur, prev)));
                    }
                }
#endif
                for (; i < n; ++i)
                {
                    out[i] = fold<U, Signmag>(static_cast<U>(map(in[i]) - map(in[i - 1])));
                }
                std::memcpy(dest + n * sizeof(U), src + n * sizeof(U), length - n * sizeof(U));
            }

            template <typename U, bool Fmap, bool Signmag>
            void residual_backward(const uint8_t* src, uint8_t* dest, const size_t length)
            {
                const size_t n = length / sizeof(U);
                const U* in = reinterpret_cast<const U*>(src);
                U* out = reinterpret_cast<U*>(dest);
                U acc = 0;
                size_t i = 0;
#if defined(COMPRESSED_RESIDUAL_SSE2)
                if constexpr (sizeof(U) == 2 || sizeof(U) == 4)
                {
                    // Prefix sum per vector plus the running total of the previous ones.
                    using V = sse2_residual<U, Fmap, Signmag>;
                    constexpr size_t lanes = 16 / sizeof(U);
                    __m128i carry = _mm_setzero_si128();
                    for (; i + lanes <= n; i += lanes)
                    {
                        const __m128i r = V::unfold(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i)));
                        const __m128i sum = V::L::add(V::L::scan(r), carry);
                        carry = V::L::broadcast_last(sum);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), V::unmap(sum));
                    }
                    acc = static_cast<U>(_mm_cvtsi128_si32(carry));
                }
#endif
                for (; i < n; ++i)
                {
                    acc = static_cast<U>(acc + unfold<U, Signmag>(in[i]));
                    if constexpr (Fmap)
                    {
                        out[i] = fmap_backward(acc);
                    }
                    else
                    {
                        out[i] = acc;
                    }
                }
                if (src != dest)
                {
                    std::memcpy(dest + n * sizeof(U), src + n * sizeof(U), length - n * sizeof(U));
                }
            }


            // ##########################################################################
            // Bit planes: the residuals of every whole group of 32 elements become sizeof(U) * 8 rows (one per bit,
            // least significant first) of n_main / 8 bytes; in a row, bit e % 8 of byte e / 8 is that bit of element e.
            // The elements past the last whole group follow as they are. Done here rather than with BLOSC_BITSHUFFLE:
            // blosc2's bit transpose mallocs per block and takes two passes, which doubled lz4 decode times.
            // ##########################################################################

            constexpr size_t s_plane_group = 32;

            template <typename U>
            void to_planes_scalar(const U* r, uint8_t* dest, const size_t first, const size_t n_main)
            {
                const size_t row = n_main / 8;
                for (size_t g = first; g < n_main; g += s_plane_group)
                {
                    for (size_t b = 0; b < sizeof(U) * 8; ++b)
                    {
                        uint32_t word = 0;
                        for (size_t e = 0; e < s_plane_group; ++e)
                        {
                            word |= static_cast<uint32_t>((r[g + e] >> b) & 1u) << e;
                        }
                        std::memcpy(dest + b * row + g / 8, &word, sizeof(word));
                    }
                }
            }

            template <typename U>
            void from_planes_scalar(const uint8_t* src, U* r, const size_t first, const size_t n_main)
            {
                const size_t row = n_main / 8;
                for (size_t g = first; g < n_main; g += s_plane_group)
                {
                    for (size_t e = 0; e < s_plane_group; ++e)
                    {
                        r[g + e] = 0;
                    }
                    for (size_t b = 0; b < sizeof(U) * 8; ++b)
                    {
                        uint32_t word = 0;
                        std::memcpy(&word, src + b * row + g / 8, sizeof(word));
                        for (size_t e = 0; e < s_plane_group; ++e)
                        {
                            r[g + e] = static_cast<U>(r[g + e] | static_cast<U>(static_cast<U>((word >> e) & 1u) << b));
                        }
                    }
                }
            }

            /// The scalar bit-plane pipeline (any cpu, any typesize): residuals into a scratch block, then planes.
            template <typename U, bool Fmap, bool Signmag, bool Delta>
            void planes_forward_scalar(const uint8_t* src, uint8_t* dest, const size_t length)
            {
                const size_t n_main = length / sizeof(U) / s_plane_group * s_plane_group;
                if constexpr (!Delta)
                {
                    to_planes_scalar(reinterpret_cast<const U*>(src), dest, 0, n_main);
                    std::memcpy(dest + n_main * sizeof(U), src + n_main * sizeof(U), length - n_main * sizeof(U));
                    return;
                }
                // ponytail: one scratch block per thread (blosc2's pool threads live for the process).
                thread_local std::vector<uint8_t> scratch;
                if (scratch.size() < length)
                {
                    scratch.resize(length);
                }
                residual_forward<U, Fmap, Signmag>(src, scratch.data(), length);
                to_planes_scalar(reinterpret_cast<const U*>(scratch.data()), dest, 0, n_main);
                std::memcpy(dest + n_main * sizeof(U), scratch.data() + n_main * sizeof(U), length - n_main * sizeof(U));
            }

            template <typename U, bool Fmap, bool Signmag, bool Delta>
            void planes_backward_scalar(const uint8_t* src, uint8_t* dest, const size_t length)
            {
                const size_t n_main = length / sizeof(U) / s_plane_group * s_plane_group;
                from_planes_scalar(src, reinterpret_cast<U*>(dest), 0, n_main);
                std::memcpy(dest + n_main * sizeof(U), src + n_main * sizeof(U), length - n_main * sizeof(U));
                if constexpr (Delta)
                {
                    residual_backward<U, Fmap, Signmag>(dest, dest, length);
                }
            }

#if defined(COMPRESSED_RESIDUAL_AVX2)
#if defined(__GNUC__)
// std::array<__m256i, N> drops __m256i's alignment attribute from the template argument; the arrays live in registers.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-attributes"
#endif
            // ##########################################################################
            // AVX2 kernels (x86-64, chosen at runtime): residuals and bit planes fused into one pass per 32-element
            // group, byte for byte the scalar format. Groups run in tiles of 16 (64 bytes of every plane row) through a
            // small local buffer: the rows of a 64 KB block are 4 KB apart, so touching every row per group evicted
            // them from L1 (they share one cache set) and cost 1.5-3.6x. Backward reads a tile's 64 bytes of every row in
            // place and turns 8 rows at a time into byte planes with register bit transposes (`byte_plane_from_bits`).
            // ##########################################################################

            constexpr size_t s_plane_tile = 16;

            /// Copies `groups` plane words of one row: one 64-byte line for a whole tile.
            COMPRESSED_AVX2_TARGET inline void copy_tile_row(uint8_t* dest, const uint8_t* src, const size_t groups)
            {
                if (groups == s_plane_tile)
                {
                    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
                    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dest), a);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dest + 32), b);
                }
                else
                {
                    std::memcpy(dest, src, groups * 4);
                }
            }

            /// AVX2 lane ops for 16- and 32-bit elements (16 / 8 per vector).
            template <typename U>
            struct avx2_lanes;

            template <>
            struct avx2_lanes<uint16_t>
            {
                COMPRESSED_AVX2_TARGET static __m256i add(__m256i a, __m256i b) { return _mm256_add_epi16(a, b); }
                COMPRESSED_AVX2_TARGET static __m256i sub(__m256i a, __m256i b) { return _mm256_sub_epi16(a, b); }
                COMPRESSED_AVX2_TARGET static __m256i srl_top(__m256i a) { return _mm256_srli_epi16(a, 15); }
                COMPRESSED_AVX2_TARGET static __m256i srl1(__m256i a) { return _mm256_srli_epi16(a, 1); }
                COMPRESSED_AVX2_TARGET static __m256i sra_sign(__m256i a) { return _mm256_srai_epi16(a, 15); }
                COMPRESSED_AVX2_TARGET static __m256i sll1(__m256i a) { return _mm256_slli_epi16(a, 1); }
                COMPRESSED_AVX2_TARGET static __m256i eq(__m256i a, __m256i b) { return _mm256_cmpeq_epi16(a, b); }
                COMPRESSED_AVX2_TARGET static __m256i set1(uint16_t v) { return _mm256_set1_epi16(static_cast<short>(v)); }
                /// Inclusive prefix sum over the 16 lanes.
                COMPRESSED_AVX2_TARGET static __m256i scan(__m256i r)
                {
                    r = _mm256_add_epi16(r, _mm256_slli_si256(r, 2));
                    r = _mm256_add_epi16(r, _mm256_slli_si256(r, 4));
                    r = _mm256_add_epi16(r, _mm256_slli_si256(r, 8));
                    // Add the low half's total to the high half.
                    const __m256i last = _mm256_shuffle_epi8(r, _mm256_set1_epi16(0x0F0E));
                    return _mm256_add_epi16(r, _mm256_permute2x128_si256(last, last, 0x08));
                }
                /// The last lane in every lane.
                COMPRESSED_AVX2_TARGET static __m256i broadcast_last(__m256i r)
                {
                    const __m256i pair = _mm256_permutevar8x32_epi32(r, _mm256_set1_epi32(7));
                    return _mm256_shuffle_epi8(pair, _mm256_set1_epi16(0x0302));
                }
            };

            template <>
            struct avx2_lanes<uint32_t>
            {
                COMPRESSED_AVX2_TARGET static __m256i add(__m256i a, __m256i b) { return _mm256_add_epi32(a, b); }
                COMPRESSED_AVX2_TARGET static __m256i sub(__m256i a, __m256i b) { return _mm256_sub_epi32(a, b); }
                COMPRESSED_AVX2_TARGET static __m256i srl_top(__m256i a) { return _mm256_srli_epi32(a, 31); }
                COMPRESSED_AVX2_TARGET static __m256i srl1(__m256i a) { return _mm256_srli_epi32(a, 1); }
                COMPRESSED_AVX2_TARGET static __m256i sra_sign(__m256i a) { return _mm256_srai_epi32(a, 31); }
                COMPRESSED_AVX2_TARGET static __m256i sll1(__m256i a) { return _mm256_slli_epi32(a, 1); }
                COMPRESSED_AVX2_TARGET static __m256i eq(__m256i a, __m256i b) { return _mm256_cmpeq_epi32(a, b); }
                COMPRESSED_AVX2_TARGET static __m256i set1(uint32_t v) { return _mm256_set1_epi32(static_cast<int>(v)); }
                COMPRESSED_AVX2_TARGET static __m256i scan(__m256i r)
                {
                    r = _mm256_add_epi32(r, _mm256_slli_si256(r, 4));
                    r = _mm256_add_epi32(r, _mm256_slli_si256(r, 8));
                    const __m256i last = _mm256_shuffle_epi32(r, 0xFF);
                    return _mm256_add_epi32(r, _mm256_permute2x128_si256(last, last, 0x08));
                }
                COMPRESSED_AVX2_TARGET static __m256i broadcast_last(__m256i r)
                {
                    return _mm256_permutevar8x32_epi32(r, _mm256_set1_epi32(7));
                }
            };

            /// The vector versions of fmap / fold / unfold, bit for bit.
            template <typename U, bool Fmap, bool Signmag>
            struct avx2_residual
            {
                using L = avx2_lanes<U>;

                COMPRESSED_AVX2_TARGET static __m256i map(__m256i x)
                {
                    if constexpr (Fmap)
                    {
                        return _mm256_xor_si256(x, _mm256_or_si256(L::sra_sign(x), L::set1(sign_bit<U>)));
                    }
                    else
                    {
                        return x;
                    }
                }

                COMPRESSED_AVX2_TARGET static __m256i unmap(__m256i m)
                {
                    if constexpr (Fmap)
                    {
                        const __m256i positive = L::sub(L::srl_top(m), L::set1(1));
                        return _mm256_xor_si256(m, _mm256_or_si256(positive, L::set1(sign_bit<U>)));
                    }
                    else
                    {
                        return m;
                    }
                }

                COMPRESSED_AVX2_TARGET static __m256i fold(__m256i r)
                {
                    const __m256i negative = L::sra_sign(r);
                    if constexpr (Signmag)
                    {
                        const __m256i magnitude = L::sub(_mm256_xor_si256(r, negative), negative);
                        return _mm256_or_si256(L::sll1(magnitude), L::srl_top(negative));
                    }
                    else
                    {
                        return _mm256_xor_si256(L::sll1(r), negative);
                    }
                }

                COMPRESSED_AVX2_TARGET static __m256i unfold(__m256i u)
                {
                    const __m256i one = L::set1(1);
                    const __m256i negative = L::sub(_mm256_setzero_si256(), _mm256_and_si256(u, one));
                    const __m256i magnitude = L::srl1(u);
                    if constexpr (Signmag)
                    {
                        const __m256i r = L::sub(_mm256_xor_si256(magnitude, negative), negative);
                        return _mm256_or_si256(r, _mm256_and_si256(L::eq(u, one), L::set1(sign_bit<U>)));
                    }
                    else
                    {
                        return _mm256_xor_si256(magnitude, negative);
                    }
                }
            };

            /// 32 elements (sizeof(U) vectors in element order) as sizeof(U) byte vectors in element order (vector j:
            /// byte j of every element).
            template <typename U>
            COMPRESSED_AVX2_TARGET void to_byte_planes(const std::array<__m256i, sizeof(U)>& e, std::array<__m256i, sizeof(U)>& p)
            {
                if constexpr (sizeof(U) == 1)
                {
                    p[0] = e[0];
                }
                else if constexpr (sizeof(U) == 2)
                {
                    const __m256i split = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
                                                           0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
                    const __m256i a0 = _mm256_shuffle_epi8(e[0], split);
                    const __m256i a1 = _mm256_shuffle_epi8(e[1], split);
                    p[0] = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(a0, a1), 0xD8);
                    p[1] = _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(a0, a1), 0xD8);
                }
                else
                {
                    const __m256i split = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
                                                           0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
                    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
                    const __m256i a0 = _mm256_shuffle_epi8(e[0], split);
                    const __m256i a1 = _mm256_shuffle_epi8(e[1], split);
                    const __m256i a2 = _mm256_shuffle_epi8(e[2], split);
                    const __m256i a3 = _mm256_shuffle_epi8(e[3], split);
                    const __m256i t0 = _mm256_unpacklo_epi32(a0, a1);
                    const __m256i t1 = _mm256_unpackhi_epi32(a0, a1);
                    const __m256i t2 = _mm256_unpacklo_epi32(a2, a3);
                    const __m256i t3 = _mm256_unpackhi_epi32(a2, a3);
                    p[0] = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t0, t2), order);
                    p[1] = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t0, t2), order);
                    p[2] = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t1, t3), order);
                    p[3] = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t1, t3), order);
                }
            }

            /// The residual codes of the 32 elements from `g` (without `Delta` the elements themselves), as sizeof(U)
            /// vectors in element order.
            template <typename U, bool Fmap, bool Signmag, bool Delta>
            COMPRESSED_AVX2_TARGET void group_residuals(const U* in, const size_t g, std::array<__m256i, sizeof(U)>& e)
            {
                if constexpr (!Delta)
                {
                    for (size_t k = 0; k < sizeof(U); ++k)
                    {
                        e[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + g + k * (32 / sizeof(U))));
                    }
                }
                else if constexpr (sizeof(U) == 1)
                {
                    // ponytail: 8-bit residuals stay scalar (AVX2 has no 8-bit shifts); only the planes are vectorised.
                    alignas(32) std::array<U, s_plane_group> r{};
                    for (size_t k = 0; k < s_plane_group; ++k)
                    {
                        const U prev = g + k == 0 ? U{0} : map_value<U, Fmap>(in[g + k - 1]);
                        r[k] = fold<U, Signmag>(static_cast<U>(map_value<U, Fmap>(in[g + k]) - prev));
                    }
                    e[0] = _mm256_load_si256(reinterpret_cast<const __m256i*>(r.data()));
                }
                else
                {
                    using V = avx2_residual<U, Fmap, Signmag>;
                    constexpr size_t lanes = 32 / sizeof(U);
                    for (size_t k = 0; k < sizeof(U); ++k)
                    {
                        const size_t i = g + k * lanes;
                        const __m256i cur = V::map(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i)));
                        __m256i prev{};
                        if (i == 0)
                        {
                            // The first element is taken against 0: shift the mapped vector up by one lane.
                            alignas(32) std::array<U, lanes + 1> shifted{};
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(shifted.data() + 1), cur);
                            prev = _mm256_load_si256(reinterpret_cast<const __m256i*>(shifted.data()));
                        }
                        else
                        {
                            prev = V::map(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i - 1)));
                        }
                        e[k] = V::fold(V::L::sub(cur, prev));
                    }
                }
            }

            template <typename U, bool Fmap, bool Signmag, bool Delta>
            COMPRESSED_AVX2_TARGET void planes_forward_avx2(const uint8_t* src, uint8_t* dest, const size_t length)
            {
                constexpr size_t bits = sizeof(U) * 8;
                const size_t n = length / sizeof(U);
                const size_t n_main = n / s_plane_group * s_plane_group;
                const size_t row = n_main / 8;
                const U* in = reinterpret_cast<const U*>(src);
                alignas(64) std::array<uint8_t, bits * s_plane_tile * 4> local{};
                for (size_t t = 0; t < n_main; t += s_plane_tile * s_plane_group)
                {
                    const size_t groups = std::min(s_plane_tile, (n_main - t) / s_plane_group);
                    for (size_t q = 0; q < groups; ++q)
                    {
                        std::array<__m256i, sizeof(U)> e{};
                        group_residuals<U, Fmap, Signmag, Delta>(in, t + q * s_plane_group, e);
                        std::array<__m256i, sizeof(U)> p{};
                        to_byte_planes<U>(e, p);
                        for (size_t j = 0; j < sizeof(U); ++j)
                        {
                            // movemask takes the top bit of every byte: bit 7 first, then shift the next one up.
                            __m256i v = p[j];
                            for (size_t s = 0; s < 8; ++s)
                            {
                                const auto word = static_cast<uint32_t>(_mm256_movemask_epi8(v));
                                std::memcpy(local.data() + (8 * j + 7 - s) * s_plane_tile * 4 + q * 4, &word, sizeof(word));
                                v = _mm256_add_epi8(v, v);
                            }
                        }
                    }
                    for (size_t b = 0; b < bits; ++b)
                    {
                        copy_tile_row(dest + b * row + t / 8, local.data() + b * s_plane_tile * 4, groups);
                    }
                }
                if constexpr (!Delta)
                {
                    std::memcpy(dest + n_main * sizeof(U), src + n_main * sizeof(U), length - n_main * sizeof(U));
                    return;
                }
                U* out = reinterpret_cast<U*>(dest);
                for (size_t i = n_main; i < n; ++i)
                {
                    const U prev = i == 0 ? U{0} : map_value<U, Fmap>(in[i - 1]);
                    out[i] = fold<U, Signmag>(static_cast<U>(map_value<U, Fmap>(in[i]) - prev));
                }
                std::memcpy(dest + n * sizeof(U), src + n * sizeof(U), length - n * sizeof(U));
            }

            /// One 8x8 bit-matrix transpose step over registers: swaps bits [s, 2s) of every byte in `a` with bits
            /// [0, s) of the same byte in `b` (`mask` = the low s bits of each 2s-bit field).
            template <int S>
            COMPRESSED_AVX2_INLINE void swap_bits(__m256i& a, __m256i& b, const __m256i mask)
            {
                // 16-bit shifts are fine: the mask drops the bits that crossed a byte.
                const __m256i t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(a, S), b), mask);
                b = _mm256_xor_si256(b, t);
                a = _mm256_xor_si256(a, _mm256_slli_epi16(t, S));
            }

            /// Byte j of 256 elements from their 8 plane rows (`rows` + k * `stride` = plane 8j + k, 32 bytes): 8x8 bit
            /// transposes across the registers (r<b> byte i = byte j of element 8i + b), then a byte interleave, written
            /// as 8 vectors of 32 elements to `out` + m * `out_stride` in the layout `from_byte_planes<U>` reads: element
            /// order, for 16-bit elements runs of 8 (lane 0: elements 0-7, 16-23) and for 32-bit ones runs of 4 (lane 0:
            /// elements 0-3, 8-11, 16-19, 24-27; lane 1 the others).
            template <typename U>
            COMPRESSED_AVX2_INLINE void byte_plane_from_bits(const uint8_t* rows, const size_t stride, uint8_t* out, const size_t out_stride)
            {
                __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows));
                __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + stride));
                __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + 2 * stride));
                __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + 3 * stride));
                __m256i r4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + 4 * stride));
                __m256i r5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + 5 * stride));
                __m256i r6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + 6 * stride));
                __m256i r7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + 7 * stride));
                const __m256i m4 = _mm256_set1_epi8(0x0F);
                swap_bits<4>(r0, r4, m4);
                swap_bits<4>(r1, r5, m4);
                swap_bits<4>(r2, r6, m4);
                swap_bits<4>(r3, r7, m4);
                const __m256i m2 = _mm256_set1_epi8(0x33);
                swap_bits<2>(r0, r2, m2);
                swap_bits<2>(r1, r3, m2);
                swap_bits<2>(r4, r6, m2);
                swap_bits<2>(r5, r7, m2);
                const __m256i m1 = _mm256_set1_epi8(0x55);
                swap_bits<1>(r0, r1, m1);
                swap_bits<1>(r2, r3, m1);
                swap_bits<1>(r4, r5, m1);
                swap_bits<1>(r6, r7, m1);
                // Per 128-bit lane, i = byte index of the rows: pairs of r0/r1 ... r6/r7 (lo: i 0-7, hi: i 8-15).
                const __m256i a0 = _mm256_unpacklo_epi8(r0, r1);
                const __m256i a1 = _mm256_unpackhi_epi8(r0, r1);
                const __m256i a2 = _mm256_unpacklo_epi8(r2, r3);
                const __m256i a3 = _mm256_unpackhi_epi8(r2, r3);
                const __m256i a4 = _mm256_unpacklo_epi8(r4, r5);
                const __m256i a5 = _mm256_unpackhi_epi8(r4, r5);
                const __m256i a6 = _mm256_unpacklo_epi8(r6, r7);
                const __m256i a7 = _mm256_unpackhi_epi8(r6, r7);
                // Runs of r0-r3 / r4-r7 for i 0-3, 4-7, 8-11, 12-15.
                const __m256i b0 = _mm256_unpacklo_epi16(a0, a2);
                const __m256i b1 = _mm256_unpackhi_epi16(a0, a2);
                const __m256i b2 = _mm256_unpacklo_epi16(a1, a3);
                const __m256i b3 = _mm256_unpackhi_epi16(a1, a3);
                const __m256i b4 = _mm256_unpacklo_epi16(a4, a6);
                const __m256i b5 = _mm256_unpackhi_epi16(a4, a6);
                const __m256i b6 = _mm256_unpacklo_epi16(a5, a7);
                const __m256i b7 = _mm256_unpackhi_epi16(a5, a7);
                if constexpr (sizeof(U) == 4)
                {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 0 * out_stride), _mm256_permute2x128_si256(b0, b4, 0x20));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 1 * out_stride), _mm256_permute2x128_si256(b1, b5, 0x20));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2 * out_stride), _mm256_permute2x128_si256(b2, b6, 0x20));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 3 * out_stride), _mm256_permute2x128_si256(b3, b7, 0x20));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 4 * out_stride), _mm256_permute2x128_si256(b0, b4, 0x31));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 5 * out_stride), _mm256_permute2x128_si256(b1, b5, 0x31));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 6 * out_stride), _mm256_permute2x128_si256(b2, b6, 0x31));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 7 * out_stride), _mm256_permute2x128_si256(b3, b7, 0x31));
                }
                else
                {
                    // c<x>: i = 2x, 2x + 1 in order (lane 1: 16 + 2x, 17 + 2x).
                    const __m256i c0 = _mm256_unpacklo_epi32(b0, b4);
                    const __m256i c1 = _mm256_unpackhi_epi32(b0, b4);
                    const __m256i c2 = _mm256_unpacklo_epi32(b1, b5);
                    const __m256i c3 = _mm256_unpackhi_epi32(b1, b5);
                    const __m256i c4 = _mm256_unpacklo_epi32(b2, b6);
                    const __m256i c5 = _mm256_unpackhi_epi32(b2, b6);
                    const __m256i c6 = _mm256_unpacklo_epi32(b3, b7);
                    const __m256i c7 = _mm256_unpackhi_epi32(b3, b7);
                    if constexpr (sizeof(U) == 2)
                    {
                        // 8-byte runs of i 4m, 4m + 2 | 4m + 1, 4m + 3.
                        const __m256i d0 = _mm256_unpacklo_epi64(c0, c1);
                        const __m256i d1 = _mm256_unpackhi_epi64(c0, c1);
                        const __m256i d2 = _mm256_unpacklo_epi64(c2, c3);
                        const __m256i d3 = _mm256_unpackhi_epi64(c2, c3);
                        const __m256i d4 = _mm256_unpacklo_epi64(c4, c5);
                        const __m256i d5 = _mm256_unpackhi_epi64(c4, c5);
                        const __m256i d6 = _mm256_unpacklo_epi64(c6, c7);
                        const __m256i d7 = _mm256_unpackhi_epi64(c6, c7);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 0 * out_stride), _mm256_permute2x128_si256(d0, d1, 0x20));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 1 * out_stride), _mm256_permute2x128_si256(d2, d3, 0x20));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2 * out_stride), _mm256_permute2x128_si256(d4, d5, 0x20));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 3 * out_stride), _mm256_permute2x128_si256(d6, d7, 0x20));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 4 * out_stride), _mm256_permute2x128_si256(d0, d1, 0x31));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 5 * out_stride), _mm256_permute2x128_si256(d2, d3, 0x31));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 6 * out_stride), _mm256_permute2x128_si256(d4, d5, 0x31));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 7 * out_stride), _mm256_permute2x128_si256(d6, d7, 0x31));
                    }
                    else
                    {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 0 * out_stride), _mm256_permute2x128_si256(c0, c1, 0x20));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 1 * out_stride), _mm256_permute2x128_si256(c2, c3, 0x20));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2 * out_stride), _mm256_permute2x128_si256(c4, c5, 0x20));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 3 * out_stride), _mm256_permute2x128_si256(c6, c7, 0x20));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 4 * out_stride), _mm256_permute2x128_si256(c0, c1, 0x31));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 5 * out_stride), _mm256_permute2x128_si256(c2, c3, 0x31));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 6 * out_stride), _mm256_permute2x128_si256(c4, c5, 0x31));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 7 * out_stride), _mm256_permute2x128_si256(c6, c7, 0x31));
                    }
                }
            }

            /// 32 elements (sizeof(U) vectors in element order) from their byte planes as `byte_plane_from_bits<U>`
            /// writes them.
            template <typename U>
            COMPRESSED_AVX2_TARGET void from_byte_planes(const std::array<__m256i, sizeof(U)>& p, std::array<__m256i, sizeof(U)>& e)
            {
                if constexpr (sizeof(U) == 1)
                {
                    e[0] = p[0];
                }
                else if constexpr (sizeof(U) == 2)
                {
                    // Runs of 8 (lane 0: elements 0-7, 16-23): interleaving in-lane gives 0-7 | 8-15 and 16-23 | 24-31.
                    e[0] = _mm256_unpacklo_epi8(p[0], p[1]);
                    e[1] = _mm256_unpackhi_epi8(p[0], p[1]);
                }
                else
                {
                    // Runs of 4: interleaving in-lane puts elements 0-3 | 4-7 into e[0], 8-11 | 12-15 into e[1], ...
                    const __m256i lo01 = _mm256_unpacklo_epi8(p[0], p[1]);
                    const __m256i lo23 = _mm256_unpacklo_epi8(p[2], p[3]);
                    const __m256i hi01 = _mm256_unpackhi_epi8(p[0], p[1]);
                    const __m256i hi23 = _mm256_unpackhi_epi8(p[2], p[3]);
                    e[0] = _mm256_unpacklo_epi16(lo01, lo23);
                    e[1] = _mm256_unpackhi_epi16(lo01, lo23);
                    e[2] = _mm256_unpacklo_epi16(hi01, hi23);
                    e[3] = _mm256_unpackhi_epi16(hi01, hi23);
                }
            }

            template <typename U, bool Fmap, bool Signmag, bool Delta>
            COMPRESSED_AVX2_TARGET void planes_backward_avx2(const uint8_t* src, uint8_t* dest, const size_t length)
            {
                constexpr size_t bits = sizeof(U) * 8;
                const size_t n = length / sizeof(U);
                const size_t n_main = n / s_plane_group * s_plane_group;
                const size_t row = n_main / 8;
                U* out = reinterpret_cast<U*>(dest);
                alignas(64) std::array<uint8_t, bits * s_plane_tile * 4> local{};
                // Byte planes of the tile: group q, byte j at (q * sizeof(U) + j) * 32.
                alignas(64) std::array<uint8_t, s_plane_tile * sizeof(U) * 32> bp{};
                __m256i carry = _mm256_setzero_si256();
                U acc = 0;
                for (size_t t = 0; t < n_main; t += s_plane_tile * s_plane_group)
                {
                    const size_t groups = std::min(s_plane_tile, (n_main - t) / s_plane_group);
                    // Whole tiles read the rows in place (one 64-byte run each); a partial one goes through `local`.
                    const uint8_t* rows = src + t / 8;
                    size_t stride = row;
                    if (groups < s_plane_tile)
                    {
                        local.fill(0);
                        for (size_t b = 0; b < bits; ++b)
                        {
                            std::memcpy(local.data() + b * s_plane_tile * 4, src + b * row + t / 8, groups * 4);
                        }
                        rows = local.data();
                        stride = s_plane_tile * 4;
                    }
                    for (size_t j = 0; j < sizeof(U); ++j)
                    {
                        // Smooth data leaves whole bytes of the residuals zero over a tile: skip their transposes.
                        __m256i any = _mm256_setzero_si256();
                        for (size_t k = 0; k < 8; ++k)
                        {
                            const uint8_t* line = rows + (8 * j + k) * stride;
                            any = _mm256_or_si256(any, _mm256_or_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(line)),
                                                                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(line + 32))));
                        }
                        for (size_t h = 0; h < 2; ++h)
                        {
                            uint8_t* dst = bp.data() + (8 * h * sizeof(U) + j) * 32;
                            if (_mm256_testz_si256(any, any))
                            {
                                for (size_t m = 0; m < 8; ++m)
                                {
                                    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + m * sizeof(U) * 32), _mm256_setzero_si256());
                                }
                            }
                            else
                            {
                                byte_plane_from_bits<U>(rows + 8 * j * stride + 32 * h, stride, dst, sizeof(U) * 32);
                            }
                        }
                    }
                    for (size_t q = 0; q < groups; ++q)
                    {
                        std::array<__m256i, sizeof(U)> p{};
                        for (size_t j = 0; j < sizeof(U); ++j)
                        {
                            p[j] = _mm256_load_si256(reinterpret_cast<const __m256i*>(bp.data() + (q * sizeof(U) + j) * 32));
                        }
                        std::array<__m256i, sizeof(U)> e{};
                        from_byte_planes<U>(p, e);
                        const size_t g = t + q * s_plane_group;
                        if constexpr (!Delta)
                        {
                            for (size_t k = 0; k < sizeof(U); ++k)
                            {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + g + k * (32 / sizeof(U))), e[k]);
                            }
                        }
                        else if constexpr (sizeof(U) == 1)
                        {
                            alignas(32) std::array<U, s_plane_group> r{};
                            _mm256_store_si256(reinterpret_cast<__m256i*>(r.data()), e[0]);
                            for (size_t k = 0; k < s_plane_group; ++k)
                            {
                                acc = static_cast<U>(acc + unfold<U, Signmag>(r[k]));
                                out[g + k] = unmap_value<U, Fmap>(acc);
                            }
                        }
                        else
                        {
                            using V = avx2_residual<U, Fmap, Signmag>;
                            constexpr size_t lanes = 32 / sizeof(U);
                            // Scans first, so the carry chain is one add per vector.
                            std::array<__m256i, sizeof(U)> sums{};
                            for (size_t k = 0; k < sizeof(U); ++k)
                            {
                                sums[k] = V::L::scan(V::unfold(e[k]));
                            }
                            for (size_t k = 0; k < sizeof(U); ++k)
                            {
                                const __m256i value = V::L::add(sums[k], carry);
                                carry = V::L::add(carry, V::L::broadcast_last(sums[k]));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + g + k * lanes), V::unmap(value));
                            }
                        }
                    }
                }
                if constexpr (!Delta)
                {
                    std::memcpy(dest + n_main * sizeof(U), src + n_main * sizeof(U), length - n_main * sizeof(U));
                    return;
                }
                if constexpr (sizeof(U) > 1)
                {
                    acc = static_cast<U>(_mm256_cvtsi256_si32(carry));
                }
                const U* in = reinterpret_cast<const U*>(src);
                for (size_t i = n_main; i < n; ++i)
                {
                    acc = static_cast<U>(acc + unfold<U, Signmag>(in[i]));
                    out[i] = unmap_value<U, Fmap>(acc);
                }
                std::memcpy(dest + n * sizeof(U), src + n * sizeof(U), length - n * sizeof(U));
            }
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif

            template <typename U, bool Fmap, bool Signmag, bool Delta = true>
            void planes_forward(const uint8_t* src, uint8_t* dest, const size_t length)
            {
#if defined(COMPRESSED_RESIDUAL_AVX2)
                if constexpr (sizeof(U) <= 4)
                {
                    if (has_avx2())
                    {
                        planes_forward_avx2<U, Fmap, Signmag, Delta>(src, dest, length);
                        return;
                    }
                }
#endif
                planes_forward_scalar<U, Fmap, Signmag, Delta>(src, dest, length);
            }

            template <typename U, bool Fmap, bool Signmag, bool Delta = true>
            void planes_backward(const uint8_t* src, uint8_t* dest, const size_t length)
            {
#if defined(COMPRESSED_RESIDUAL_AVX2)
                if constexpr (sizeof(U) <= 4)
                {
                    if (has_avx2())
                    {
                        planes_backward_avx2<U, Fmap, Signmag, Delta>(src, dest, length);
                        return;
                    }
                }
#endif
                planes_backward_scalar<U, Fmap, Signmag, Delta>(src, dest, length);
            }

            template <bool Forward, typename U>
            int residual_dispatch_flags(const uint8_t* src, uint8_t* dest, const size_t length, const uint8_t meta)
            {
                const bool fmap = (meta & s_residual_fmap) != 0;
                const bool signmag = (meta & s_residual_signmag) != 0;
                const bool planes = (meta & s_residual_planes) != 0;
                if (planes && (meta & s_residual_raw) != 0)
                {
                    if constexpr (Forward)
                    {
                        planes_forward<U, false, false, false>(src, dest, length);
                    }
                    else
                    {
                        planes_backward<U, false, false, false>(src, dest, length);
                    }
                    return BLOSC2_ERROR_SUCCESS;
                }
                auto run = [&]<bool F, bool S>()
                {
                    if constexpr (Forward)
                    {
                        if (planes)
                        {
                            planes_forward<U, F, S>(src, dest, length);
                        }
                        else
                        {
                            residual_forward<U, F, S>(src, dest, length);
                        }
                    }
                    else
                    {
                        if (planes)
                        {
                            planes_backward<U, F, S>(src, dest, length);
                        }
                        else
                        {
                            residual_backward<U, F, S>(src, dest, length);
                        }
                    }
                };
                if (fmap && signmag)
                {
                    run.template operator()<true, true>();
                }
                else if (fmap)
                {
                    run.template operator()<true, false>();
                }
                else if (signmag)
                {
                    run.template operator()<false, true>();
                }
                else
                {
                    run.template operator()<false, false>();
                }
                return BLOSC2_ERROR_SUCCESS;
            }

            /// Run `residual` over one buffer; the meta byte carries the typesize, since blosc2 hands the backward
            /// callback no typesize.
            template <bool Forward>
            int residual_run(const uint8_t* src, uint8_t* dest, const int32_t length, const uint8_t meta)
            {
                if (length < 0)
                {
                    return BLOSC2_ERROR_INVALID_PARAM;
                }
                if (length == 0)
                {
                    // Nothing to filter, and empty buffers may be null: memcpy(nullptr, nullptr, 0) is undefined.
                    return BLOSC2_ERROR_SUCCESS;
                }
                const auto bytes = static_cast<size_t>(length);
                switch (meta & 0x0f)
                {
                case 1: return residual_dispatch_flags<Forward, uint8_t>(src, dest, bytes, meta);
                case 2: return residual_dispatch_flags<Forward, uint16_t>(src, dest, bytes, meta);
                case 4: return residual_dispatch_flags<Forward, uint32_t>(src, dest, bytes, meta);
                case 8: return residual_dispatch_flags<Forward, uint64_t>(src, dest, bytes, meta);
                default: return BLOSC2_ERROR_INVALID_PARAM;
                }
            }

            inline int residual_forward_cb(const uint8_t* src, uint8_t* dest, int32_t length, uint8_t meta,
                                           blosc2_cparams* /* cparams */, uint8_t /* id */)
            {
                return residual_run<true>(src, dest, length, meta);
            }

            inline int residual_backward_cb(const uint8_t* src, uint8_t* dest, int32_t length, uint8_t meta,
                                            blosc2_dparams* /* dparams */, uint8_t /* id */)
            {
                return residual_run<false>(src, dest, length, meta);
            }

            /// `s_colour_filter_id`: a copy, the marker only makes older builds refuse the chunk.
            inline int colour_marker_cb(const uint8_t* src, uint8_t* dest, int32_t length, uint8_t /* meta */,
                                        blosc2_cparams* /* cparams */, uint8_t /* id */)
            {
                std::memcpy(dest, src, static_cast<size_t>(length));
                return 0;
            }

            inline int colour_backward_cb(const uint8_t* src, uint8_t* dest, int32_t length, uint8_t /* meta */,
                                          blosc2_dparams* /* dparams */, uint8_t /* id */)
            {
                std::memcpy(dest, src, static_cast<size_t>(length));
                return 0;
            }

            /// Register our user filters with blosc2 (idempotent); must run before anything is compressed or
            /// decompressed with them.
            inline void register_user_filters()
            {
                static char name[] = "compressed_residual";
                blosc2_filter filter{};
                filter.id = s_residual_filter_id;
                filter.name = name;
                filter.version = 1;
                filter.forward = &residual_forward_cb;
                filter.backward = &residual_backward_cb;
                blosc2_register_filter(&filter);
                static char planes_name[] = "compressed_planes";
                filter.id = s_planes_filter_id;
                filter.name = planes_name;
                blosc2_register_filter(&filter);
                static char colour_name[] = "compressed_colour";
                filter.id = s_colour_filter_id;
                filter.name = colour_name;
                filter.forward = &colour_marker_cb;
                filter.backward = &colour_backward_cb;
                blosc2_register_filter(&filter);
            }

            // ##########################################################################
            // 2D prediction: a pass over a whole chunk run by `compress_bytes` / `decompress` outside blosc2 (blosc2
            // filters only see one block), whose folded residuals blosc2 then stores with `residual`'s raw bit planes.
            // MED / LOCO-I from the left, upper and upper-left neighbours `Stride` apart (2: the same colour of a Bayer
            // mosaic), in the fmap domain for floats. The vertical prediction restarts every `s_predict_strip_rows` rows
            // (the first `Stride` rows of a strip predict from the left only), so strips decode in parallel; that cost
            // nothing in the lab (1024 mosaics, every cpu codec within +-0.3%). The chunk header records it in the meta
            // bytes of the unused filter slots (see `s_predict_meta`), which blosc2 ignores, under `s_planes_filter_id`.
            // ##########################################################################

            constexpr size_t s_predict_strip_rows = 64;

            /// MED / LOCO-I: min(w, n) if nw >= max(w, n), max(w, n) if nw <= min(w, n), else w + n - nw (which then
            /// lies between them, so the modular sum is exact). Written as selects: branch-free scalar, and the forward
            /// row loop vectorizes.
            template <typename U>
            inline U med_predict(const U w, const U n, const U nw)
            {
                const U lo = w < n ? w : n;
                const U hi = w < n ? n : w;
                const U gradient = static_cast<U>(w + n - nw);
                const U upper = nw >= hi ? lo : gradient;
                return nw <= lo ? hi : upper;
            }

            /// The prediction of element `i` (row `r` of its strip, column `c`) from the mapped values `m`.
            template <typename U, size_t Stride, typename Map>
            inline U predict_at(const Map& m, const size_t i, const size_t width, const size_t strip_row, const size_t c)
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

            /// Residuals of the rows [row_begin, row_end) of the `n` elements at `src` (rows of `width`, counted from the
            /// chunk start; `row_begin` a multiple of `s_predict_strip_rows`).
            template <typename U, bool Fmap, bool Signmag, size_t Stride>
            void predict_forward_rows(const U* src, U* dest, const size_t n, const size_t width, const size_t row_begin,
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
                    // Restrict-qualified so the compiler vectorizes the loop (src and dest never overlap); it does not for
                    // bytes (promotion to int), so those take SSE2 16 at a time.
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
                            const auto load = [](const U* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); };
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
                            const __m128i folded = _mm_xor_si128(_mm_add_epi8(residual, residual), _mm_cmpgt_epi8(zero, residual));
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
            template <typename U>
            struct med_lanes;

            template <>
            struct med_lanes<uint8_t>
            {
                COMPRESSED_AVX2_INLINE static __m128i min(const __m128i a, const __m128i b) { return _mm_min_epu8(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i max(const __m128i a, const __m128i b) { return _mm_max_epu8(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i eq(const __m128i a, const __m128i b) { return _mm_cmpeq_epi8(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i add(const __m128i a, const __m128i b) { return _mm_add_epi8(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i sub(const __m128i a, const __m128i b) { return _mm_sub_epi8(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i lo(const __m128i a, const __m128i b) { return _mm_unpacklo_epi8(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i hi(const __m128i a, const __m128i b) { return _mm_unpackhi_epi8(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i set1(const uint8_t v) { return _mm_set1_epi8(static_cast<char>(v)); }
                COMPRESSED_AVX2_INLINE static __m128i half(const __m128i a) { return _mm_and_si128(_mm_srli_epi16(a, 1), _mm_set1_epi8(0x7f)); }
                template <int Lane>
                COMPRESSED_AVX2_INLINE static __m128i insert(const __m128i a, const uint8_t v) { return _mm_insert_epi8(a, v, Lane); }
            };

            template <>
            struct med_lanes<uint16_t>
            {
                COMPRESSED_AVX2_INLINE static __m128i min(const __m128i a, const __m128i b) { return _mm_min_epu16(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i max(const __m128i a, const __m128i b) { return _mm_max_epu16(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i eq(const __m128i a, const __m128i b) { return _mm_cmpeq_epi16(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i add(const __m128i a, const __m128i b) { return _mm_add_epi16(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i sub(const __m128i a, const __m128i b) { return _mm_sub_epi16(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i lo(const __m128i a, const __m128i b) { return _mm_unpacklo_epi16(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i hi(const __m128i a, const __m128i b) { return _mm_unpackhi_epi16(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i set1(const uint16_t v) { return _mm_set1_epi16(static_cast<short>(v)); }
                COMPRESSED_AVX2_INLINE static __m128i half(const __m128i a) { return _mm_srli_epi16(a, 1); }
                template <int Lane>
                COMPRESSED_AVX2_INLINE static __m128i insert(const __m128i a, const uint16_t v) { return _mm_insert_epi16(a, v, Lane); }
            };

            template <>
            struct med_lanes<uint32_t>
            {
                COMPRESSED_AVX2_INLINE static __m128i min(const __m128i a, const __m128i b) { return _mm_min_epu32(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i max(const __m128i a, const __m128i b) { return _mm_max_epu32(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i eq(const __m128i a, const __m128i b) { return _mm_cmpeq_epi32(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i add(const __m128i a, const __m128i b) { return _mm_add_epi32(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i sub(const __m128i a, const __m128i b) { return _mm_sub_epi32(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i lo(const __m128i a, const __m128i b) { return _mm_unpacklo_epi32(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i hi(const __m128i a, const __m128i b) { return _mm_unpackhi_epi32(a, b); }
                COMPRESSED_AVX2_INLINE static __m128i set1(const uint32_t v) { return _mm_set1_epi32(static_cast<int>(v)); }
                COMPRESSED_AVX2_INLINE static __m128i half(const __m128i a) { return _mm_srli_epi32(a, 1); }
                template <int Lane>
                COMPRESSED_AVX2_INLINE static __m128i insert(const __m128i a, const uint32_t v) { return _mm_insert_epi32(a, static_cast<int>(v), Lane); }
            };

            /// Transpose L x L elements held in L vectors: log2(L) rounds of interleaving vector i with i + L / 2.
            template <typename U>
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
            /// residuals are loaded row-wise and transposed so a vector is one step. Lane k's row is `rows[k]`; `above[i]`
            /// is the row Stride - i above row 0. Requires first >= lanes - 1 + Stride and every row decoded left of the
            /// skew; returns the first step not done.
            template <typename U, bool Signmag, size_t Stride>
            COMPRESSED_AVX2_TARGET size_t med_backward_simd(const std::array<U*, 16 / sizeof(U)>& rows,
                                                            const std::array<const U*, Stride>& above, const size_t first,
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
                            residual = _mm_or_si128(ops::sub(residual, negative), _mm_and_si128(ops::eq(code, one), sign));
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
            template <typename U>
            struct med_lanes256;

            template <>
            struct med_lanes256<uint8_t>
            {
                COMPRESSED_AVX2_INLINE static __m256i min(const __m256i a, const __m256i b) { return _mm256_min_epu8(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i max(const __m256i a, const __m256i b) { return _mm256_max_epu8(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i eq(const __m256i a, const __m256i b) { return _mm256_cmpeq_epi8(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i gt(const __m256i a, const __m256i b) { return _mm256_cmpgt_epi8(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i add(const __m256i a, const __m256i b) { return _mm256_add_epi8(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i sub(const __m256i a, const __m256i b) { return _mm256_sub_epi8(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i set1(const int v) { return _mm256_set1_epi8(static_cast<char>(v)); }
                COMPRESSED_AVX2_INLINE static __m256i half(const __m256i a) { return _mm256_and_si256(_mm256_srli_epi16(a, 1), _mm256_set1_epi8(0x7f)); }
                /// MED as min(lo + (hi - nw), hi) in saturating arithmetic: the exact LOCO-I select with a 4-op chain.
                COMPRESSED_AVX2_INLINE static __m256i med(const __m256i w, const __m256i n, const __m256i nw)
                {
                    const __m256i lo = _mm256_min_epu8(w, n);
                    const __m256i hi = _mm256_max_epu8(w, n);
                    return _mm256_min_epu8(_mm256_adds_epu8(lo, _mm256_subs_epu8(hi, nw)), hi);
                }
            };

            template <>
            struct med_lanes256<uint16_t>
            {
                COMPRESSED_AVX2_INLINE static __m256i min(const __m256i a, const __m256i b) { return _mm256_min_epu16(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i max(const __m256i a, const __m256i b) { return _mm256_max_epu16(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i eq(const __m256i a, const __m256i b) { return _mm256_cmpeq_epi16(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i gt(const __m256i a, const __m256i b) { return _mm256_cmpgt_epi16(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i add(const __m256i a, const __m256i b) { return _mm256_add_epi16(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i sub(const __m256i a, const __m256i b) { return _mm256_sub_epi16(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i set1(const int v) { return _mm256_set1_epi16(static_cast<short>(v)); }
                COMPRESSED_AVX2_INLINE static __m256i half(const __m256i a) { return _mm256_srli_epi16(a, 1); }
                /// MED as min(lo + (hi - nw), hi) in saturating arithmetic: the exact LOCO-I select with a 4-op chain.
                COMPRESSED_AVX2_INLINE static __m256i med(const __m256i w, const __m256i n, const __m256i nw)
                {
                    const __m256i lo = _mm256_min_epu16(w, n);
                    const __m256i hi = _mm256_max_epu16(w, n);
                    return _mm256_min_epu16(_mm256_adds_epu16(lo, _mm256_subs_epu16(hi, nw)), hi);
                }
            };

            template <>
            struct med_lanes256<uint32_t>
            {
                COMPRESSED_AVX2_INLINE static __m256i min(const __m256i a, const __m256i b) { return _mm256_min_epu32(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i max(const __m256i a, const __m256i b) { return _mm256_max_epu32(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i eq(const __m256i a, const __m256i b) { return _mm256_cmpeq_epi32(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i gt(const __m256i a, const __m256i b) { return _mm256_cmpgt_epi32(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i add(const __m256i a, const __m256i b) { return _mm256_add_epi32(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i sub(const __m256i a, const __m256i b) { return _mm256_sub_epi32(a, b); }
                COMPRESSED_AVX2_INLINE static __m256i set1(const int v) { return _mm256_set1_epi32(v); }
                COMPRESSED_AVX2_INLINE static __m256i half(const __m256i a) { return _mm256_srli_epi32(a, 1); }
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
            template <typename U>
            constexpr size_t s_med_half = 16 / sizeof(U);

            /// One step of `med_backward_avx2` (step t, history `value` / `north` of step t - Stride): returns the
            /// decoded values of the step's lanes from their residual codes.
            template <typename U, bool Signmag, size_t Stride>
            COMPRESSED_AVX2_INLINE __m256i med_step_avx2(__m256i& value, __m256i& north, const __m256i code,
                                                         const std::array<const U*, Stride>& above, const size_t t,
                                                         const bool head, const __m256i iota)
            {
                using ops = med_lanes256<U>;
                constexpr int shift = static_cast<int>(Stride * sizeof(U));
                uint64_t first_rows = 0;
                for (size_t i = 0; i < Stride; ++i)
                {
                    first_rows |= static_cast<uint64_t>(above[i][static_cast<ptrdiff_t>(t) - static_cast<ptrdiff_t>(i)]) << (i * 8 * sizeof(U));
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
                    const __m256i first_columns = ops::gt(iota, ops::set1(static_cast<int>(t) - static_cast<int>(Stride)));
                    left = _mm256_blendv_epi8(left, up, first_columns);
                    diagonal = _mm256_blendv_epi8(diagonal, up, first_columns);
                }
                const __m256i predicted = ops::med(left, up, diagonal);
                const __m256i one = ops::set1(1);
                const __m256i negative = ops::sub(_mm256_setzero_si256(), _mm256_and_si256(code, one));
                __m256i residual = _mm256_xor_si256(ops::half(code), negative);
                if constexpr (Signmag)
                {
                    residual = _mm256_or_si256(ops::sub(residual, negative), _mm256_and_si256(ops::eq(code, one), ops::set1(static_cast<int>(sign_bit<U>))));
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
            template <typename U, bool Signmag, size_t Stride>
            COMPRESSED_AVX2_TARGET void med_backward_avx2(const std::array<U*, 32 / sizeof(U)>& rows,
                                                          const std::array<const U*, Stride>& above, const size_t width)
            {
                constexpr size_t half = s_med_half<U>;
                constexpr size_t lanes = 2 * half;
                const auto at = [](auto* row, const size_t t, const size_t k) { return row + static_cast<ptrdiff_t>(t) - static_cast<ptrdiff_t>(k); };
                std::array<U, lanes> iota_values{};
                for (size_t k = 0; k < lanes; ++k)
                {
                    iota_values[k] = static_cast<U>(k);
                }
                const __m256i iota = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(iota_values.data()));
                // 16 zero bytes, 16 set, 16 zero: windows of it mask the valid columns of an edge tile's row.
                alignas(16) static constexpr std::array<uint8_t, 48> window = {
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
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
                            const __m256i v = med_step_avx2<U, Signmag, Stride>(value0, north0, _mm256_set_m128i(high[j], low[j]),
                                                                                above, t0 + j, head, iota);
                            low[j] = _mm256_castsi256_si128(v);
                            high[j] = _mm256_extracti128_si256(v, 1);
                        }
                        if constexpr (Stride == 2)
                        {
                            const __m256i v = med_step_avx2<U, Signmag, Stride>(value1, north1, _mm256_set_m128i(high[j + 1], low[j + 1]),
                                                                                above, t0 + j + 1, head, iota);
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
                            const auto clamp = [](const ptrdiff_t x) { return std::clamp<ptrdiff_t>(x, 0, static_cast<ptrdiff_t>(half)); };
                            const ptrdiff_t lo = clamp(static_cast<ptrdiff_t>(k) - static_cast<ptrdiff_t>(t0)) * static_cast<ptrdiff_t>(sizeof(U));
                            const ptrdiff_t hi = clamp(static_cast<ptrdiff_t>(width + k) - static_cast<ptrdiff_t>(t0)) * static_cast<ptrdiff_t>(sizeof(U));
                            const __m128i from = _mm_loadu_si128(reinterpret_cast<const __m128i*>(window.data() + 16 - lo));
                            const __m128i to = _mm_loadu_si128(reinterpret_cast<const __m128i*>(window.data() + 32 - hi));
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

            /// Inverse of `predict_forward_rows`, in place (`data` holds the residuals of the rows). Decodes in the mapped
            /// domain, then unmaps the rows, so `row_begin` must start a strip (`s_predict_strip_rows`). Each pixel depends
            /// on its left neighbour, so a row is one dependency chain; 4 rows run interleaved, each 2 columns behind the
            /// one above, to keep several chains in flight.
            template <typename U, bool Fmap, bool Signmag, size_t Stride>
            void predict_backward_rows(U* data, const size_t n, const size_t width, const size_t row_begin, const size_t row_end)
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
                            row[c] = static_cast<U>(unfold<U, Signmag>(row[c]) + (c >= Stride ? row[c - Stride] : U{0}));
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
                        row[c] = static_cast<U>(unfold<U, Signmag>(row[c]) + med_predict<U>(row[c - Stride], up[c], up[c - Stride]));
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
                        const U predicted = c < Stride ? up[c] : med_predict<U>(left[k][c % Stride], up[c], up[c - Stride]);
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
                                const U value = static_cast<U>(unfold<U, Signmag>(row[t]) + med_predict<U>(left[K][lane], north, up[t - Stride]));
                                row[t] = value;
                                left[K][lane] = value;
                            }(),
                            ...
                        );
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
                // SIMD: one row per lane, `lanes` rows at once (fewer at a strip's end: the spare lanes run on a scratch
                // row and are discarded). Columns left of the skew and right of the last whole tile go scalar.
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
                        while (active < wide && r + active < row_end && strip_row + active < s_predict_strip_rows
                               && row_count(r + active) == width)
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
                        while (active < lanes && r + active < row_end && strip_row + active < s_predict_strip_rows
                               && row_count(r + active) == width)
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
                    if (strip_row >= Stride && last < row_end && strip_row + rows_per_group <= s_predict_strip_rows
                        && row_count(last) == width && width > Stride)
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

            /// Runs `run.template operator()<U, Fmap, Signmag>()` for the `residual` meta bytes `residual_meta` writes
            /// (typesize 1, 2 or 4; fmap with 2 and 4); false for any other.
            template <typename Run>
            bool meta_dispatch(const uint8_t meta, Run&& run)
            {
                switch (meta & (0x0f | s_residual_fmap | s_residual_signmag))
                {
                case 1: run.template operator()<uint8_t, false, false>(); return true;
                case 2 | s_residual_signmag: run.template operator()<uint16_t, false, true>(); return true;
                case 4 | s_residual_signmag: run.template operator()<uint32_t, false, true>(); return true;
                case 2 | s_residual_fmap: run.template operator()<uint16_t, true, false>(); return true;
                case 4 | s_residual_fmap | s_residual_signmag: run.template operator()<uint32_t, true, true>(); return true;
                default: return false;
                }
            }

            /// Runs `run.template operator()<U, Fmap, Signmag, Stride>()` for a `residual` meta byte (see
            /// `meta_dispatch`) and a predictor; false if either is unknown.
            template <typename Run>
            bool predict_dispatch(const uint8_t meta, const uint8_t predictor, Run&& run)
            {
                if (predictor != 1 && predictor != 2)
                {
                    return false;
                }
                return meta_dispatch(meta, [&]<typename U, bool Fmap, bool Signmag>()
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

        /// The `residual` meta byte for elements of type T: bit planes; fmap for floats; signmag except for 8-bit data
        /// and native half, where zigzag measured equal or better (finding #11).
        template <typename T>
        constexpr uint8_t residual_meta()
        {
            constexpr bool is_float = !std::is_integral_v<T>;
            constexpr bool zigzag = sizeof(T) == 1 || (is_float && sizeof(T) == 2);
            return static_cast<uint8_t>(sizeof(T) | s_residual_planes | (is_float ? s_residual_fmap : 0)
                                        | (zigzag ? 0 : s_residual_signmag));
        }
    } // namespace blosc2
} // NAMESPACE_COMPRESSED_IMAGE
