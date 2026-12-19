#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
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

        /// `residual` meta: bits 0-3 the typesize (1, 2, 4 or 8), plus these flags.
        constexpr inline uint8_t s_residual_fmap = 0x10;
        /// `residual` meta flag: fold the residuals as sign-magnitude ((|r| << 1) | sign) instead of zigzag.
        constexpr inline uint8_t s_residual_signmag = 0x20;
        /// `residual` meta flag: store the residuals as bit planes (see `to_planes_scalar`) instead of as elements.
        constexpr inline uint8_t s_residual_planes = 0x40;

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
            template <typename U, bool Fmap, bool Signmag>
            void planes_forward_scalar(const uint8_t* src, uint8_t* dest, const size_t length)
            {
                // ponytail: one scratch block per thread (blosc2's pool threads live for the process).
                thread_local std::vector<uint8_t> scratch;
                if (scratch.size() < length)
                {
                    scratch.resize(length);
                }
                residual_forward<U, Fmap, Signmag>(src, scratch.data(), length);
                const size_t n_main = length / sizeof(U) / s_plane_group * s_plane_group;
                to_planes_scalar(reinterpret_cast<const U*>(scratch.data()), dest, 0, n_main);
                std::memcpy(dest + n_main * sizeof(U), scratch.data() + n_main * sizeof(U), length - n_main * sizeof(U));
            }

            template <typename U, bool Fmap, bool Signmag>
            void planes_backward_scalar(const uint8_t* src, uint8_t* dest, const size_t length)
            {
                const size_t n_main = length / sizeof(U) / s_plane_group * s_plane_group;
                from_planes_scalar(src, reinterpret_cast<U*>(dest), 0, n_main);
                std::memcpy(dest + n_main * sizeof(U), src + n_main * sizeof(U), length - n_main * sizeof(U));
                residual_backward<U, Fmap, Signmag>(dest, dest, length);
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

            /// The residual codes of the 32 elements from `g`, as sizeof(U) vectors in element order.
            template <typename U, bool Fmap, bool Signmag>
            COMPRESSED_AVX2_TARGET void group_residuals(const U* in, const size_t g, std::array<__m256i, sizeof(U)>& e)
            {
                if constexpr (sizeof(U) == 1)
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

            template <typename U, bool Fmap, bool Signmag>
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
                        group_residuals<U, Fmap, Signmag>(in, t + q * s_plane_group, e);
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

            template <typename U, bool Fmap, bool Signmag>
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
                        if constexpr (sizeof(U) == 1)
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

            template <typename U, bool Fmap, bool Signmag>
            void planes_forward(const uint8_t* src, uint8_t* dest, const size_t length)
            {
#if defined(COMPRESSED_RESIDUAL_AVX2)
                if constexpr (sizeof(U) <= 4)
                {
                    if (has_avx2())
                    {
                        planes_forward_avx2<U, Fmap, Signmag>(src, dest, length);
                        return;
                    }
                }
#endif
                planes_forward_scalar<U, Fmap, Signmag>(src, dest, length);
            }

            template <typename U, bool Fmap, bool Signmag>
            void planes_backward(const uint8_t* src, uint8_t* dest, const size_t length)
            {
#if defined(COMPRESSED_RESIDUAL_AVX2)
                if constexpr (sizeof(U) <= 4)
                {
                    if (has_avx2())
                    {
                        planes_backward_avx2<U, Fmap, Signmag>(src, dest, length);
                        return;
                    }
                }
#endif
                planes_backward_scalar<U, Fmap, Signmag>(src, dest, length);
            }

            template <bool Forward, typename U>
            int residual_dispatch_flags(const uint8_t* src, uint8_t* dest, const size_t length, const uint8_t meta)
            {
                const bool fmap = (meta & s_residual_fmap) != 0;
                const bool signmag = (meta & s_residual_signmag) != 0;
                const bool planes = (meta & s_residual_planes) != 0;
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
