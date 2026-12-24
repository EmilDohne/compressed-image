/*
The kernels of our blosc2 filter that stores the difference of each element to the one before it, the residual.

The first element of a block is stored as the difference to 0, so each block can be decompressed on its own. Floating
point values are first mapped to integers of the same order. The sign of a residual is folded into its lowest bit so
that small residuals have no high bits set. The residuals can then be stored as bit planes, where all lowest bits come
first and all highest bits last. The higher planes of small residuals only hold zeros.

This is lossless for all values, including NaN, infinities and -0.0. The bytes past the last whole element are copied.

This header file includes the following:

map_value, unmap_value
    The mapping of floating point values to integers of the same order and its inverse.

fold, unfold
    Fold the sign of a residual into its lowest bit and its inverse.

residual_forward, residual_backward
    Compute the residuals of a block and its inverse.

planes_forward_scalar, planes_backward_scalar
    The same with the residuals stored as bit planes. The version for AVX2 is in residual_avx2.h.

meta_dispatch
    Calls a function template with the arguments stored in the meta byte of the filter.
*/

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

// The AVX2 kernels are always compiled on x86-64 and used if `has_avx2` returns true, independent of the compiler
// flags. gcc and clang need the target attribute on every function that uses AVX2 intrinsics.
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

#include "compressed/blosc2/detail/format.h"
#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace blosc2
    {
        namespace detail
        {
            /// The highest bit of an unsigned integer.
            template<typename U>
            constexpr U sign_bit = static_cast<U>(static_cast<U>(1) << (sizeof(U) * 8 - 1));

            /// Map the bits of a floating point value to an integer so that both have the same order. This sets the
            /// sign bit of positive values and flips all bits of negative ones.
            template<typename U>
            inline U fmap_forward(const U x)
            {
                const U negative = static_cast<U>(static_cast<U>(0) - static_cast<U>(x >> (sizeof(U) * 8 - 1)));
                return static_cast<U>(x ^ static_cast<U>(negative | sign_bit<U>));
            }

            /// The inverse of `fmap_forward`.
            template<typename U>
            inline U fmap_backward(const U m)
            {
                const U positive = static_cast<U>(static_cast<U>(m >> (sizeof(U) * 8 - 1)) - 1);
                return static_cast<U>(m ^ static_cast<U>(positive | sign_bit<U>));
            }

            /// `fmap_forward` if `Fmap` is set, otherwise the value itself.
            template<typename U, bool Fmap>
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

            /// The inverse of `map_value`.
            template<typename U, bool Fmap>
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

            /// Whether the cpu and OS support AVX2.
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
                    // The OS has to save the ymm registers (XCR0 bits 1 and 2).
                    if ((r[2] & osxsave) == 0 || (r[2] & avx) == 0 || (_xgetbv(0) & 6) != 6)
                    {
                        return false;
                    }
                    __cpuidex(r.data(), 7, 0);
                    return (r[1] & (1 << 5)) != 0;
#else
                    // This also checks that the OS saves the ymm registers.
                    __builtin_cpu_init();
                    return __builtin_cpu_supports("avx2") != 0;
#endif
                }();
                return value;
#else
                return false;
#endif
            }

            /// Move the sign of a residual to its lowest bit.
            ///
            /// \tparam Signmag Whether to store (|r| << 1) | sign. Otherwise this is zigzag, which stores 2r for
            ///                 positive and -2r - 1 for negative residuals.
            template<typename U, bool Signmag>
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

            /// The inverse of `fold`.
            template<typename U, bool Signmag>
            inline U unfold(const U u)
            {
                const U negative = static_cast<U>(static_cast<U>(0) - static_cast<U>(u & 1));
                const U magnitude = static_cast<U>(u >> 1);
                if constexpr (Signmag)
                {
                    // There is no negative zero, so 1 stands for the lowest integer whose magnitude does not fit.
                    const U r = static_cast<U>(static_cast<U>(magnitude ^ negative) - negative);
                    return static_cast<U>(r | (u == 1 ? sign_bit<U> : static_cast<U>(0)));
                }
                else
                {
                    return static_cast<U>(magnitude ^ negative);
                }
            }

#if defined(COMPRESSED_RESIDUAL_SSE2)
            /// The SSE2 operations for elements of 16 and 32 bits.
            template<typename U>
            struct sse2_lanes;

            template<>
            struct sse2_lanes<uint16_t>
            {
                static __m128i add(__m128i a, __m128i b)
                {
                    return _mm_add_epi16(a, b);
                }
                static __m128i sub(__m128i a, __m128i b)
                {
                    return _mm_sub_epi16(a, b);
                }
                static __m128i srl(__m128i a, int n)
                {
                    return _mm_srli_epi16(a, n);
                }
                static __m128i sra_sign(__m128i a)
                {
                    return _mm_srai_epi16(a, 15);
                }
                static __m128i sll1(__m128i a)
                {
                    return _mm_slli_epi16(a, 1);
                }
                static __m128i eq(__m128i a, __m128i b)
                {
                    return _mm_cmpeq_epi16(a, b);
                }
                static __m128i set1(uint16_t v)
                {
                    return _mm_set1_epi16(static_cast<short>(v));
                }
                /// The sum of each element and all before it in the vector.
                static __m128i scan(__m128i r)
                {
                    r = _mm_add_epi16(r, _mm_slli_si128(r, 2));
                    r = _mm_add_epi16(r, _mm_slli_si128(r, 4));
                    return _mm_add_epi16(r, _mm_slli_si128(r, 8));
                }
                /// The last element of the vector as all of its elements.
                static __m128i broadcast_last(__m128i r)
                {
                    const __m128i high = _mm_shufflehi_epi16(r, 0xFF);
                    return _mm_unpackhi_epi64(high, high);
                }
            };

            template<>
            struct sse2_lanes<uint32_t>
            {
                static __m128i add(__m128i a, __m128i b)
                {
                    return _mm_add_epi32(a, b);
                }
                static __m128i sub(__m128i a, __m128i b)
                {
                    return _mm_sub_epi32(a, b);
                }
                static __m128i srl(__m128i a, int n)
                {
                    return _mm_srli_epi32(a, n);
                }
                static __m128i sra_sign(__m128i a)
                {
                    return _mm_srai_epi32(a, 31);
                }
                static __m128i sll1(__m128i a)
                {
                    return _mm_slli_epi32(a, 1);
                }
                static __m128i eq(__m128i a, __m128i b)
                {
                    return _mm_cmpeq_epi32(a, b);
                }
                static __m128i set1(uint32_t v)
                {
                    return _mm_set1_epi32(static_cast<int>(v));
                }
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

            /// The functions above for a vector of elements.
            template<typename U, bool Fmap, bool Signmag>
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

            /// Compute the residuals of a block of `length` bytes. `src` and `dest` must not overlap.
            template<typename U, bool Fmap, bool Signmag>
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

            /// The inverse of `residual_forward`. `src` and `dest` may be the same.
            template<typename U, bool Fmap, bool Signmag>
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
                    // The sum within each vector plus the total of the previous ones.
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
            // Bit planes. The elements of all whole groups of 32 are stored as one row per bit starting with the lowest
            // one. The bit e % 8 of the byte e / 8 of a row belongs to the element e. The remaining elements follow
            // unchanged.
            // ##########################################################################

            constexpr size_t s_plane_group = 32;

            /// Store the elements from `first` on as bit planes.
            ///
            /// \param r      The elements of the block.
            /// \param dest   The bit planes of the block.
            /// \param first  The first element to store, a multiple of `s_plane_group`.
            /// \param n_main The number of elements of the block in whole groups.
            template<typename U>
            void to_planes_scalar(const U* r, uint8_t* dest, const size_t first, const size_t n_main)
            {
                const size_t row = n_main / 8;
                for (size_t g = first; g < n_main; g += s_plane_group)
                {
                    for (size_t b = 0; b < sizeof(U) * 8; ++b)
                    {
                        uint32_t plane = 0;
                        for (size_t e = 0; e < s_plane_group; ++e)
                        {
                            plane |= static_cast<uint32_t>((r[g + e] >> b) & 1u) << e;
                        }
                        std::memcpy(dest + b * row + g / 8, &plane, sizeof(plane));
                    }
                }
            }

            /// The inverse of `to_planes_scalar`.
            template<typename U>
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
                        uint32_t plane = 0;
                        std::memcpy(&plane, src + b * row + g / 8, sizeof(plane));
                        for (size_t e = 0; e < s_plane_group; ++e)
                        {
                            r[g + e] =
                                static_cast<U>(r[g + e] | static_cast<U>(static_cast<U>((plane >> e) & 1u) << b));
                        }
                    }
                }
            }

            /// Store a block of `length` bytes as bit planes, on any cpu.
            ///
            /// \tparam Delta Whether to store the residuals instead of the elements.
            template<typename U, bool Fmap, bool Signmag, bool Delta>
            void planes_forward_scalar(const uint8_t* src, uint8_t* dest, const size_t length)
            {
                const size_t n_main = length / sizeof(U) / s_plane_group * s_plane_group;
                if constexpr (!Delta)
                {
                    to_planes_scalar(reinterpret_cast<const U*>(src), dest, 0, n_main);
                    std::memcpy(dest + n_main * sizeof(U), src + n_main * sizeof(U), length - n_main * sizeof(U));
                }
                else
                {
                    thread_local std::vector<uint8_t> scratch;
                    if (scratch.size() < length)
                    {
                        scratch.resize(length);
                    }
                    residual_forward<U, Fmap, Signmag>(src, scratch.data(), length);
                    to_planes_scalar(reinterpret_cast<const U*>(scratch.data()), dest, 0, n_main);
                    std::memcpy(
                        dest + n_main * sizeof(U),
                        scratch.data() + n_main * sizeof(U),
                        length - n_main * sizeof(U));
                }
            }

            /// The inverse of `planes_forward_scalar`.
            template<typename U, bool Fmap, bool Signmag, bool Delta>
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

            /// Call `run.template operator()<U, Fmap, Signmag>()` with the arguments stored in the meta byte of the
            /// filter.
            ///
            /// \return false without calling it if `residual_meta` does not create this meta byte for any type.
            template<typename Run>
            bool meta_dispatch(const uint8_t meta, Run&& run)
            {
                switch (meta & (0x0f | s_residual_fmap | s_residual_signmag))
                {
                case 1:
                    run.template operator()<uint8_t, false, false>();
                    return true;
                case 2 | s_residual_signmag:
                    run.template operator()<uint16_t, false, true>();
                    return true;
                case 4 | s_residual_signmag:
                    run.template operator()<uint32_t, false, true>();
                    return true;
                case 2 | s_residual_fmap:
                    run.template operator()<uint16_t, true, false>();
                    return true;
                case 4 | s_residual_fmap | s_residual_signmag:
                    run.template operator()<uint32_t, true, true>();
                    return true;
                default:
                    return false;
                }
            }
        } // namespace detail
    } // namespace blosc2
} // namespace NAMESPACE_COMPRESSED_IMAGE
