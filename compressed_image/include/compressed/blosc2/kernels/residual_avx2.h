/*
The kernels of residual.h that store the residuals as bit planes, for cpus with AVX2. The result is the same as that of
`planes_forward_scalar` and `planes_backward_scalar`.
*/

#pragma once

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
#if defined(COMPRESSED_RESIDUAL_AVX2)
#if defined(__GNUC__)
// gcc warns that std::array<__m256i, N> ignores the alignment of __m256i, which is not needed here.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-attributes"
#endif
            /// The number of groups that are processed together. These take up 64 bytes in each row of the bit planes,
            /// which is a cache line. The rows are far apart, so writing them for each group on its own would be a lot
            /// slower.
            constexpr size_t s_plane_tile = 16;

            /// Copy the 4 bytes of each of the `groups` in a row of the bit planes.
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

            /// The AVX2 operations for elements of 16 and 32 bits.
            template<typename U>
            struct avx2_lanes;

            template<>
            struct avx2_lanes<uint16_t>
            {
                COMPRESSED_AVX2_TARGET static __m256i add(__m256i a, __m256i b)
                {
                    return _mm256_add_epi16(a, b);
                }
                COMPRESSED_AVX2_TARGET static __m256i sub(__m256i a, __m256i b)
                {
                    return _mm256_sub_epi16(a, b);
                }
                COMPRESSED_AVX2_TARGET static __m256i srl_top(__m256i a)
                {
                    return _mm256_srli_epi16(a, 15);
                }
                COMPRESSED_AVX2_TARGET static __m256i srl1(__m256i a)
                {
                    return _mm256_srli_epi16(a, 1);
                }
                COMPRESSED_AVX2_TARGET static __m256i sra_sign(__m256i a)
                {
                    return _mm256_srai_epi16(a, 15);
                }
                COMPRESSED_AVX2_TARGET static __m256i sll1(__m256i a)
                {
                    return _mm256_slli_epi16(a, 1);
                }
                COMPRESSED_AVX2_TARGET static __m256i eq(__m256i a, __m256i b)
                {
                    return _mm256_cmpeq_epi16(a, b);
                }
                COMPRESSED_AVX2_TARGET static __m256i set1(uint16_t v)
                {
                    return _mm256_set1_epi16(static_cast<short>(v));
                }
                /// The sum of each element and all before it in the vector.
                COMPRESSED_AVX2_TARGET static __m256i scan(__m256i r)
                {
                    r = _mm256_add_epi16(r, _mm256_slli_si256(r, 2));
                    r = _mm256_add_epi16(r, _mm256_slli_si256(r, 4));
                    r = _mm256_add_epi16(r, _mm256_slli_si256(r, 8));
                    // Add the total of the low half to the high half.
                    const __m256i last = _mm256_shuffle_epi8(r, _mm256_set1_epi16(0x0F0E));
                    return _mm256_add_epi16(r, _mm256_permute2x128_si256(last, last, 0x08));
                }
                /// The last element of the vector as all of its elements.
                COMPRESSED_AVX2_TARGET static __m256i broadcast_last(__m256i r)
                {
                    const __m256i pair = _mm256_permutevar8x32_epi32(r, _mm256_set1_epi32(7));
                    return _mm256_shuffle_epi8(pair, _mm256_set1_epi16(0x0302));
                }
            };

            template<>
            struct avx2_lanes<uint32_t>
            {
                COMPRESSED_AVX2_TARGET static __m256i add(__m256i a, __m256i b)
                {
                    return _mm256_add_epi32(a, b);
                }
                COMPRESSED_AVX2_TARGET static __m256i sub(__m256i a, __m256i b)
                {
                    return _mm256_sub_epi32(a, b);
                }
                COMPRESSED_AVX2_TARGET static __m256i srl_top(__m256i a)
                {
                    return _mm256_srli_epi32(a, 31);
                }
                COMPRESSED_AVX2_TARGET static __m256i srl1(__m256i a)
                {
                    return _mm256_srli_epi32(a, 1);
                }
                COMPRESSED_AVX2_TARGET static __m256i sra_sign(__m256i a)
                {
                    return _mm256_srai_epi32(a, 31);
                }
                COMPRESSED_AVX2_TARGET static __m256i sll1(__m256i a)
                {
                    return _mm256_slli_epi32(a, 1);
                }
                COMPRESSED_AVX2_TARGET static __m256i eq(__m256i a, __m256i b)
                {
                    return _mm256_cmpeq_epi32(a, b);
                }
                COMPRESSED_AVX2_TARGET static __m256i set1(uint32_t v)
                {
                    return _mm256_set1_epi32(static_cast<int>(v));
                }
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

            /// The functions map_value, unmap_value, fold and unfold for a vector of elements.
            template<typename U, bool Fmap, bool Signmag>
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

            /// Split 32 elements into their bytes. The vector j of the result holds the byte j of every element.
            template<typename U>
            COMPRESSED_AVX2_TARGET void to_byte_planes(
                const std::array<__m256i, sizeof(U)>& e,
                std::array<__m256i, sizeof(U)>& p)
            {
                if constexpr (sizeof(U) == 1)
                {
                    p[0] = e[0];
                }
                else if constexpr (sizeof(U) == 2)
                {
                    const __m256i split = _mm256_setr_epi8(
                        0,
                        2,
                        4,
                        6,
                        8,
                        10,
                        12,
                        14,
                        1,
                        3,
                        5,
                        7,
                        9,
                        11,
                        13,
                        15,
                        0,
                        2,
                        4,
                        6,
                        8,
                        10,
                        12,
                        14,
                        1,
                        3,
                        5,
                        7,
                        9,
                        11,
                        13,
                        15);
                    const __m256i a0 = _mm256_shuffle_epi8(e[0], split);
                    const __m256i a1 = _mm256_shuffle_epi8(e[1], split);
                    p[0] = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(a0, a1), 0xD8);
                    p[1] = _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(a0, a1), 0xD8);
                }
                else
                {
                    const __m256i split = _mm256_setr_epi8(
                        0,
                        4,
                        8,
                        12,
                        1,
                        5,
                        9,
                        13,
                        2,
                        6,
                        10,
                        14,
                        3,
                        7,
                        11,
                        15,
                        0,
                        4,
                        8,
                        12,
                        1,
                        5,
                        9,
                        13,
                        2,
                        6,
                        10,
                        14,
                        3,
                        7,
                        11,
                        15);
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

            /// Compute the folded residuals of the 32 elements from `g` on, or only load the elements if `Delta` is not
            /// set.
            template<typename U, bool Fmap, bool Signmag, bool Delta>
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
                    // This is not vectorised as AVX2 has no shifts for 8-bit integers.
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
                            // The first element has none before it, so shift the vector by one element instead.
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

            /// Store a block of `length` bytes as bit planes, see `planes_forward_scalar`.
            template<typename U, bool Fmap, bool Signmag, bool Delta>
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
                            // Collect the highest bit of every byte, then shift the next one up.
                            __m256i v = p[j];
                            for (size_t s = 0; s < 8; ++s)
                            {
                                const auto plane = static_cast<uint32_t>(_mm256_movemask_epi8(v));
                                std::memcpy(
                                    local.data() + (8 * j + 7 - s) * s_plane_tile * 4 + q * 4,
                                    &plane,
                                    sizeof(plane));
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
                }
                else
                {
                    U* out = reinterpret_cast<U*>(dest);
                    for (size_t i = n_main; i < n; ++i)
                    {
                        const U prev = i == 0 ? U{0} : map_value<U, Fmap>(in[i - 1]);
                        out[i] = fold<U, Signmag>(static_cast<U>(map_value<U, Fmap>(in[i]) - prev));
                    }
                    std::memcpy(dest + n * sizeof(U), src + n * sizeof(U), length - n * sizeof(U));
                }
            }

            /// A step of transposing the 8x8 bits in each byte of 8 vectors. This swaps the bits of `a` shifted right
            /// by S with those of `b` where the mask is set.
            template<int S>
            COMPRESSED_AVX2_INLINE void swap_bits(__m256i& a, __m256i& b, const __m256i mask)
            {
                // The mask removes the bits that were shifted into another byte.
                const __m256i t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(a, S), b), mask);
                b = _mm256_xor_si256(b, t);
                a = _mm256_xor_si256(a, _mm256_slli_epi16(t, S));
            }

            /// Restore one of the bytes of 256 elements from its 8 bit planes.
            ///
            /// The result are 8 vectors with the bytes of 32 elements each, in the order `from_byte_planes` expects.
            /// The bytes of 8-bit elements are in order. For 16-bit elements the low half holds 0-7 and 16-23, for
            /// 32-bit elements it holds 0-3, 8-11, 16-19 and 24-27. The high half holds the others.
            ///
            /// \param rows       The 32 bytes of the first of the bit planes.
            /// \param stride     The distance between two bit planes in bytes.
            /// \param out        The first vector of the result.
            /// \param out_stride The distance between two vectors of the result in bytes.
            template<typename U>
            COMPRESSED_AVX2_INLINE void byte_plane_from_bits(
                const uint8_t* rows,
                const size_t stride,
                uint8_t* out,
                const size_t out_stride)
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
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(out + 0 * out_stride),
                        _mm256_permute2x128_si256(b0, b4, 0x20));
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(out + 1 * out_stride),
                        _mm256_permute2x128_si256(b1, b5, 0x20));
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(out + 2 * out_stride),
                        _mm256_permute2x128_si256(b2, b6, 0x20));
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(out + 3 * out_stride),
                        _mm256_permute2x128_si256(b3, b7, 0x20));
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(out + 4 * out_stride),
                        _mm256_permute2x128_si256(b0, b4, 0x31));
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(out + 5 * out_stride),
                        _mm256_permute2x128_si256(b1, b5, 0x31));
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(out + 6 * out_stride),
                        _mm256_permute2x128_si256(b2, b6, 0x31));
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(out + 7 * out_stride),
                        _mm256_permute2x128_si256(b3, b7, 0x31));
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
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 0 * out_stride),
                            _mm256_permute2x128_si256(d0, d1, 0x20));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 1 * out_stride),
                            _mm256_permute2x128_si256(d2, d3, 0x20));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 2 * out_stride),
                            _mm256_permute2x128_si256(d4, d5, 0x20));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 3 * out_stride),
                            _mm256_permute2x128_si256(d6, d7, 0x20));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 4 * out_stride),
                            _mm256_permute2x128_si256(d0, d1, 0x31));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 5 * out_stride),
                            _mm256_permute2x128_si256(d2, d3, 0x31));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 6 * out_stride),
                            _mm256_permute2x128_si256(d4, d5, 0x31));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 7 * out_stride),
                            _mm256_permute2x128_si256(d6, d7, 0x31));
                    }
                    else
                    {
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 0 * out_stride),
                            _mm256_permute2x128_si256(c0, c1, 0x20));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 1 * out_stride),
                            _mm256_permute2x128_si256(c2, c3, 0x20));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 2 * out_stride),
                            _mm256_permute2x128_si256(c4, c5, 0x20));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 3 * out_stride),
                            _mm256_permute2x128_si256(c6, c7, 0x20));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 4 * out_stride),
                            _mm256_permute2x128_si256(c0, c1, 0x31));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 5 * out_stride),
                            _mm256_permute2x128_si256(c2, c3, 0x31));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 6 * out_stride),
                            _mm256_permute2x128_si256(c4, c5, 0x31));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + 7 * out_stride),
                            _mm256_permute2x128_si256(c6, c7, 0x31));
                    }
                }
            }

            /// Combine the bytes of 32 elements in the order of `byte_plane_from_bits`.
            template<typename U>
            COMPRESSED_AVX2_TARGET void from_byte_planes(
                const std::array<__m256i, sizeof(U)>& p,
                std::array<__m256i, sizeof(U)>& e)
            {
                if constexpr (sizeof(U) == 1)
                {
                    e[0] = p[0];
                }
                else if constexpr (sizeof(U) == 2)
                {
                    // Each half is interleaved on its own, so this gives the elements 0-15 and 16-31.
                    e[0] = _mm256_unpacklo_epi8(p[0], p[1]);
                    e[1] = _mm256_unpackhi_epi8(p[0], p[1]);
                }
                else
                {
                    // Each half is interleaved on its own, so this gives the elements 0-7, 8-15, 16-23 and 24-31.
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

            /// The inverse of `planes_forward_avx2`.
            template<typename U, bool Fmap, bool Signmag, bool Delta>
            COMPRESSED_AVX2_TARGET void planes_backward_avx2(const uint8_t* src, uint8_t* dest, const size_t length)
            {
                constexpr size_t bits = sizeof(U) * 8;
                const size_t n = length / sizeof(U);
                const size_t n_main = n / s_plane_group * s_plane_group;
                const size_t row = n_main / 8;
                U* out = reinterpret_cast<U*>(dest);
                alignas(64) std::array<uint8_t, bits * s_plane_tile * 4> local{};
                // The bytes of the elements in the tile, those of the byte j of the group q are at (q * sizeof(U) + j)
                // * 32.
                alignas(64) std::array<uint8_t, s_plane_tile * sizeof(U) * 32> bp{};
                __m256i carry = _mm256_setzero_si256();
                U acc = 0;
                for (size_t t = 0; t < n_main; t += s_plane_tile * s_plane_group)
                {
                    const size_t groups = std::min(s_plane_tile, (n_main - t) / s_plane_group);
                    // Read the rows of a whole tile directly and copy those of a partial one.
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
                        // Skip the bytes that are zero for all elements of the tile, which is common for small
                        // residuals.
                        __m256i any = _mm256_setzero_si256();
                        for (size_t k = 0; k < 8; ++k)
                        {
                            const uint8_t* line = rows + (8 * j + k) * stride;
                            any = _mm256_or_si256(
                                any,
                                _mm256_or_si256(
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(line)),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(line + 32))));
                        }
                        for (size_t h = 0; h < 2; ++h)
                        {
                            uint8_t* dst = bp.data() + (8 * h * sizeof(U) + j) * 32;
                            if (_mm256_testz_si256(any, any))
                            {
                                for (size_t m = 0; m < 8; ++m)
                                {
                                    _mm256_store_si256(
                                        reinterpret_cast<__m256i*>(dst + m * sizeof(U) * 32),
                                        _mm256_setzero_si256());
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
                            p[j] = _mm256_load_si256(
                                reinterpret_cast<const __m256i*>(bp.data() + (q * sizeof(U) + j) * 32));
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
                            // Sum up within all vectors first, so each one only waits for a single addition.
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
                }
                else
                {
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
            }
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif
        } // namespace detail
    } // namespace blosc2
} // namespace NAMESPACE_COMPRESSED_IMAGE
