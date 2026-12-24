/*
Choosing the filters for a chunk of a cpu codec by estimating the compressed size from a few samples.

This header file includes the following:

chunk_filter
    The filters to choose from.

prefer_shuffle
    Whether to use byte shuffle as most neighbouring elements are equal.

plane_stats
    An estimate of the compressed size of some values if they are stored as bit planes.

choose_filter
    Chooses the filters for a chunk.
*/

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <utility>

#include "blosc2.h"

#include "compressed/blosc2/detail/format.h"
#include "compressed/blosc2/kernels/predict.h"
#include "compressed/blosc2/kernels/residual.h"
#include "compressed/detail/half.h"
#include "compressed/enums.h"
#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace blosc2
    {
        namespace detail
        {
            /// The filters `compress_bytes` can use for a chunk.
            enum class chunk_filter
            {
                /// The bit planes of the difference to the element on the left.
                residual,
                /// Byte shuffle, see `shuffle_filters`.
                shuffle,
                /// The bit planes of the values.
                raw,
                /// The bit planes of the difference to the 2D prediction `s_predict_med`.
                med,
                /// The bit planes of the difference to the 2D prediction `s_predict_bayer`.
                bayer,
            };

            /// Count the elements within the first `nbytes` of `src` that are equal to the one before them.
            ///
            /// \return The number of equal elements and the number of elements that were compared.
            template<typename U>
            std::pair<size_t, size_t> equal_left(const std::byte* src, const size_t nbytes)
            {
                const size_t count = nbytes / sizeof(U);
                size_t equal = 0;
                U prev{};
                std::memcpy(&prev, src, sizeof(U));
                for (size_t i = 1; i < count; ++i)
                {
                    U cur{};
                    std::memcpy(&cur, src + i * sizeof(U), sizeof(U));
                    equal += cur == prev ? 1 : 0;
                    prev = cur;
                }
                return {equal, count > 0 ? count - 1 : 0};
            }

            /// Whether byte shuffle compresses a chunk better than bit planes.
            ///
            /// This is the case if most elements are equal to the one before them, e.g. in IDs, masks and cryptomattes.
            /// Only the first 4 KB of up to 8 blocks are checked.
            ///
            /// \param src      The chunk.
            /// \param nbytes   The size of the chunk.
            /// \param block    The size of a block.
            /// \param typesize The size of an element.
            /// \param compcode The blosc2 codec.
            inline bool prefer_shuffle(
                const std::byte* src,
                const size_t nbytes,
                const size_t block,
                const size_t typesize,
                const int compcode)
            {
                constexpr size_t sample = 4096;
                const size_t blocks = nbytes / block;
                const size_t count = std::clamp<size_t>(blocks / 4, 1, 8);
                size_t equal = 0;
                size_t total = 0;
                for (size_t i = 0; i < count; ++i)
                {
                    const size_t index = count == 1 ? blocks / 2 : i * (blocks - 1) / (count - 1);
                    const std::byte* at = src + index * block;
                    const size_t bytes = std::min(sample, block);
                    const auto [e, n] = typesize == 1   ? equal_left<uint8_t>(at, bytes)
                                        : typesize == 2 ? equal_left<uint16_t>(at, bytes)
                                        : typesize == 4 ? equal_left<uint32_t>(at, bytes)
                                                        : equal_left<uint64_t>(at, bytes);
                    equal += e;
                    total += n;
                }
                // The equal elements out of 1000 from which on byte shuffle is better.
                const size_t threshold = typesize == 1   ? 975
                                         : typesize == 2 ? (compcode == BLOSC_LZ4 ? 915 : 955)
                                         : typesize == 4 ? 935
                                                         : 915;
                return total > 0 && equal * 1000 >= threshold * total;
            }

            /// For each value of a byte, its bit k as the byte k of a uint64_t.
            constexpr std::array<uint64_t, 256> s_spread_bits = []
            {
                std::array<uint64_t, 256> table{};
                for (size_t b = 0; b < 256; ++b)
                {
                    for (size_t k = 0; k < 8; ++k)
                    {
                        table[b] |= static_cast<uint64_t>((b >> k) & 1) << (8 * k);
                    }
                }
                return table;
            }();

            /// Estimates the compressed size of values that are stored as bit planes.
            template<typename U>
            struct plane_stats
            {
                /// How many of the values have each bit set.
                std::array<uint32_t, sizeof(U) * 8> ones{};
                /// The number of bytes in the bit planes that are not zero.
                size_t nonzero = 0;
                size_t values = 0;

                /// Add values to the estimate. `entropy` has to be set for using the function of the same name.
                void add(const std::span<const U> v, const bool entropy)
                {
                    values += v.size();
                    for (size_t g = 0; g + 8 <= v.size(); g += 8)
                    {
                        U any = 0;
                        for (size_t k = 0; k < 8; ++k)
                        {
                            any = static_cast<U>(any | v[g + k]);
                        }
                        nonzero += static_cast<size_t>(std::popcount(any));
                    }
                    if (!entropy)
                    {
                        return;
                    }
                    // Count all bits of a byte at once with 8 counters of 8 bits, which are added to `ones` before they
                    // overflow.
                    std::array<uint64_t, sizeof(U)> counters{};
                    const auto flush = [&]
                    {
                        for (size_t j = 0; j < sizeof(U); ++j)
                        {
                            for (size_t k = 0; k < 8; ++k)
                            {
                                ones[8 * j + k] += static_cast<uint32_t>((counters[j] >> (8 * k)) & 0xFF);
                            }
                            counters[j] = 0;
                        }
                    };
                    for (size_t i = 0; i < v.size(); ++i)
                    {
                        for (size_t j = 0; j < sizeof(U); ++j)
                        {
                            counters[j] += s_spread_bits[(v[i] >> (8 * j)) & 0xFF];
                        }
                        if (i % 255 == 254)
                        {
                            flush();
                        }
                    }
                    flush();
                }

                /// The bits per value with an entropy coder such as zstd.
                [[nodiscard]] double entropy() const
                {
                    double sum = 0.0;
                    for (const uint32_t count : ones)
                    {
                        const double p = static_cast<double>(count) / static_cast<double>(std::max<size_t>(values, 1));
                        if (p > 0.0 && p < 1.0)
                        {
                            sum -= p * std::log2(p) + (1.0 - p) * std::log2(1.0 - p);
                        }
                    }
                    return sum;
                }

                /// The bits per value with a codec without an entropy coder, which can only remove the zeros.
                [[nodiscard]] double lz_cost() const
                {
                    return static_cast<double>(nonzero) * 8.0 / static_cast<double>(std::max<size_t>(values, 1));
                }
            };

            /// Whether a floating point value was converted from an integer with a maximum of N, which is the case if
            /// it is k * float(1 / N) for some integer k.
            ///
            /// \param bits The bits of the value.
            template<typename U, uint32_t N>
            bool is_level(const U bits)
            {
                float f = 0.0f;
                if constexpr (sizeof(U) == 2)
                {
                    f = NAMESPACE_COMPRESSED_IMAGE::detail::half_to_float(bits);
                }
                else
                {
                    f = std::bit_cast<float>(bits);
                }
                if (!(f >= 0.0f && f <= 1.0f))
                {
                    return false;
                }
                const float level =
                    static_cast<float>(std::lrint(static_cast<double>(f) * N)) * (1.0f / static_cast<float>(N));
                if constexpr (sizeof(U) == 2)
                {
                    return NAMESPACE_COMPRESSED_IMAGE::detail::float_to_half(level) == bits;
                }
                else
                {
                    return std::bit_cast<U>(level) == bits;
                }
            }

            /// How many times smaller the result of a 2D prediction has to be to use it, as it takes longer.
            constexpr double s_predict_margin = 1.10;

            /// \brief Choose the filters for a chunk by their estimated size on 8 samples of 1 KB.
            ///
            /// Byte shuffle is only considered for blosclz and for floating point values with zstd. For all others
            /// `prefer_shuffle` has to be called first.
            ///
            /// \param src      The chunk.
            /// \param n        The number of elements.
            /// \param width    The number of elements in a row, 0 if it is not known.
            /// \param compcode The blosc2 codec.
            ///
            /// \tparam U       The unsigned integer of the size of an element.
            /// \tparam Fmap    Whether the elements are floating point values.
            /// \tparam Signmag Whether the sign of the residuals is stored in the lowest bit instead of as zigzag.
            template<typename U, bool Fmap, bool Signmag>
            chunk_filter choose_filter(const std::byte* src, const size_t n, const size_t width, const int compcode)
            {
                constexpr size_t samples = 8;
                constexpr size_t length = std::max<size_t>(32, 1024 / sizeof(U));
                const U* in = reinterpret_cast<const U*>(src);
                const bool two_d = width >= 4 && width < (size_t{1} << 24) && n >= 2 * width + 2 + samples * length;
                const size_t first = two_d ? 2 * width + 2 : 1;
                if (n < first + samples * length)
                {
                    return chunk_filter::residual;
                }
                const bool entropy = compcode == BLOSC_ZSTD;
                const auto m = [in](const size_t i) { return map_value<U, Fmap>(in[i]); };
                const bool lanes = compcode == BLOSC_BLOSCLZ;
                plane_stats<U> res;
                plane_stats<U> raw;
                plane_stats<U> med;
                plane_stats<U> bayer;
                size_t changed_groups = 0;
                U group_diff = 0;
                // The histogram of the differences for each byte of the elements after a byte shuffle.
                const bool lane_entropy = Fmap && entropy;
                std::array<std::array<uint32_t, 256>, sizeof(U)> lane_counts{};
                bool q255 = true;
                bool q65535 = true;
                std::array<U, length> r{};
                std::array<U, length> p1{};
                std::array<U, length> p2{};
                for (size_t s = 0; s < samples; ++s)
                {
                    const size_t at = first + s * (n - first - length) / (samples - 1);
                    size_t row = two_d ? at / width : 0;
                    size_t c = two_d ? at - row * width : 0;
                    for (size_t k = 0; k < length; ++k)
                    {
                        const size_t i = at + k;
                        r[k] = fold<U, Signmag>(static_cast<U>(m(i) - m(i - 1)));
                        if (lane_entropy)
                        {
                            if constexpr (sizeof(U) == 2 || sizeof(U) == 4)
                            {
                                q255 = q255 && is_level<U, 255>(in[i]);
                                q65535 = q65535 && is_level<U, 65535>(in[i]);
                            }
                            for (size_t j = 0; j < sizeof(U); ++j)
                            {
                                ++lane_counts[j][static_cast<uint8_t>((in[i] >> (8 * j)) - (in[i - 1] >> (8 * j)))];
                            }
                        }
                        if (lanes)
                        {
                            // Count the bytes that change anywhere within 8 elements.
                            group_diff = static_cast<U>(group_diff | (in[i] ^ in[i - 1]));
                            if (k % 8 == 7)
                            {
                                for (size_t j = 0; j < sizeof(U); ++j)
                                {
                                    changed_groups += ((group_diff >> (8 * j)) & 0xFF) != 0 ? 1 : 0;
                                }
                                group_diff = 0;
                            }
                        }
                        if (two_d)
                        {
                            const size_t strip_row = row % s_predict_strip_rows;
                            p1[k] =
                                fold<U, Signmag>(static_cast<U>(m(i) - predict_at<U, 1>(m, i, width, strip_row, c)));
                            p2[k] =
                                fold<U, Signmag>(static_cast<U>(m(i) - predict_at<U, 2>(m, i, width, strip_row, c)));
                            if (++c == width)
                            {
                                c = 0;
                                ++row;
                            }
                        }
                    }
                    res.add(r, entropy);
                    raw.add(std::span<const U>(in + at, length), entropy);
                    if (two_d)
                    {
                        med.add(p1, entropy);
                        bayer.add(p2, entropy);
                    }
                }
                double shuffle = static_cast<double>(changed_groups) * 8.0 / static_cast<double>(samples * length);
                if (lane_entropy)
                {
                    shuffle = 0.0;
                    for (const auto& counts : lane_counts)
                    {
                        for (const uint32_t count : counts)
                        {
                            if (count > 0)
                            {
                                const double p = static_cast<double>(count) / static_cast<double>(samples * length);
                                shuffle -= p * std::log2(p);
                            }
                        }
                    }
                }
                // The weights are the result of comparing the estimates with the compressed size.
                const auto cost = [entropy](const plane_stats<U>& stats)
                { return entropy ? stats.entropy() : stats.lz_cost(); };
                const double raw_weight = entropy ? 0.95 : compcode == BLOSC_BLOSCLZ ? 1.0 : 0.9;
                std::array<std::pair<double, chunk_filter>, 5> candidates{{
                    {cost(res), chunk_filter::residual},
                    {cost(raw) * raw_weight, chunk_filter::raw},
                    {lanes          ? shuffle * 6.0
                     : lane_entropy ? shuffle
                                    : std::numeric_limits<double>::max(),
                     chunk_filter::shuffle},
                    {two_d ? cost(med) * s_predict_margin : std::numeric_limits<double>::max(), chunk_filter::med},
                    {two_d && compcode != BLOSC_BLOSCLZ ? cost(bayer) * s_predict_margin
                                                        : std::numeric_limits<double>::max(),
                     chunk_filter::bayer},
                }};
                if (lane_entropy)
                {
                    // Only use byte shuffle if the values were not converted from integers, no 2D predictor is better
                    // and less than half of the bits are needed. It is slower and hardly ever smaller in all other
                    // cases.
                    const double planes = std::min(candidates[0].first, candidates[1].first);
                    const double live = planes / static_cast<double>(sizeof(U) * 8);
                    candidates[2].first = q255 || q65535 || std::min(candidates[3].first, candidates[4].first) < planes
                                              ? std::numeric_limits<double>::max()
                                          : live < 0.5 ? candidates[2].first * (sizeof(U) == 2 ? 1.37 : 1.42)
                                                       : std::numeric_limits<double>::max();
                }
                return std::min_element(
                           candidates.begin(),
                           candidates.end(),
                           [](const auto& a, const auto& b) { return a.first < b.first; })
                    ->second;
            }
        } // namespace detail
    } // namespace blosc2
} // namespace NAMESPACE_COMPRESSED_IMAGE
