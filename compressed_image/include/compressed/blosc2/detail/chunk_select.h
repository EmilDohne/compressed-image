/*
The per-chunk pipeline choice of adaptive cpu contexts (`compress_bytes`): size estimates from 8 samples of 1 KB.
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
#include "compressed/enums.h"
#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace blosc2
    {
        namespace detail
        {
            /// The pipelines `compress_bytes` chooses from per chunk.
            enum class chunk_filter
            {
                residual, ///< the context's own: left delta, sign fold, bit planes
                shuffle,  ///< `shuffle_filters`
                raw,      ///< the values themselves as bit planes (`s_residual_raw`)
                med,      ///< 2D MED residuals (`predict_forward_rows`) as raw bit planes
                bayer,    ///< 2D MED from neighbours 2 apart
            };

            /// Elements equal to their left neighbour, and elements compared, over the first `nbytes` at `src`.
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

            /// Whether byte shuffle beats the residual pipeline on a chunk: piecewise-constant data (ids, masks, alpha,
            /// cryptomatte), seen as the share of elements equal to their left neighbour in the first 4 KB of 1 block
            /// in 4 (up to 8). Tuned per typesize on the corpus (512-2048 mosaics and Blue/Monza full frames, every cpu
            /// codec) against compressing each chunk both ways: within 0.6% of that oracle in total bytes for lz4,
            /// lz4hc and zstd (2-4% on the small, AOV-heavy Opel mosaics; blosclz loses up to 18% on noisy floats). A
            /// trial compression of sample blocks was as accurate but cost +41% construct time on small images.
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
                // Share of equal neighbours (per mille) from which byte shuffle wins: 975 for 1-byte, 955 for 2-byte
                // (915 with lz4, which gains more from shuffle on half-flat beauty), 935 for 4-byte elements; 915 for
                // 8-byte is extrapolated, not measured.
                const size_t threshold = typesize == 1   ? 975
                                         : typesize == 2 ? (compcode == BLOSC_LZ4 ? 915 : 955)
                                         : typesize == 4 ? 935
                                                         : 915;
                return total > 0 && equal * 1000 >= threshold * total;
            }

            /// Bit k of a byte moved to bit 0 of byte k.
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

            /// Bit-plane statistics of sample values: per-bit set counts (zstd's entropy estimate) and the number of
            /// non-zero plane bytes, i.e. per group of 8 consecutive values the set bits of their OR (the lz codecs,
            /// which only drop all-zero plane bytes).
            template<typename U>
            struct plane_stats
            {
                std::array<uint32_t, sizeof(U) * 8> ones{};
                size_t nonzero = 0;
                size_t values = 0;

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
                    // Each byte spread to one counter byte per bit, flushed before a counter can overflow.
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

                /// Sum of the planes' binary entropies, bits per value.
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

                /// Non-zero plane bytes per group of 8 values.
                [[nodiscard]] double lz_cost() const
                {
                    return static_cast<double>(nonzero) * 8.0 / static_cast<double>(std::max<size_t>(values, 1));
                }
            };

            /// Whether the float bit pattern `bits` is a level k * float(1 / N) of an integer image read as float (how
            /// OpenImageIO converts; half: rounded to half), the test of the gpu q heads (`is_quantized`).
            template<typename U, uint32_t N>
            bool is_level(const U bits)
            {
                float f = 0.0f;
                if constexpr (sizeof(U) == 2)
                {
                    Imath::half h;
                    h.setBits(bits);
                    f = static_cast<float>(h);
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
                    return Imath::half(level).bits() == bits;
                }
                else
                {
                    return std::bit_cast<U>(level) == bits;
                }
            }

            /// How much smaller (estimated) MED / Bayer residuals must be than the other pipelines' to be picked: their
            /// extra pass costs ~0.3 ms to encode and ~0.1 ms to decode per MB, about as much as lz4 / zstd themselves
            /// on small chunks. 10% kept CG and photo_exr within 5% of the 1D pipeline's time (the 46 mosaics of Dec
            /// 2026) at -1..-3 pt ratio there; photos, camera raw and cryo-EM keep their gains (photo_lin16's +5%
            /// goes).
            constexpr double s_predict_margin = 1.10;

            /// \brief Pick the pipeline of a chunk of `n` elements (rows of `width`, 0 unknown) from 8 samples of 1 KB,
            /// for chunks `prefer_shuffle` leaves to the bit-plane pipelines.
            ///
            /// The cheapest of left delta, raw values, MED and Bayer MED (and byte shuffle for blosclz) by an estimate
            /// of the compressed size: for zstd the binary entropies of the bit planes, for the lz codecs, which have
            /// no entropy stage, the non-zero plane bytes (byte shuffle: the byte lanes of 8-value groups that differ
            /// from the value before anywhere); 2D picks need `s_predict_margin`. Tuned on the 1024 mosaics of the Dec
            /// 2026 corpus (CG renders and AOVs, photos, camera raw, cryo-EM) against compressing every chunk all five
            /// ways. Byte shuffle by this estimate for zstd / lz4 cost up to +75% compress time (zstd on shuffled
            /// alpha) for +4% ratio, so they keep the equal-neighbour rule; zstd on floats also weighs shuffle +
            /// bytedelta (the previous default) by the order-0 entropy of the byte lanes' deltas: noisy float chunks,
            /// whose carries spread over every bit plane, lost up to 8% to it.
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
                // zstd on floats: per byte lane histograms of the byte deltas (shuffle + bytedelta, `shuffle_filters`).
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
                            // Byte lanes that change anywhere in a group of 8 values: LZ needs runs to match.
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
                // Weights from the tuning above: byte shuffle's estimate is on another scale (and blosclz takes it more
                // often), raw planes get a small bonus (no carries between planes), blosclz never takes Bayer MED.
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
                    // The lane estimate is optimistic (it ignores what LZ finds in the bit planes): weighted, fitted on
                    // the chunks of F91 / SHADOWS / Opel / Monza half and cryo-ET / Monza float against compressing
                    // both ways. Only for chunks with under half their bits live: on noisier ones (shadow passes,
                    // cryo-ET) shuffle gained 0.3..1% for +40..90% compress and +10..50% decode time. Only against
                    // the 1D pipelines, and not on integer images read as float: where a 2D predictor wins (photos,
                    // also as half) or the values are 8 / 16-bit levels (camera photos as float), lane deltas lose up
                    // to 13% although their estimate is lower.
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
