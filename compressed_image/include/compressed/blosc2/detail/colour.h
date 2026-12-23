/*
Storing a chunk as the difference to the same chunk of another channel, its parent (see `cpu_chunk::parent`).

This header file includes the following:

chunk_colour, chunk_skips_filters
    Read from the header of a chunk whether it stores a difference and whether it can.

colour_forward, colour_backward
    Compute the difference and add the parent again.

colour_pays
    Whether storing the difference is estimated to be smaller.
*/

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "blosc2.h"

#include "compressed/blosc2/detail/chunk_select.h"
#include "compressed/blosc2/detail/format.h"
#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace blosc2
    {
        namespace detail
        {
            /// Whether the header of a chunk contains `s_colour_filter_id`.
            inline bool chunk_colour(const std::span<const std::byte> chunk)
            {
                constexpr uint8_t extended = BLOSC_DOSHUFFLE | BLOSC_DOBITSHUFFLE;
                return chunk.size() >= BLOSC_EXTENDED_HEADER_LENGTH &&
                       (std::to_integer<uint8_t>(chunk[BLOSC2_CHUNK_FLAGS]) & extended) == extended &&
                       std::to_integer<uint8_t>(chunk[BLOSC2_CHUNK_FILTER_CODES + s_colour_slot]) == s_colour_filter_id;
            }

            /// Whether blosc2 stored the chunk without running its filters, which it does if the data does not compress
            /// or only holds a single value. Such a chunk must not store a difference.
            inline bool chunk_skips_filters(const std::span<const std::byte> chunk)
            {
                const auto flags = std::to_integer<uint8_t>(chunk[BLOSC2_CHUNK_FLAGS]);
                const auto special =
                    (std::to_integer<uint8_t>(chunk[BLOSC2_CHUNK_BLOSC2_FLAGS]) >> 4) & BLOSC2_SPECIAL_MASK;
                return (flags & BLOSC_MEMCPYED) != 0 || special != 0;
            }

            /// The unsigned integer of the size of T.
            template<typename T>
            using colour_bits = std::conditional_t<
                sizeof(T) == 1,
                uint8_t,
                std::conditional_t<sizeof(T) == 2, uint16_t, std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>>>;

            /// Compute the difference of `n` elements of `child` to `parent`.
            ///
            /// Integers may wrap around. Floating point values are mapped to integers of the same order for the
            /// subtraction (see `map_value`) and back afterwards, as the filters of the chunk map them again.
            template<typename T>
            void colour_forward(const T* child, const T* parent, T* out, const size_t n)
            {
                using U = colour_bits<T>;
                constexpr bool is_float = !std::is_integral_v<T>;
                const auto* c = reinterpret_cast<const U*>(child);
                const auto* p = reinterpret_cast<const U*>(parent);
                auto* o = reinterpret_cast<U*>(out);
                for (size_t i = 0; i < n; ++i)
                {
                    o[i] = unmap_value<U, is_float>(
                        static_cast<U>(map_value<U, is_float>(c[i]) - map_value<U, is_float>(p[i])));
                }
            }

            /// Add `n` elements of `parent` to the differences in `data`, the inverse of `colour_forward`.
            template<typename T>
            void colour_backward(T* data, const T* parent, const size_t n)
            {
                using U = colour_bits<T>;
                constexpr bool is_float = !std::is_integral_v<T>;
                auto* d = reinterpret_cast<U*>(data);
                const auto* p = reinterpret_cast<const U*>(parent);
                for (size_t i = 0; i < n; ++i)
                {
                    d[i] = unmap_value<U, is_float>(
                        static_cast<U>(map_value<U, is_float>(d[i]) + map_value<U, is_float>(p[i])));
                }
            }

            /// How many times smaller the differences have to be to store them, as decompressing them takes longer.
            constexpr double s_colour_margin = 1.15;

            /// Whether a chunk is estimated to be smaller if it is stored as the difference to `parent`.
            ///
            /// This compares the best predictor for both on 8 samples of 1 KB, see `choose_filter`.
            ///
            /// \param child    The chunk.
            /// \param parent   The same chunk of the other channel.
            /// \param n        The number of elements.
            /// \param width    The number of elements in a row, 0 if it is not known.
            /// \param compcode The blosc2 codec.
            template<typename T>
            bool colour_pays(const T* child, const T* parent, const size_t n, const size_t width, const int compcode)
            {
                using U = colour_bits<T>;
                constexpr bool is_float = !std::is_integral_v<T>;
                constexpr size_t samples = 8;
                constexpr size_t length = std::max<size_t>(32, 1024 / sizeof(U));
                const bool two_d = width >= 4 && width < (size_t{1} << 24) && n >= 2 * width + 2 + samples * length;
                const size_t first = two_d ? 2 * width + 2 : 1;
                if (n < first + samples * length)
                {
                    return false;
                }
                const auto* c = reinterpret_cast<const U*>(child);
                const auto* p = reinterpret_cast<const U*>(parent);
                const bool entropy = compcode == BLOSC_ZSTD;
                plane_stats<U> own;
                plane_stats<U> diff;
                plane_stats<U> own_med;
                plane_stats<U> diff_med;
                // The mapped values of a sample and the element before it, and the same for the row above.
                std::array<U, length + 1> own_row{};
                std::array<U, length + 1> diff_row{};
                std::array<U, length + 1> own_up{};
                std::array<U, length + 1> diff_up{};
                const auto map_span =
                    [c, p](const size_t begin, std::array<U, length + 1>& own_out, std::array<U, length + 1>& diff_out)
                {
                    for (size_t k = 0; k <= length; ++k)
                    {
                        const U mc = map_value<U, is_float>(c[begin + k]);
                        own_out[k] = mc;
                        diff_out[k] = static_cast<U>(mc - map_value<U, is_float>(p[begin + k]));
                    }
                };
                std::array<U, length> r{};
                std::array<U, length> d{};
                std::array<U, length> r_med{};
                std::array<U, length> d_med{};
                for (size_t s = 0; s < samples; ++s)
                {
                    const size_t at = first + s * (n - first - length) / (samples - 1);
                    map_span(at - 1, own_row, diff_row);
                    for (size_t k = 0; k < length; ++k)
                    {
                        r[k] = fold<U, false>(static_cast<U>(own_row[k + 1] - own_row[k]));
                        d[k] = fold<U, false>(static_cast<U>(diff_row[k + 1] - diff_row[k]));
                    }
                    own.add(r, entropy);
                    diff.add(d, entropy);
                    if (!two_d)
                    {
                        continue;
                    }
                    // This has to match predict_at<U, 1>.
                    map_span(at - width - 1, own_up, diff_up);
                    const auto med = [](const std::array<U, length + 1>& row,
                                        const std::array<U, length + 1>& up,
                                        const size_t k,
                                        const size_t strip_row,
                                        const size_t col)
                    {
                        if (strip_row == 0)
                        {
                            return col >= 1 ? row[k] : U{0};
                        }
                        if (col == 0)
                        {
                            return up[k + 1];
                        }
                        return med_predict<U>(row[k], up[k + 1], up[k]);
                    };
                    size_t row = at / width;
                    size_t col = at - row * width;
                    for (size_t k = 0; k < length; ++k)
                    {
                        const size_t strip_row = row % s_predict_strip_rows;
                        r_med[k] =
                            fold<U, false>(static_cast<U>(own_row[k + 1] - med(own_row, own_up, k, strip_row, col)));
                        d_med[k] =
                            fold<U, false>(static_cast<U>(diff_row[k + 1] - med(diff_row, diff_up, k, strip_row, col)));
                        if (++col == width)
                        {
                            col = 0;
                            ++row;
                        }
                    }
                    own_med.add(r_med, entropy);
                    diff_med.add(d_med, entropy);
                }
                const auto cost = [&](const plane_stats<U>& left, const plane_stats<U>& med)
                {
                    const double left_cost = entropy ? left.entropy() : left.lz_cost();
                    if (!two_d)
                    {
                        return left_cost;
                    }
                    return std::min(left_cost, s_predict_margin * (entropy ? med.entropy() : med.lz_cost()));
                };
                return cost(diff, diff_med) * s_colour_margin < cost(own, own_med);
            }
        } // namespace detail
    } // namespace blosc2
} // namespace NAMESPACE_COMPRESSED_IMAGE
