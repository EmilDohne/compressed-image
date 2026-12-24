/*
A view of a decompressed chunk that knows where in the image it is.
*/

#pragma once

#include <cstddef>
#include <ranges>
#include <span>

#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{

    namespace container
    {

        /// Represents a chunked view into a larger image, providing access to a decompressed segment of the image or
        /// channel.
        ///
        /// This structure acts as a lightweight view into a chunk within the context of an image.
        /// It allows efficient iteration over the decompressed chunk while providing methods to determine
        /// the global X and Y coordinates relative to the full image.
        ///
        /// The chunk is retrieved by dereferencing a `compressed::channel_iterator`, and is used in scenarios like
        /// iterating over image channels and processing decompressed data in smaller segments
        ///
        /// \tparam T The data type stored in the chunk (i.e. pixel values).
        template<typename T>
        struct chunk_span : public std::ranges::view_interface<chunk_span<T>>
        {
            using iterator = std::span<T>::iterator;
            using const_iterator = std::span<const T>::iterator; // std::span<T>::const_iterator is C++23 only

            chunk_span() = default;

            /// Constructs a `chunk_span` pointing to a segment of an image.
            ///
            /// \param data The span of data representing this chunk.
            /// \param width The total width of the full image.
            /// \param height The total height of the full image.
            /// \param chunk_index The index of this chunk in the overall compressed image sequence.
            /// \param chunk_size The size of a full chunk (in elements), used to map local indices back to image
            /// coordinates.
            /// \param tile_width The tile width if the chunk is a tile, 0 if it consists of whole scanlines.
            /// \param tile_height The tile height if the chunk is a tile.
            chunk_span(
                std::span<T> data,
                size_t width,
                size_t height,
                size_t chunk_index,
                size_t chunk_size,
                size_t tile_width = 0,
                size_t tile_height = 0)
                : m_data(data)
                , m_chunk_size(chunk_size)
                , m_width(width)
                , m_height(height)
                , m_chunk_index(chunk_index)
                , m_tile_width(tile_width)
                , m_tile_height(tile_height)
            {
            }

            /// Computes the X coordinate of a given index within this chunk, relative to the full image.
            ///
            /// A tile at the right or bottom edge may be larger than what is left of the image. The coordinates of
            /// these elements are then outside of the image and their values are not used.
            ///
            /// \param _index The local index within this `chunk_span`.
            /// \returns The X coordinate in the full image.
            size_t x(size_t _index) const noexcept
            {
                if (m_tile_width != 0)
                {
                    const size_t tiles_x = (m_width + m_tile_width - 1) / m_tile_width;
                    return m_chunk_index % tiles_x * m_tile_width + _index % m_tile_width;
                }
                const auto global_index = this->get_global_index(_index);
                return global_index % m_width;
            }

            /// Computes the Y coordinate of a given index within this chunk, relative to the full image.
            ///
            /// \param _index The local index within this `chunk_span`.
            /// \returns The Y coordinate in the full image.
            size_t y(size_t _index) const noexcept
            {
                if (m_tile_width != 0)
                {
                    const size_t tiles_x = (m_width + m_tile_width - 1) / m_tile_width;
                    return m_chunk_index / tiles_x * m_tile_height + _index / m_tile_width;
                }
                const auto global_index = this->get_global_index(_index);
                return global_index / m_width;
            }

            /// Returns the current chunk index we are accessing
            size_t chunk_index() const noexcept
            {
                return m_chunk_index;
            }

            /// Returns an iterator to the beginning of the chunk's data.
            ///
            /// This is required to fulfill the requirements of `std::ranges::view_interface`.
            /// \returns An iterator to the start of the chunk's span.
            auto begin() const noexcept
            {
                return m_data.begin();
            }

            /// Returns an iterator to the end of the chunk's data.
            ///
            /// This is required to fulfill the requirements of `std::ranges::view_interface`.
            /// \returns An iterator to the end of the chunk's span.
            auto end() const noexcept
            {
                return m_data.end();
            }

            /// Returns the size of the chunk.
            auto size() const noexcept
            {
                return m_data.size();
            }

        private:
            std::span<T> m_data{};    ///< The span of data representing this chunk.
            size_t m_chunk_size = 0;  ///< The number of elements of all but the last chunks.
            size_t m_width = 1;       ///< The full image width.
            size_t m_height = 1;      ///< The full image height.
            size_t m_chunk_index = 0; ///< The index of this chunk in the image sequence.
            size_t m_tile_width = 0;  ///< The tile width if the chunk is a tile, otherwise 0.
            size_t m_tile_height = 0; ///< The tile height if the chunk is a tile.

            /// Computes the global index of a given local index within the full image.
            ///
            /// This function converts a chunk-local index into an absolute index within the full image.
            /// This is useful for computing the corresponding (X, Y) coordinates.
            ///
            /// \param _index The local index within this `chunk_span`.
            /// \returns The global index within the full image.
            size_t get_global_index(size_t _index) const noexcept
            {
                const size_t base_offset = m_chunk_index * m_chunk_size;
                return base_offset + _index;
            }
        };

    } // namespace container


} // namespace NAMESPACE_COMPRESSED_IMAGE
