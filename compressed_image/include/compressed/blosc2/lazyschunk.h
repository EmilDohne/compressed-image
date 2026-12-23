/*
A super-chunk whose chunks may also be a single value, which takes up no memory until a chunk is modified.

This header file includes the following:

lazy_chunk
    A compressed chunk or a single value.

lazy_schunk
    The super-chunk made up of these.
*/

#pragma once

#include <cstddef>
#include <optional>
#include <ranges>
#include <span>
#include <variant>
#include <vector>

#include "compressed/blosc2/detail/schunk_mixin.h"
#include "compressed/blosc2/detail/util.h"
#include "compressed/cuda/compression.h"
#include "compressed/detail/scoped_timer.h"
#include "compressed/macros.h"
#include "compressed/util.h"
#include "wrapper.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace detail
    {
        /// Wrapper representing a lazy chunk holding either a compressed chunk or just a single T representing a lazy
        /// state.
        template<typename T, typename _storage_type>
        struct lazy_chunk
        {
            std::variant<_storage_type, T> value;
            size_t num_elements = 0;

            lazy_chunk(std::variant<_storage_type, T> v, size_t n) noexcept
                : value(std::move(v))
                , num_elements(n)
            {
            }

            size_t byte_size() const noexcept
            {
                return num_elements * sizeof(T);
            }

            bool is_lazy() const noexcept
            {
                return std::holds_alternative<T>(this->value);
            }

            /// \brief Create an independent copy of this chunk.
            ///
            /// There is no copy constructor as `_storage_type` may own device memory.
            [[nodiscard]] lazy_chunk clone() const
            {
                return lazy_chunk(
                    std::visit(
                        [](const auto& held) -> std::variant<_storage_type, T> { return clone_value(held); },
                        this->value),
                    this->num_elements);
            }
        };


        /// \brief The base class of `lazy_schunk`.
        template<typename T>
        using lazy_schunk_base = schunk_mixin<T, lazy_chunk<T, gpu_chunk<T>>, lazy_chunk<T, cpu_chunk>>;


        /// \brief The chunks of a channel, each of which is either compressed or only holds a single value.
        template<typename T>
        struct lazy_schunk final : public lazy_schunk_base<T>
        {
            using typename lazy_schunk_base<T>::gpu_container;
            using typename lazy_schunk_base<T>::cpu_container;

            using lazy_schunk_base<T>::chunk;
            using lazy_schunk_base<T>::chunk_bytes;
            using lazy_schunk_base<T>::is_gpu_chunk;
            using lazy_schunk_base<T>::to_uncompressed;

            lazy_schunk() = default;

            lazy_schunk(lazy_schunk&& other) noexcept
            {
                this->m_chunks = std::move(other.m_chunks);
                this->m_chunk_size = other.m_chunk_size;
                this->m_block_size = other.m_block_size;
            }

            lazy_schunk& operator=(lazy_schunk&& other) noexcept
            {
                if (this != &other)
                {
                    this->m_chunks = std::move(other.m_chunks);
                    this->m_chunk_size = other.m_chunk_size;
                    this->m_block_size = other.m_block_size;
                }
                return *this;
            }

            lazy_schunk(const lazy_schunk& other) = delete;
            lazy_schunk& operator=(const lazy_schunk& other) = delete;

            /// \brief Create an independent deep copy of this schunk.
            ///
            /// There is no copy constructor as the gpu chunks may own device memory.
            [[nodiscard]] lazy_schunk clone() const
            {
                lazy_schunk copy;
                copy.m_chunks = this->clone_chunks();
                copy.m_chunk_size = this->m_chunk_size;
                copy.m_block_size = this->m_block_size;
                return copy;
            }


            /// Initialize a lazy super-chunk from the given value, has a near-zero
            /// cost with the chunks only being initialized on read/modify.
            ///
            /// \param value The initial value to fill.
            /// \param num_elements The size to initialize the data with.
            /// \param block_size The requested chunk size. It is up to the caller to ensure
            ///                   this is appropriately sized
            /// \param chunk_size The requested chunk size. It is up to the caller to ensure
            ///                   this is appropriately sized (i.e. by using util::align_chunk_to_scanlines)
            lazy_schunk(const T value, const size_t num_elements, const size_t block_size, const size_t chunk_size)
            {
                util::validate_chunk_size<T>(chunk_size, "lazy_schunk");
                this->m_block_size = block_size;
                this->m_chunk_size = chunk_size;

                size_t num_bytes = num_elements * sizeof(T);

                // Calculate all 'full' chunks and the final remainder (if any).
                size_t num_full_chunks = num_bytes / this->m_chunk_size;
                size_t remainder_bytes = num_bytes - (this->m_chunk_size * num_full_chunks);

                // Initialize lazy chunks with the provided value of T
                for ([[maybe_unused]] auto idx : std::views::iota(size_t{0}, num_full_chunks))
                {
                    lazy_chunk<T, cpu_chunk> chunk = {value, this->m_chunk_size / sizeof(T)};
                    this->m_chunks.push_back(std::move(chunk));
                }
                if (remainder_bytes > 0)
                {
                    lazy_chunk<T, cpu_chunk> chunk = {value, remainder_bytes / sizeof(T)};
                    this->m_chunks.push_back(std::move(chunk));
                }
            }

            size_t chunk_bytes(size_t index) const override
            {
                this->validate_chunk_index(index);
                return std::visit(
                    [&](const auto& chunk) { return chunk.num_elements * sizeof(T); },
                    this->m_chunks[index]);
            }

            /// Generate an uncompressed vector from the chunks, using the decompression context
            /// to perform the decompression.
            std::vector<T> to_uncompressed(cpu_compression_context& cpu_ctx, gpu_compression_context gpu_ctx)
                const override
            {
                std::vector<T> uncompressed(this->size(), this->lazy_chunk_value());

                size_t offset = 0; // element offset
                for (const auto& chunk : this->m_chunks)
                {
                    if (std::holds_alternative<gpu_container>(chunk))
                    {
                        const auto& _chunk_val = std::get<gpu_container>(chunk);

                        // The uncompressed data was already initialized to the value of the lazy chunks.
                        if (_chunk_val.is_lazy())
                        {
                            offset += _chunk_val.num_elements;
                            continue;
                        }

                        auto subspan = std::span<T>(uncompressed.data() + offset, _chunk_val.num_elements);

                        auto compressor = cuda::make_compressor<T>(gpu_ctx.ctx.codec);
                        std::visit(
                            [&](auto& _compressor)
                            { _compressor.decompress(std::get<gpu_chunk<T>>(_chunk_val.value), subspan); },
                            compressor);

                        offset += _chunk_val.num_elements;
                    }
                    else
                    {
                        const auto& _chunk_val = std::get<cpu_container>(chunk);

                        // The uncompressed data was already initialized to the value of the lazy chunks.
                        if (_chunk_val.is_lazy())
                        {
                            offset += _chunk_val.num_elements;
                            continue;
                        }

                        auto subspan = std::span<T>(uncompressed.data() + offset, _chunk_val.num_elements);
                        NAMESPACE_COMPRESSED_IMAGE::detail::decompress_chunk(
                            cpu_ctx.decompression_ctx.get(),
                            subspan,
                            std::get<cpu_chunk>(_chunk_val.value));
                        offset += _chunk_val.num_elements;
                    }
                }

                return uncompressed;
            }

            std::vector<T> chunk(blosc2::context_raw_ptr decompression_ctx, size_t index) const override
            {
                this->validate_chunk_index(index);
                const auto& chunk_val = std::get<cpu_container>(this->m_chunks.at(index));

                if (std::holds_alternative<cpu_chunk>(chunk_val.value))
                {
                    std::vector<T> uncompressed(this->chunk_elements(index), 0);
                    this->chunk(decompression_ctx, std::span<T>(uncompressed), index);
                    return uncompressed;
                }
                return std::vector<T>(this->chunk_elements(index), std::get<T>(chunk_val.value));
            }

            void chunk(blosc2::context_raw_ptr decompression_ctx, std::span<T> buffer, size_t index) const override
            {
                this->validate_chunk_index(index);
                if (this->is_gpu_chunk(index))
                {
                    throw std::runtime_error(
                        "Invalid function overload called for lazy_schunk::chunk. The given chunk is not a cpu"
                        " chunk but a gpu chunk.");
                }

                // Either decompress from the compressed data or fill with the lazy chunks value
                if (const auto& chunk_val = std::get<cpu_container>(this->m_chunks.at(index));
                    std::holds_alternative<cpu_chunk>(chunk_val.value))
                {
                    const auto& compressed = std::get<cpu_chunk>(chunk_val.value);
                    NAMESPACE_COMPRESSED_IMAGE::detail::decompress_chunk(decompression_ctx, buffer, compressed);
                }
                else
                {
                    std::fill(std::execution::par_unseq, buffer.begin(), buffer.end(), std::get<T>(chunk_val.value));
                }
            }

            void chunk(std::span<T> buffer, size_t index) const override
            {
                this->validate_chunk_index(index);
                if (!this->is_gpu_chunk(index))
                {
                    throw std::runtime_error(
                        "Invalid function overload called for lazy_schunk::chunk. The given chunk is not a gpu"
                        " chunk but a cpu chunk.");
                }

                // Either decompress from the compressed data or fill with the lazy chunks value
                if (const auto& chunk_val = std::get<gpu_container>(this->m_chunks.at(index));
                    std::holds_alternative<gpu_chunk<T>>(chunk_val.value))
                {
                    const auto& chunk_container = std::get<gpu_chunk<T>>(chunk_val.value);
                    auto compressor = cuda::make_compressor<T>(chunk_container);
                    std::visit([&](auto& _compressor) { _compressor.decompress(chunk_container, buffer); }, compressor);
                }
                else
                {
                    std::fill(std::execution::par_unseq, buffer.begin(), buffer.end(), std::get<T>(chunk_val.value));
                }
            }

            void set_chunk(
                blosc2::context_ptr& compression_ctx,
                std::span<const T> uncompressed,
                size_t index,
                bool validate_chunk_sizes = true) override
            {
                this->validate_chunk_index(index);

                auto compressed = blosc2::compress_to_chunk<T>(compression_ctx, uncompressed);

                auto chunk = lazy_chunk<T, cpu_chunk>{std::move(compressed), uncompressed.size()};
                this->m_chunks[index] = std::move(chunk);
                if (validate_chunk_sizes)
                {
                    this->validate_chunk_sizes();
                }
            }

            void set_chunk(
                cuda::nvcomp_context compression_ctx,
                std::span<const T> uncompressed,
                size_t index,
                bool validate_chunk_sizes = true) override
            {
                this->validate_chunk_index(index);

                auto compressor = cuda::make_compressor<T>(compression_ctx.codec);
                cuda::compressed_chunk<T> _chunk{};
                std::visit(
                    [&](auto& _compressor) { _chunk = _compressor.compress(uncompressed, compression_ctx); },
                    compressor);
                auto chunk = lazy_chunk<T, gpu_chunk<T>>{std::move(_chunk), uncompressed.size()};
                this->m_chunks[index] = std::move(chunk);
                if (validate_chunk_sizes)
                {
                    this->validate_chunk_sizes();
                }
            }

            /// Set the chunk at `index` to an already compressed gpu chunk, e.g. from `compressor::compress_batch`.
            ///
            /// \throws std::out_of_range if the index is not valid
            void set_chunk(cuda::compressed_chunk<T> chunk, size_t index)
            {
                this->validate_chunk_index(index);
                const size_t num_elements = chunk.size();
                this->m_chunks[index] = lazy_chunk<T, gpu_chunk<T>>{std::move(chunk), num_elements};
            }

            void set_chunk(
                compression_context_var compression_ctx,
                std::span<const T> uncompressed,
                size_t index,
                bool validate_chunk_sizes = true) override
            {
                if (std::holds_alternative<cpu_compression_context>(compression_ctx))
                {
                    auto compressed = blosc2::compress_to_chunk<T>(
                        std::get<cpu_compression_context>(compression_ctx).compression_ctx,
                        uncompressed);
                    auto chunk = lazy_chunk<T, cpu_chunk>{std::move(compressed), uncompressed.size()};
                    this->m_chunks[index] = std::move(chunk);
                }
                else
                {
                    auto compressor =
                        cuda::make_compressor<T>(std::get<gpu_compression_context>(compression_ctx).ctx.codec);
                    cuda::compressed_chunk<T> _chunk{};
                    std::visit(
                        [&](auto& _compressor)
                        {
                            _chunk = _compressor.compress(
                                uncompressed,
                                std::get<gpu_compression_context>(compression_ctx).ctx);
                        },
                        compressor);

                    auto chunk = lazy_chunk<T, gpu_chunk<T>>{std::move(_chunk), uncompressed.size()};
                    this->m_chunks[index] = std::move(chunk);
                }

                if (validate_chunk_sizes)
                {
                    this->validate_chunk_sizes();
                }
            };

            void append_chunk(
                cuda::nvcomp_context compression_ctx,
                std::span<const T> uncompressed,
                bool validate_chunk_sizes = true) override
            {
                auto compressor = cuda::make_compressor<T>(compression_ctx.codec);
                cuda::compressed_chunk<T> _chunk{};
                std::visit(
                    [&](auto& _compressor) -> void { _chunk = _compressor.compress(uncompressed, compression_ctx); },
                    compressor);

                auto chunk = lazy_chunk<T, gpu_chunk<T>>{std::move(_chunk), uncompressed.size()};
                this->m_chunks.push_back(std::move(chunk));
                if (validate_chunk_sizes)
                {
                    this->validate_chunk_sizes();
                }
            }

            void append_chunk(
                blosc2::context_ptr& compression_ctx,
                std::span<const T> uncompressed,
                std::span<std::byte> compression_buff,
                bool validate_chunk_sizes = true) override
            {
                auto csize = blosc2::compress<T>(compression_ctx, uncompressed, compression_buff);
                auto chunk = lazy_chunk<T, cpu_chunk>{
                    cpu_chunk(compression_buff.begin(), compression_buff.begin() + csize),
                    uncompressed.size()};
                this->m_chunks.push_back(std::move(chunk));
                if (validate_chunk_sizes)
                {
                    this->validate_chunk_sizes();
                }
            }

            void append_chunk(
                compression_context_var compression_ctx,
                std::span<const T> uncompressed,
                bool validate_chunk_sizes = true) override
            {
                if (std::holds_alternative<cpu_compression_context>(compression_ctx))
                {
                    auto compressed = blosc2::compress_to_chunk<T>(
                        std::get<cpu_compression_context>(compression_ctx).compression_ctx,
                        uncompressed);
                    auto chunk = lazy_chunk<T, cpu_chunk>{std::move(compressed), uncompressed.size()};
                    this->m_chunks.push_back(std::move(chunk));
                }
                else
                {
                    auto compressor =
                        cuda::make_compressor<T>(std::get<gpu_compression_context>(compression_ctx).ctx.codec);
                    cuda::compressed_chunk<T> _chunk{};
                    std::visit(
                        [&](auto& _compressor)
                        {
                            _chunk = _compressor.compress(
                                uncompressed,
                                std::get<gpu_compression_context>(compression_ctx).ctx);
                        },
                        compressor);

                    auto chunk = lazy_chunk<T, gpu_chunk<T>>{std::move(_chunk), uncompressed.size()};
                    this->m_chunks.push_back(std::move(chunk));
                }

                if (validate_chunk_sizes)
                {
                    this->validate_chunk_sizes();
                }
            };

            /// Retrieve the total compressed size of the lazy-schunk.
            /// Lazy chunks will count as the size of T.
            size_t csize() const noexcept override
            {
                size_t _csize = 0;
                size_t idx = 0;
                for (const auto& chunk : this->m_chunks)
                {
                    if (this->is_gpu_chunk(idx))
                    {
                        const auto& _chunk = std::get<gpu_container>(chunk);
                        if (std::holds_alternative<T>(_chunk.value))
                        {
                            _csize += sizeof(T);
                        }
                        else
                        {
                            _csize += std::get<gpu_chunk<T>>(_chunk.value).csize();
                        }
                    }
                    else
                    {
                        const auto& _chunk = std::get<cpu_container>(chunk);
                        if (std::holds_alternative<T>(_chunk.value))
                        {
                            _csize += sizeof(T);
                        }
                        else
                        {
                            _csize += std::get<cpu_chunk>(_chunk.value).size();
                        }
                    }
                    ++idx;
                }
                return _csize;
            }

            /// The total uncompressed size of the lazy-schunk in elements.
            size_t size() const noexcept override
            {
                size_t _size = 0;
                for (const auto& chunk : this->m_chunks)
                {
                    std::visit([&](const auto& _chunk) -> void { _size += _chunk.num_elements; }, chunk);
                }
                return _size;
            }

        private:
            /// The value of the lazy chunks, which is the same for all of them. If there are none left this is T{}.
            T lazy_chunk_value() const noexcept
            {
                for (const auto& chunk : this->m_chunks)
                {
                    const auto value = std::visit(
                        [](const auto& _chunk) -> std::optional<T>
                        {
                            if (_chunk.is_lazy())
                            {
                                return std::get<T>(_chunk.value);
                            }
                            return std::nullopt;
                        },
                        chunk);
                    if (value)
                    {
                        return *value;
                    }
                }
                return {};
            }
        };
    } // namespace detail
} // namespace NAMESPACE_COMPRESSED_IMAGE
