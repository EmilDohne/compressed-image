#pragma once

#include <algorithm>
#include <array>
#include <execution>
#include <thread>
#include <utility>
#include <vector>
#include <span>
#include <memory>
#include <optional>
#include <limits>

#include "blosc2.h"
#include "nlohmann/json.hpp"

#include "macros.h"
#include "fwd.h"
#include "enums.h"
#include "blosc2/wrapper.h"
#include "blosc2/typedefs.h"
#include "blosc2/schunk.h"
#include "blosc2/lazyschunk.h"
#include "constants.h"
#include "context.h"
#include "logger.h"
#include "util.h"
#include "detail/scoped_timer.h"
#include "detail/scratch_buffer_pool.h"
#include "iterators/channel.h"


namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace detail
    {
        /// `get_codec_defaults` of the codec that actually runs: a gpu codec without a usable gpu falls back to its
        /// cpu equivalent (see channel's constructor), and the defaults have to be those of that fallback.
        inline codec_defaults runtime_codec_defaults(enums::codec codec)
        {
            if (enums::is_gpu_codec(codec) && !cuda::is_available())
            {
                codec = enums::s_gpu_codec_fallback.at(codec);
            }
            return get_codec_defaults(codec);
        }

        /// The codec that actually runs: a gpu codec without a usable gpu falls back to its cpu equivalent (with a
        /// warning), so that the gpu codecs are safe to select on any machine.
        inline enums::codec effective_codec(const enums::codec codec)
        {
            if (!enums::is_gpu_codec(codec) || cuda::is_available())
            {
                return codec;
            }
            const auto fallback = enums::s_gpu_codec_fallback.at(codec);
            get_logger()->warn(
                "Unable to use the provided gpu codec '{}': {}. Falling back to cpu codec '{}'.",
                enums::to_string(codec),
                cuda::unavailable_reason().value_or("the gpu path is unavailable"),
                enums::to_string(fallback)
            );
            return fallback;
        }

        /// Throw std::invalid_argument for block / chunk sizes that cannot be compressed: an empty block (the gpu path
        /// divides by it), or a cpu (blosc2) block or chunk that does not fit blosc2's 32-bit size fields.
        inline void validate_sizes(const enums::codec codec, const size_t block_size, const size_t chunk_size)
        {
            if (block_size == 0)
            {
                throw std::invalid_argument("The block size must be greater than zero.");
            }
            constexpr auto max_cpu_bytes = static_cast<size_t>(std::numeric_limits<int32_t>::max()) - BLOSC2_MAX_OVERHEAD;
            if (!enums::is_gpu_codec(codec) && (block_size > max_cpu_bytes || chunk_size > max_cpu_bytes))
            {
                throw std::invalid_argument(
                    std::format(
                        "A block size of {:L} and chunk size of {:L} exceed the 2 GB limit of the cpu codecs (blosc2).",
                        block_size,
                        chunk_size
                    )
                );
            }
        }
    } // namespace detail

    template <typename T>
    struct channel : public std::ranges::view_interface<channel<T>>
    {
        /// \name Types
        ///@{

        using value_type = T;
        using iterator = channel_iterator<T>;
        using const_iterator = channel_iterator<const T>;
        ///@}

        /// \name Construction
        ///@{

        channel(channel&& other) noexcept
        {
            m_schunk = std::move(other.m_schunk);
            m_scratch_pool = std::move(other.m_scratch_pool);
            m_codec = other.m_codec;
            m_compression_level = other.m_compression_level;
            m_num_threads = other.m_num_threads;
            m_width = other.m_width;
            m_height = other.m_height;
        };

        channel& operator=(channel&& other) noexcept
        {
            if (this != &other)
            {
                m_schunk = std::move(other.m_schunk);
                m_scratch_pool = std::move(other.m_scratch_pool);
                m_codec = other.m_codec;
                m_compression_level = other.m_compression_level;
                m_num_threads = other.m_num_threads;
                m_width = other.m_width;
                m_height = other.m_height;
            }
            return *this;
        };
        channel(const channel&) = delete;
        channel& operator=(const channel&) = delete;

        /// \brief Create an independent, cheap deep copy of this channel.
        ///
        /// The channel's compressed chunk data is copied directly (the underlying schunk stores the
        /// already-compressed bytes), so this is no more expensive than copying those bytes - it does
        /// NOT decompress and recompress. For chunks compressed with a GPU codec the compressed bytes
        /// live in device memory, so the copy is a device-to-device memcpy rather than a host one.
        /// The returned channel shares no mutable state with this one.
        ///
        /// Copy construction is deliberately deleted to avoid accidental copies that *look* free; use
        /// this named method when a copy is actually intended.
        ///
        /// \return A new channel holding an independent copy of this channel's data.
        [[nodiscard]] channel clone() const
        {
            channel copy;
            if (m_schunk)
            {
                copy.m_schunk = std::make_shared<schunk_var<T>>(
                    std::visit(
                        [](const auto& schunk_) -> schunk_var<T>
                        {
                            return schunk_.clone();
                        },
                        *m_schunk
                    )
                );
            }
            copy.m_scratch_pool = m_scratch_pool;
            copy.m_codec = m_codec;
            copy.m_compression_level = m_compression_level;
            copy.m_num_threads = m_num_threads;
            copy.m_width = m_width;
            copy.m_height = m_height;
            return copy;
        }


        /// Default ctor, ensures the schunk and compression/decompression contexts are always initialized
        /// into valid states. This will not generate a valid channel however, and the ctor taking data or the static
        /// functions `zeros` and `full` are preferred.
        channel()
        {
            m_scratch_pool = detail::scratch_pool_registry::get_or_create_for_channel();
            m_schunk = std::make_shared<schunk_var<T>>(
                detail::lazy_schunk<T>(0, 1, s_default_blocksize, s_default_chunksize)
            );
        };

        /// Initialize the channel with the given data.
        ///
        /// \param data The span of input data to be compressed.
        /// \param width The width of the image channel.
        /// \param height The height of the image channel.
        /// \param compression_codec The compression codec to be used (default is lz4).
        /// \param compression_level The compression level; nullopt uses the codec's tuned default (`get_codec_defaults`).
        /// \param block_size The size of the blocks stored inside the chunks; nullopt uses the codec's tuned default
        ///					  (`get_codec_defaults`).
        /// \param chunk_size The size of each individual chunk; nullopt uses the codec's tuned default
        ///					  (`get_codec_defaults`). Aligned down to whole scanlines. Must be a multiple of sizeof(T).
        /// \param gpu_device The GPU device to compress on; only used by the `*_gpu` codecs. If not specified, the calling
        ///                   thread's current device is used. Valid indices are `[0, cuda::device_count())`, matching
        ///                   the order of `cuda::device_names()`.
        ///
        /// \throws std::invalid_argument on a size mismatch, invalid block / chunk sizes or an invalid `gpu_device`.
        channel(
            const std::span<const T> data,
            const size_t width,
            const size_t height,
            const enums::codec compression_codec = enums::codec::lz4,
            const std::optional<uint8_t> compression_level = std::nullopt,
            const std::optional<size_t> block_size = std::nullopt,
            const std::optional<size_t> chunk_size = std::nullopt,
            std::optional<int> gpu_device = std::nullopt
        )
        {
            _COMPRESSED_PROFILE_FUNCTION();
            m_scratch_pool = detail::scratch_pool_registry::get_or_create_for_channel();
            m_width = width;
            m_height = height;
            m_codec = compression_codec;
            m_num_threads = std::thread::hardware_concurrency() / 2;
            const auto defaults = detail::runtime_codec_defaults(compression_codec);
            m_compression_level = util::ensure_compression_level(compression_level.value_or(defaults.compression_level));
            const size_t block_bytes = block_size.value_or(defaults.block_size);
            const size_t chunk_bytes = chunk_size.value_or(defaults.chunk_size);
            if (data.size() != width * height)
            {
                throw std::runtime_error(
                    std::format(
                        "Invalid channel data passed. Expected its size to match up to width * height ({} * {}) which would be {:L}."
                        " Instead received {:L}",
                        width,
                        height,
                        width * height,
                        data.size()
                    )
                );
            }

            m_codec = detail::effective_codec(compression_codec);
            detail::validate_sizes(m_codec, block_bytes, chunk_bytes);
            // An invalid device is the caller's mistake, so it fails instead of silently picking another one.
            if (enums::is_gpu_codec(m_codec) && gpu_device &&
                (*gpu_device < 0 || *gpu_device >= cuda::device_count()))
            {
                throw std::invalid_argument(
                    std::format(
                        "Invalid GPU device index {} passed to compressed::channel, expected a value in [0, {}).",
                        *gpu_device,
                        cuda::device_count()
                    )
                );
            }

            // Align the chunks to the scanlines, makes our life a lot easier on read / write.
            auto chunk_size_aligned = util::align_chunk_to_scanlines_bytes<T>(m_width, chunk_bytes);

            const int gpu_device_index = enums::is_gpu_codec(m_codec)
                                             ? gpu_device.value_or(cuda::current_device())
                                             : 0;
            auto compression_ctx = this->create_compression_context(
                m_codec,
                m_num_threads,
                m_compression_level,
                block_bytes,
                gpu_device_index,
                m_width
            );

            m_schunk = std::make_shared<schunk_var<T>>(
                detail::schunk<T>(data, block_bytes, chunk_size_aligned, std::move(compression_ctx))
            );
            this->log_skipped_hilbert();
        }


        /// \brief Compress a channel straight from device (gpu) memory, e.g. a render or kernel output.
        ///
        /// With a gpu codec the data never leaves the device (see compressor::compress_batch for the device
        /// inputs); with a cpu codec it is downloaded and compressed on the host.
        ///
        /// \param data              Device buffer of width * height elements; only read.
        /// \param width             The width of the image channel.
        /// \param height            The height of the image channel.
        /// \param compression_codec The compression codec, defaults to the gpu lz4 codec.
        /// \param compression_level The compression level, only used by cpu codecs. nullopt: `get_codec_defaults`.
        /// \param block_size        The block size of the compressed chunks. nullopt: `get_codec_defaults`.
        /// \param chunk_size        The chunk size, aligned down to whole scanlines. nullopt: `get_codec_defaults`.
        /// \param stream            If given, `data` is read only after the work already enqueued on this stream.
        ///
        /// \throws std::invalid_argument if `data` has the wrong size or is not device memory.
        channel(
            const cuda::device_span<const T> data,
            const size_t width,
            const size_t height,
            const enums::codec compression_codec = enums::codec::lz4_gpu,
            const std::optional<uint8_t> compression_level = std::nullopt,
            const std::optional<size_t> block_size = std::nullopt,
            const std::optional<size_t> chunk_size = std::nullopt,
            std::optional<cudaStream_t> stream = std::nullopt
        )
        {
            _COMPRESSED_PROFILE_FUNCTION();
            m_scratch_pool = detail::scratch_pool_registry::get_or_create_for_channel();
            m_width = width;
            m_height = height;
            m_codec = detail::effective_codec(compression_codec);
            m_num_threads = std::thread::hardware_concurrency() / 2;
            const auto defaults = detail::runtime_codec_defaults(compression_codec);
            m_compression_level = util::ensure_compression_level(compression_level.value_or(defaults.compression_level));
            const size_t block_bytes = block_size.value_or(defaults.block_size);
            const size_t chunk_bytes = chunk_size.value_or(defaults.chunk_size);
            cuda::validate_device_span(data, width * height, "compressed::channel");
            detail::validate_sizes(m_codec, block_bytes, chunk_bytes);

            const auto chunk_size_aligned = util::align_chunk_to_scanlines_bytes<T>(m_width, chunk_bytes);
            if (enums::is_gpu_codec(m_codec))
            {
                const size_t chunk_elems = chunk_size_aligned / sizeof(T);
                std::vector<cuda::device_span<const T>> pieces;
                for (size_t offset = 0; offset < data.size(); offset += chunk_elems)
                {
                    pieces.push_back(data.subspan(offset, std::min(chunk_elems, data.size() - offset)));
                }
                const auto context = cuda::make_compression_context<T>(
                    m_codec,
                    cuda::current_device(),
                    block_bytes,
                    m_width
                );
                std::vector<cuda::compressed_chunk<T>> chunks;
                auto compressor = cuda::make_compressor<T>(m_codec);
                std::visit(
                    [&](auto& _compressor)
                    {
                        chunks = _compressor.compress_batch(
                            std::span<const cuda::device_span<const T>>(pieces),
                            context,
                            stream
                        );
                    },
                    compressor
                );
                detail::schunk<T> schunk(block_bytes, chunk_size_aligned);
                schunk.resize(chunks.size());
                for (size_t idx = 0; idx < chunks.size(); ++idx)
                {
                    schunk.set_chunk(std::move(chunks[idx]), idx);
                }
                schunk.validate_chunk_sizes();
                m_schunk = std::make_shared<schunk_var<T>>(std::move(schunk));
                this->log_skipped_hilbert();
                return;
            }

            // A cpu codec: download, then compress on the host exactly like the host constructor.
            util::default_init_vector<T> host(data.size());
            const cudaStream_t copy_stream = stream.value_or(cudaStreamPerThread);
            cuda::cuda_api::instance().memcpy_async(host.data(), data.data(), data.size_bytes(), cudaMemcpyDeviceToHost, copy_stream);
            cuda::cuda_api::instance().stream_synchronize(copy_stream);
            auto compression_ctx = this->create_compression_context(
                m_codec,
                m_num_threads,
                m_compression_level,
                block_bytes,
                0,
                m_width
            );
            m_schunk = std::make_shared<schunk_var<T>>(
                detail::schunk<T>(std::span<const T>(host.data(), host.size()), block_bytes, chunk_size_aligned, std::move(compression_ctx))
            );
        }

        /// Initialize the channel with the given data.
        ///
        /// \param schunk The initialized super-chunk.
        /// \param width The width of the image channel.
        /// \param height The height of the image channel.
        /// \param compression_codec The compression codec to be used.
        /// \param compression_level The compression level; nullopt uses the codec's tuned default (`get_codec_defaults`).
        channel(
            schunk_var<T> schunk,
            const size_t width,
            const size_t height,
            const enums::codec compression_codec = enums::codec::lz4,
            const std::optional<uint8_t> compression_level = std::nullopt
        )
        {
            _COMPRESSED_PROFILE_FUNCTION();
            m_scratch_pool = detail::scratch_pool_registry::get_or_create_for_channel();
            m_codec = compression_codec;
            m_compression_level = util::ensure_compression_level(
                compression_level.value_or(detail::runtime_codec_defaults(compression_codec).compression_level)
            );

            if (std::holds_alternative<detail::schunk<T>>(schunk))
            {
                if (std::get<detail::schunk<T>>(schunk).size() != width * height)
                {
                    throw std::invalid_argument(
                        std::format(
                            "Invalid schunk passed to compressed::channel constructor. Expected a size of {:L} but instead got {:L}",
                            width * height,
                            std::get<detail::schunk<T>>(schunk).size()
                        )
                    );
                }
            }
            else if (std::holds_alternative<detail::lazy_schunk<T>>(schunk))
            {
                if (std::get<detail::lazy_schunk<T>>(schunk).size() != width * height)
                {
                    throw std::invalid_argument(
                        std::format(
                            "Invalid schunk passed to compressed::channel constructor. Expected a size of {:L} but instead got {:L}",
                            width * height,
                            std::get<detail::lazy_schunk<T>>(schunk).size()
                        )
                    );
                }
            }

            m_schunk = std::make_shared<schunk_var<T>>(std::move(schunk));
            m_num_threads = std::thread::hardware_concurrency() / 2;
            m_width = width;
            m_height = height;
            this->log_skipped_hilbert();
        }
        /// Create a channel filled with zeros.
        ///
        /// Generates a lazy-channel which only stores a single value T per-chunk, only setting this to a compressed buffer
        /// if set with something like `set_chunk`. This is especially memory efficient and should be the preferred way
        /// when wanting to generate an empty channel only filling out some parts (i.e. sparse cryptomatte loading).
        ///
        /// \param width The width of the image channel.
        /// \param height The height of the image channel.
        /// \param compression_codec The compression codec to be used.
        /// \param compression_level The compression level; nullopt uses the codec's tuned default (`get_codec_defaults`).
        /// \param block_size The size of the blocks stored inside the chunks; nullopt uses the codec's tuned default.
        /// \param chunk_size The size of each individual chunk; nullopt uses the codec's tuned default. Must be a
        ///                   multiple of sizeof(T).
        /// \return A channel instance with all values initialized to zero.
        static channel zeros(
            const size_t width,
            const size_t height,
            const enums::codec compression_codec = enums::codec::lz4,
            const std::optional<uint8_t> compression_level = std::nullopt,
            const std::optional<size_t> block_size = std::nullopt,
            const std::optional<size_t> chunk_size = std::nullopt
        )
        {
            return channel<T>::full(
                width,
                height,
                static_cast<T>(0),
                compression_codec,
                compression_level,
                block_size,
                chunk_size
            );
        }

        /// Create a zero-initialized channel with the same shape and compression parameters as another channel.
        ///
        /// Generates a lazy-channel which only stores a single value T per-chunk, only setting this to a compressed buffer
        /// if set with something like `set_chunk`. This is especially memory efficient and should be the preferred way
        /// when wanting to generate an empty channel only filling out some parts (i.e. sparse cryptomatte loading).
        ///
        /// \param other The reference channel from which to copy shape and compression settings.
        /// \return A new channel instance with the same dimensions and compression settings as \p other, filled with zeros.
        static channel zeros_like(const channel& other)
        {
            return channel<T>::zeros(
                other.width(),
                other.height(),
                other.compression(),
                other.compression_level(),
                other.block_size(),
                other.chunk_size()
            );
        }

        /// Create a channel filled with a specific value.
        ///
        /// Generates a lazy-channel which only stores a single value T per-chunk, only setting this to a compressed buffer
        /// if set with something like `set_chunk`. This is especially memory efficient and should be the preferred way
        /// when wanting to generate an empty channel only filling out some parts (i.e. sparse cryptomatte loading).
        ///
        /// \param width The width of the image channel.
        /// \param height The height of the image channel.
        /// \param fill_value The value to fill the channel with.
        /// \param compression_codec The compression codec to be used.
        /// \param compression_level The compression level; nullopt uses the codec's tuned default (`get_codec_defaults`).
        /// \param block_size The size of the blocks stored inside the chunks; nullopt uses the codec's tuned default.
        /// \param chunk_size The size of each individual chunk; nullopt uses the codec's tuned default. Must be a
        ///                   multiple of sizeof(T).
        /// \return A channel instance with all values initialized to \p fill_value.
        static channel full(
            const size_t width,
            const size_t height,
            const T fill_value,
            const enums::codec compression_codec = enums::codec::lz4,
            const std::optional<uint8_t> compression_level = std::nullopt,
            const std::optional<size_t> block_size = std::nullopt,
            const std::optional<size_t> chunk_size = std::nullopt
        )
        {
            // Lazy chunks hold no compressed data yet, so they can take the fallback codec without a gpu.
            const auto codec = detail::effective_codec(compression_codec);
            const auto defaults = detail::runtime_codec_defaults(compression_codec);
            const size_t block_bytes = block_size.value_or(defaults.block_size);
            const size_t chunk_bytes = chunk_size.value_or(defaults.chunk_size);
            detail::validate_sizes(codec, block_bytes, chunk_bytes);
            const size_t chunk_size_aligned = util::align_chunk_to_scanlines_bytes<T>(width, chunk_bytes);
            const size_t num_elements = width * height;

            auto schunk = detail::lazy_schunk<T>(fill_value, num_elements, block_bytes, chunk_size_aligned);
            return channel(std::move(schunk), width, height, codec, compression_level);
        }


        /// Create a channel filled with a specific value and the same shape and compression settings as another channel.
        ///
        /// Generates a lazy-channel which only stores a single value T per-chunk, only setting this to a compressed buffer
        /// if set with something like `set_chunk`. This is especially memory efficient and should be the preferred way
        /// when wanting to generate an empty channel only filling out some parts (i.e. sparse cryptomatte loading).
        ///
        /// \param other The reference channel from which to copy shape and compression settings.
        /// \param fill_value The value to fill the channel with.
        /// \return A new channel instance filled with \p fill_value and the same dimensions and compression settings as \p other.
        static channel full_like(const channel& other, T fill_value)
        {
            return channel<T>::full(
                other.width(),
                other.height(),
                fill_value,
                other.compression(),
                other.compression_level(),
                other.block_size(),
                other.chunk_size()
            );
        }
        ///@}

        /// \name Iteration
        ///@{

        /// Returns an iterator to the first decompressed chunk.
        ///
        /// Dereferencing it marks that chunk as modified, so it is compressed back once the iteration moves past it.
        /// To only read, iterate a const channel (`std::as_const(channel)`, `cbegin()`), which compresses nothing back.
        ///
        /// The iterator does not allocate on construction. Its internal buffers and compression/decompression
        /// context are initialized lazily when the first chunk is dereferenced.
        iterator begin()
        {
            return this->make_iterator<iterator>(false);
        }

        /// Returns an iterator past the last decompressed chunk.
        iterator end()
        {
            return this->make_iterator<iterator>(true);
        }

        /// Returns a read-only iterator to the first decompressed chunk; reading through it compresses nothing back.
        const_iterator begin() const
        {
            return this->make_iterator<const_iterator>(false);
        }

        /// Returns a read-only iterator past the last decompressed chunk.
        const_iterator end() const
        {
            return this->make_iterator<const_iterator>(true);
        }

        /// Returns a read-only iterator to the first decompressed chunk, see `begin() const`.
        const_iterator cbegin() const
        {
            return this->begin();
        }

        /// Returns a read-only iterator past the last decompressed chunk.
        const_iterator cend() const
        {
            return this->end();
        }
        ///@}

        /// \name Performance tuning
        ///@{

        /// Update the number of threads used internally by c-blosc2 for compression and decompression. Only valid for
        /// CPU compression/decompression
        ///
        /// \param nthreads The number of threads to use for compression and decompression.
        void update_nthreads(size_t nthreads)
        {
            m_num_threads = nthreads;
        }
        ///@}

        /// \name Channel properties
        ///@{

        /// The channel width.
        ///
        /// \return The width of the channel.
        size_t width() const noexcept
        {
            return m_width;
        }

        /// The channel height.
        ///
        /// \return The height of the channel.
        size_t height() const noexcept
        {
            return m_height;
        }

        /// Retrieve the compression codec used.
        ///
        /// \return The compression codec.
        enums::codec compression() const noexcept
        {
            return m_codec;
        }

        /// Retrieve the compression level used.
        ///
        /// \return The compression level (typically from 1-9).
        uint8_t compression_level() const noexcept
        {
            return m_compression_level;
        }
        ///@}

        /// \name Size and layout
        ///@{

        /// Retrieve the compressed data size.
        ///
        /// \return The size of the compressed data in bytes.
        size_t compressed_bytes() const
        {
            if (!m_schunk)
            {
                throw std::runtime_error(
                    "Channel instance is not properly initialized, unable to get decompressed data"
                );
            }

            if (std::holds_alternative<detail::schunk<T>>(*m_schunk))
            {
                return std::get<detail::schunk<T>>(*m_schunk).csize();
            }
            else if (std::holds_alternative<detail::lazy_schunk<T>>(*m_schunk))
            {
                return std::get<detail::lazy_schunk<T>>(*m_schunk).csize();
            }
            return {};
        }

        /// Retrieve the uncompressed data size.
        ///
        /// \return The size of the uncompressed data in elements.
        size_t uncompressed_size() const
        {
            if (!m_schunk)
            {
                throw std::runtime_error(
                    "Channel instance is not properly initialized, unable to get decompressed data"
                );
            }

            if (std::holds_alternative<detail::schunk<T>>(*m_schunk))
            {
                return std::get<detail::schunk<T>>(*m_schunk).size();
            }
            else if (std::holds_alternative<detail::lazy_schunk<T>>(*m_schunk))
            {
                return std::get<detail::lazy_schunk<T>>(*m_schunk).size();
            }
            return {};
        }

        /// Retrieve the total number of chunks the channel stores.
        ///
        /// \return The number of chunks.
        size_t num_chunks() const
        {
            assert(m_schunk != nullptr);

            return std::visit(
                [](const auto& schunk_)
                {
                    return schunk_.num_chunks();
                },
                *m_schunk
            );
        }

        /// \brief Retrieve the block size (in bytes) of the channel
        ///
        /// The internal blosc2 implementation reserves changing this value on compression so it may be possible
        /// that this is not the value you initially set.
        ///
        /// \return The block size (in bytes).
        size_t block_size() const
        {
            assert(m_schunk != nullptr);
            return std::visit(
                [&](auto& schunk)
                {
                    return schunk.max_block_size();
                },
                *m_schunk
            );
        }

        /// \brief Retrieve the chunk size (in bytes) of the channel
        ///
        /// This will be all of the chunk sizes except for the last chunk. The last chunk may be smaller so to accurately
        /// capture it you should use the override with a size_t
        ///
        /// \return The chunk size (in bytes).
        size_t chunk_size() const noexcept
        {
            assert(m_schunk != nullptr);
            return std::visit(
                [&](auto& schunk)
                {
                    return schunk.chunk_bytes();
                },
                *m_schunk
            );
        }

        /// \brief Retrieve the number of elements stored in each chunk of the channel.
        ///
        /// \return The chunk size expressed in elements of `T` rather than in bytes.
        size_t chunk_elems() const
        {
            auto chunk_size = this->chunk_size();
            assert(chunk_size % sizeof(T) == 0);
            return chunk_size / sizeof(T);
        }

        /// \brief Retrieve the chunk size (in bytes) of the channel at the given chunk index.
        ///
        /// \return The chunk size (in bytes) at index `chunk_index`.
        ///
        /// \throws std::out_of_range if the chunk index is invalid
        size_t chunk_size(size_t chunk_index) const
        {
            assert(m_schunk != nullptr);
            return std::visit(
                [&](auto& schunk)
                {
                    return schunk.chunk_bytes(chunk_index);
                },
                *m_schunk
            );
        }

        /// \brief Retrieve the number of elements stored in the chunk at the given chunk index.
        ///
        /// \return The number of elements of `T` held by the chunk at `chunk_index`.
        ///
        /// \throws std::out_of_range if the chunk index is invalid
        size_t chunk_elems(size_t chunk_index) const
        {
            auto chunk_size = this->chunk_size(chunk_index);
            assert(chunk_size % sizeof(T) == 0);
            return chunk_size / sizeof(T);
        }
        ///@}


        /// \name Data access
        ///@{

        /// Retrieves and decompresses a chunk of data into the provided buffer.
        ///
        /// This function retrieves the chunk at the given index from the internal `schunk`,
        /// decompresses it using the current decompression context, and stores the result in `buffer`.
        ///
        /// \param buffer A span representing the destination buffer to store the decompressed data.
        ///               Must be large enough to hold one chunk of decompressed data.
        /// \param chunk_idx The index of the chunk to retrieve.
        ///
        /// \throws std::runtime_error if the internal `schunk` pointer is not initialized.
        void get_chunk(std::span<T> buffer, size_t chunk_idx) const
        {
            if (!m_schunk)
            {
                throw std::runtime_error(
                    "Internal Error: Channel instance is not properly initialized, unable to get decompressed data"
                );
            }

            std::visit(
                [&](const auto& schunk)
                {
                    // By chunk, not codec: the lazy chunks of a gpu channel are cpu chunks.
                    if (schunk.is_gpu_chunk(chunk_idx))
                    {
                        schunk.chunk(buffer, chunk_idx);
                    }
                    else
                    {
                        schunk.chunk(
                            thread_decompression_context(this->decompression_threads()).decompression_ctx.get(),
                            buffer,
                            chunk_idx
                        );
                    }
                },
                *m_schunk
            );
        }

        /// Compresses and sets a chunk of data from the provided buffer at the specified index.
        ///
        /// This function compresses the data in the provided buffer using the current compression
        /// context and writes it into the internal `schunk` at the given index.
        ///
        /// \param buffer A span representing the source data to be compressed and stored.
        /// \param chunk_idx The index of the chunk to overwrite or set with the compressed data.
        ///
        /// \throws std::runtime_error if the internal `schunk` pointer is not initialized.
        void set_chunk(std::span<T> buffer, size_t chunk_idx)
        {
            if (!m_schunk)
            {
                throw std::runtime_error(
                    "Internal Error: Channel instance is not properly initialized, unable to set data"
                );
            }

            std::visit(
                [&](auto& schunk)
                {
                    if (buffer.size() != schunk.chunk_elements(chunk_idx))
                    {
                        throw std::invalid_argument(
                            std::format(
                                "Invalid chunk passed to `set_chunk`. Expected this to contain exactly {} elements."
                                " Instead it holds {}. This is likely due to having not correctly checked the number"
                                " of elements.",
                                schunk.chunk_elements(chunk_idx),
                                buffer.size()
                            )
                        );
                    }

                    if (enums::is_gpu_codec(m_codec))
                    {
                        auto compression_context = this->create_compression_context(
                            m_codec,
                            m_num_threads,
                            m_compression_level,
                            this->block_size(),
                            cuda::current_device(),
                            m_width
                        );

                        schunk.set_chunk(
                            std::get<gpu_compression_context>(compression_context).ctx,
                            buffer,
                            chunk_idx
                        );
                    }
                    else
                    {
                        auto compression_context = this->create_compression_context(
                            m_codec,
                            m_num_threads,
                            m_compression_level,
                            this->block_size(),
                            0
                        );

                        schunk.set_chunk(
                            std::get<cpu_compression_context>(compression_context).compression_ctx,
                            buffer,
                            chunk_idx
                        );
                    }
                },
                *m_schunk
            );
        }

        /// \brief Decompress the whole channel straight into device (gpu) memory.
        ///
        /// Gpu-compressed chunks are decompressed on the device and never touch the host; cpu-compressed (and lazy)
        /// channels are decompressed on the host and uploaded.
        ///
        /// \param output Device buffer of exactly width * height elements.
        /// \param stream If given, the call is asynchronous: ordered after the work already enqueued on this stream,
        ///               and work enqueued on it afterwards sees the result. Without it the call returns once the
        ///               output is ready. Per-block status checks only happen in the synchronous form.
        ///
        /// \throws std::invalid_argument if `output` has the wrong size or is not device memory.
        void get_decompressed(cuda::device_span<T> output, std::optional<cudaStream_t> stream = std::nullopt) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            cuda::validate_device_span(output, m_width * m_height, "compressed::channel::get_decompressed");
            if (std::vector<const cuda::compressed_chunk<T>*> chunks; this->gpu_chunks(chunks))
            {
                std::vector<cuda::device_span<T>> outputs;
                size_t offset = 0;
                for (const auto* chunk : chunks)
                {
                    outputs.push_back(output.subspan(offset, chunk->size()));
                    offset += chunk->size();
                }
                auto compressor = cuda::make_compressor<T>(m_codec);
                std::visit(
                    [&](auto& _compressor)
                    {
                        _compressor.decompress_batch(
                            std::span<const cuda::compressed_chunk<T>* const>(chunks),
                            std::span<const cuda::device_span<T>>(outputs),
                            stream
                        );
                    },
                    compressor
                );
                return;
            }

            const auto host = this->get_decompressed();
            const cudaStream_t copy_stream = stream.value_or(cudaStreamPerThread);
            // A pageable upload returns once the data is staged, so `host` may go out of scope right after.
            cuda::cuda_api::instance().memcpy_async(output.data(), host.data(), output.size_bytes(), cudaMemcpyHostToDevice, copy_stream);
            if (!stream)
            {
                cuda::cuda_api::instance().stream_synchronize(copy_stream);
            }
        }

        /// \brief Decompress the whole channel into host memory owned by the caller.
        ///
        /// Gpu-compressed chunks are decompressed in batched calls; cpu-compressed chunks in parallel, one task per
        /// chunk. Nothing is written to `output` before its chunk is decoded, so an uninitialized (e.g. numpy.empty)
        /// buffer is first touched by the decoder, and a reused buffer costs no page faults at all.
        ///
        /// \param output Host buffer of exactly width * height elements.
        ///
        /// \throws std::invalid_argument if `output` has the wrong size.
        void get_decompressed(std::span<T> output) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            this->decompress_into(output, false);
        }

        /// \brief Decompress the whole channel into a new vector.
        ///
        /// \note The vector is value-initialized (zero-filled) before decoding; to skip that, pass your own buffer to
        ///       the span overload.
        ///
        /// \throws std::runtime_error if the internal `schunk` pointer is not initialized.
        ///
        /// \return A vector containing the decompressed data.
        std::vector<T> get_decompressed() const
        {
            if (!m_schunk)
            {
                throw std::runtime_error(
                    "Internal Error: Channel instance is not properly initialized, unable to get decompressed data"
                );
            }

            if (std::holds_alternative<detail::schunk<T>>(*m_schunk))
            {
                std::vector<T> result(m_width * m_height);
                this->decompress_into(std::span<T>(result), true);
                return result;
            }

            return std::visit(
                [&](const auto& schunk)
                {
                    if (enums::is_gpu_codec(m_codec))
                    {
                        auto compression_context = this->create_compression_context(
                            m_codec,
                            m_num_threads,
                            m_compression_level,
                            this->block_size(),
                            cuda::current_device(),
                            m_width
                        );
                        return schunk.to_uncompressed(std::get<gpu_compression_context>(compression_context));
                    }
                    return schunk.to_uncompressed(thread_decompression_context(this->decompression_threads()));
                },
                *m_schunk
            );
        }
        ///@}

        /// \name Comparison
        ///@{

        /// Equality operators, compares pointers to check for equality
        bool operator==(const channel<T>& other) const noexcept
        {
            return this == &other;
        }
        ///@}

        /// \name Advanced
        ///@{

        /// \brief The compressed storage of this channel: the regular or lazy super-chunk holding its chunks.
        ///
        /// Read-only, for diagnostics and tests (e.g. checking that a move hands over the compressed buffers instead
        /// of copying them).
        ///
        /// \throws std::runtime_error if the channel holds no storage (a moved-from channel).
        const schunk_var<T>& storage() const
        {
            if (!m_schunk)
            {
                throw std::runtime_error("Internal Error: Channel instance is not properly initialized.");
            }
            return *m_schunk;
        }

        /// \brief Create a compression context for the given codec.
        ///
        /// This will initialize either a gpu or cpu compressor/decompressor, returning it. This is primarily
        /// for internal API usage.
        ///
        /// \param codec The compression codec, the type of context to initialize is inferred from this.
        /// \param num_threads The compression/decompression threads. Only used when the codec is cpu-based
        /// \param compression_level The compression level. Only used when the codec is cpu-based
        /// \param block_size The block size for the compressed data.
        /// \param gpu_device The GPU device to use for compression/decompression. Only used when the codec is gpu-based
        /// \param row_stride The scanline stride passed to the gpu filter pipeline. 0 leaves it unset.
        static compression_context_var create_compression_context(
            const enums::codec codec,
            const size_t num_threads,
            const size_t compression_level,
            const size_t block_size,
            const int gpu_device,
            const size_t row_stride = 0
        )
        {
            _COMPRESSED_PROFILE_FUNCTION();
            if (enums::is_gpu_codec(codec))
            {
                return gpu_compression_context{
                    .ctx = cuda::make_compression_context<T>(codec, gpu_device, block_size, row_stride)

                };
            }
            else
            {
                return cpu_compression_context{
                    .compression_ctx = blosc2::create_compression_context<T>(
                        num_threads,
                        codec,
                        static_cast<uint8_t>(compression_level),
                        block_size
                    ),
                    .decompression_ctx = blosc2::create_decompression_context(num_threads),
                    .nthreads = num_threads
                };
            }
        }
        ///@}

    private
    :
        friend struct image<T>;

        /// An iterator (mutable or read-only) at the first chunk, or past the last one if `at_end`.
        template <typename Iterator>
        Iterator make_iterator(const bool at_end) const
        {
            if (!m_schunk)
            {
                throw std::runtime_error("Internal Error: Unable to create a channel iterator as m_schunk is uninitialized.");
            }
            return Iterator(
                m_schunk,
                at_end ? this->num_chunks() : 0,
                this->num_chunks(),
                m_width,
                m_height,
                m_codec,
                m_compression_level,
                m_num_threads,
                this->block_size(),
                this->chunk_size()
            );
        }

        /// \brief The span overload of get_decompressed. `outputs_zeroed`: `output` already holds zero bytes (the
        /// vector API's value-initialized vector), so constant chunks of zero bits are not written again.
        /// image routes its own vector API through it.
        void decompress_into(std::span<T> output, const bool outputs_zeroed) const
        {
            if (!m_schunk)
            {
                throw std::runtime_error(
                    "Internal Error: Channel instance is not properly initialized, unable to get decompressed data"
                );
            }
            if (output.size() != m_width * m_height)
            {
                throw std::invalid_argument(
                    std::format(
                        "compressed::channel::get_decompressed: expected {} elements, got {}",
                        m_width * m_height,
                        output.size()
                    )
                );
            }

            if (std::vector<const cuda::compressed_chunk<T>*> chunks; this->gpu_chunks(chunks))
            {
                std::vector<std::span<T>> outputs;
                size_t offset = 0;
                for (const auto* chunk : chunks)
                {
                    outputs.push_back(output.subspan(offset, chunk->size()));
                    offset += chunk->size();
                }
                auto compressor = cuda::make_compressor<T>(m_codec);
                std::visit(
                    [&](auto& _compressor)
                    {
                        _compressor.decompress_batch(
                            std::span<const cuda::compressed_chunk<T>* const>(chunks),
                            std::span<const std::span<T>>(outputs),
                            outputs_zeroed
                        );
                    },
                    compressor
                );
                return;
            }

            if (this->is_regular_cpu())
            {
                const auto tasks = this->cpu_chunk_tasks(output);
                // Few chunks: each keeps its multi-threaded blosc2 decompression; many: one thread per chunk.
                const size_t nthreads = tasks.size() >= std::thread::hardware_concurrency()
                    ? size_t{1}
                    : this->decompression_threads();
                std::for_each(
                    std::execution::par,
                    tasks.begin(),
                    tasks.end(),
                    [&](const auto& task)
                    {
                        this->decompress_cpu_chunk(task.second, task.first, nthreads);
                    }
                );
                return;
            }

            // Lazy channels fill their constant chunks themselves; rare, not worth a separate path.
            const auto decompressed = this->get_decompressed();
            std::copy(std::execution::par_unseq, decompressed.begin(), decompressed.end(), output.begin());
        }

        /// \brief Collect this channel's chunks if every one of them is a gpu chunk in a regular schunk.
        ///
        /// \return false (leaving `chunks` unspecified) for cpu or lazy channels.
        bool gpu_chunks(std::vector<const cuda::compressed_chunk<T>*>& chunks) const
        {
            if (!enums::is_gpu_codec(m_codec) || !cuda::is_available())
            {
                return false;
            }
            const auto* schunk = std::get_if<detail::schunk<T>>(m_schunk.get());
            if (!schunk)
            {
                return false;
            }
            chunks.clear();
            for (size_t idx = 0; idx < schunk->num_chunks(); ++idx)
            {
                const auto* chunk = schunk->gpu_chunk_at(idx);
                if (!chunk)
                {
                    return false;
                }
                chunks.push_back(chunk);
            }
            return true;
        }

        /// \brief Info log, once per channel, when its gpu chunks went through the hilbert filter but hold no full
        /// tile: the filter then copies them unchanged, so this channel gets none of the reorder's ratio gain.
        void log_skipped_hilbert() const
        {
            std::vector<const cuda::compressed_chunk<T>*> chunks;
            if (!this->gpu_chunks(chunks) || chunks.empty())
            {
                return;
            }
            const auto& filters = chunks.front()->filters;
            const bool hilbert = std::any_of(
                filters.begin(),
                filters.end(),
                [](const auto& filter) { return filter.type == cuda::enums::filter::hilbert; }
            );
            constexpr size_t tile = cuda::filter::hilbert::s_tile;
            const size_t rows = this->chunk_size() / (m_width * sizeof(T));
            if (!hilbert || (m_width >= tile && rows >= tile))
            {
                return;
            }
            if (m_width < tile)
            {
                get_logger()->info(
                    std::format(
                        "compressed::channel ({} x {}): narrower than one {} x {} tile, so the hilbert filter copies"
                        " its chunks unchanged.",
                        m_width,
                        m_height,
                        tile,
                        tile
                    )
                );
                return;
            }
            get_logger()->info(
                std::format(
                    "compressed::channel ({} x {}): chunks of {} rows hold no full {} x {} tile, so the hilbert filter"
                    " copies them unchanged. A chunk_size of at least {} bytes enables it.",
                    m_width,
                    m_height,
                    rows,
                    tile,
                    tile,
                    m_width * tile * sizeof(T)
                )
            );
        }

        /// \brief Whether this channel is cpu-compressed in a regular (non-lazy) schunk.
        bool is_regular_cpu() const
        {
            return !enums::is_gpu_codec(m_codec) && std::holds_alternative<detail::schunk<T>>(*m_schunk);
        }

        /// \brief (chunk index, destination subspan) for every chunk of this channel, in order.
        std::vector<std::pair<size_t, std::span<T>>> cpu_chunk_tasks(std::span<T> output) const
        {
            const auto& schunk = std::get<detail::schunk<T>>(*m_schunk);
            std::vector<std::pair<size_t, std::span<T>>> tasks;
            tasks.reserve(schunk.num_chunks());
            size_t offset = 0;
            for (size_t idx = 0; idx < schunk.num_chunks(); ++idx)
            {
                const size_t elements = schunk.chunk_elements(idx);
                tasks.emplace_back(idx, output.subspan(offset, elements));
                offset += elements;
            }
            return tasks;
        }

        /// \brief Decompress cpu chunk `idx` into `output` with `nthreads` blosc2 threads (on the calling thread's
        /// own context, so any number of chunks can decode concurrently).
        void decompress_cpu_chunk(std::span<T> output, const size_t idx, const size_t nthreads) const
        {
            const auto& schunk = std::get<detail::schunk<T>>(*m_schunk);
            schunk.chunk(thread_decompression_context(nthreads).decompression_ctx.get(), output, idx);
        }

        /// \brief The calling thread's blosc2 decompression context, created once and reused.
        ///
        /// A context with nthreads > 1 owns a thread pool; creating one per call cost more than the decompression
        /// itself (up to 7x slower on small chunks). Reused per thread, decompression can use several cores, and
        /// no locking is needed because a context is only ever used by its own thread.
        static cpu_compression_context& thread_decompression_context(const size_t nthreads)
        {
            // Separate single- and multi-threaded slots, so alternating between small and large channels does not
            // rebuild a context (and its thread pool) every call.
            thread_local std::array<std::optional<cpu_compression_context>, 2> contexts;
            auto& context = contexts[nthreads > 1 ? 1 : 0];
            if (!context || context->nthreads != nthreads)
            {
                context = cpu_compression_context{
                    .compression_ctx = nullptr,
                    .decompression_ctx = blosc2::create_decompression_context(nthreads),
                    .nthreads = nthreads
                };
            }
            return *context;
        }

        /// \brief Threads for decompressing this channel's chunks.
        ///
        /// Threads only pay off on large chunks: waking a pool for a small one costs more than decompressing it
        /// (16 threads on a 0.5 MB lz4 chunk measured +67%, while 2 MB zstd chunks got 37% faster).
        size_t decompression_threads() const
        {
            return this->chunk_size() >= (size_t{1} << 20) ? std::max<size_t>(1, m_num_threads) : size_t{1};
        }

        /// The storage for the internal data, stored contiguously in a compressed data format
        schunk_var_ptr<T> m_schunk = nullptr;
        /// Keeps the globally discoverable scratch pool alive for as long as this channel exists.
        std::shared_ptr<detail::scratch_buffer_pool> m_scratch_pool = nullptr;
        /// The compression codec in use.
        enums::codec m_codec = enums::codec::lz4;
        /// Compression level.
        uint8_t m_compression_level = 9;
        /// The number of threads used for cpu compression/decompression (blosc2 only).
        size_t m_num_threads = std::thread::hardware_concurrency() / 2;

        /// The width and height of the channel.
        size_t m_width = 1;
        size_t m_height = 1;
    };
} // NAMESPACE_COMPRESSED_IMAGE
