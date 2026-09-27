#pragma once

#include <memory>

#include "compressed/macros.h"
#include "compressed/enums.h"
#include "compressed/blosc2/util.h"
#include "compressed/detail/scoped_timer.h"
#include "compressed/detail/scratch_buffer_pool.h"

#include "blosc2.h"

#include "blosc2/filters-registry.h"

#include <BS_thread_pool.hpp>

#include <span>

namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace blosc2
    {
        namespace detail
        {
            /// Runs blosc2's parallel jobs (one per context thread) on a single process-wide pool.
            ///
            /// Without it every blosc2 context with nthreads > 1 starts its own threads and joins them when freed:
            /// creating contexts per call is then expensive, and a context destroyed during process exit (e.g. a
            /// thread_local one) hangs, because the OS has already terminated its threads. The pool is intentionally
            /// never destroyed, so nothing is ever joined at exit.
            inline void parallel_jobs(void* /* callback_data */, void (*dojob)(void*), int numjobs, size_t jobdata_elsize, void* jobdata)
            {
                static auto* pool = new BS::thread_pool(std::max(1u, std::thread::hardware_concurrency()));
                auto* base = static_cast<std::byte*>(jobdata);
                pool->submit_loop(0, numjobs, [&](const int job) { dojob(base + static_cast<size_t>(job) * jobdata_elsize); })
                    .wait();
            }

            /// Initialize c-blosc2 exactly once: register its filters and route its threading through
            /// `parallel_jobs`. Since we don't have an explicit entry point this is called from every compress /
            /// decompress / context creation; the function-local static makes it thread-safe and free after the first
            /// call, and it runs before any context could start threads of its own.
            inline void init_filters()
            {
                static const bool registered = (
                    register_filters(),
                    blosc2_set_threads_callback(&parallel_jobs, nullptr),
                    true
                );
                (void)registered;
            }
        }

        // Custom deleter for blosc2 structs for use in a smart pointer
        template <typename T>
        struct deleter
        {
        };

        template <>
        struct deleter<blosc2_schunk>
        {
            void operator()(blosc2_schunk* schunk)
            {
                blosc2_schunk_free(schunk);
            }
        };

        template <>
        struct deleter<blosc2_context>
        {
            void operator()(blosc2_context* context)
            {
                blosc2_free_ctx(context);
            }
        };

        /// Typedef the blosc2 primitives into both smart pointers and as raw ptrs
        typedef std::unique_ptr<blosc2_schunk, deleter<blosc2_schunk>> schunk_ptr;
        typedef blosc2_schunk* schunk_raw_ptr;
        typedef void* chunk_raw_ptr;
        typedef std::unique_ptr<blosc2_context, deleter<blosc2_context>> context_ptr;
        typedef blosc2_context* context_raw_ptr;

        /// Maps a codec enum into its blosc2 representation.
        ///
        /// \param compcode the compression codec to get
        ///
        /// \returns The mapped enum as uint8_t since blosc expects it that way
        inline uint8_t codec_to_blosc2(enums::codec compcode)
        {
            if (compcode == enums::codec::blosclz)
            {
                return static_cast<uint8_t>(BLOSC_BLOSCLZ);
            }
            else if (compcode == enums::codec::lz4)
            {
                return static_cast<uint8_t>(BLOSC_LZ4);
            }
            else if (compcode == enums::codec::lz4hc)
            {
                return static_cast<uint8_t>(BLOSC_LZ4HC);
            }
            else if (compcode == enums::codec::zstd)
            {
                return static_cast<uint8_t>(BLOSC_ZSTD);
            }
            return BLOSC_BLOSCLZ;
        }

        /// Maps a blosc2 compression codec into an enum representation
        ///
        /// \param compcode the compression codec to get
        ///
        /// \returns The mapped enum
        inline enums::codec blosc2_to_codec(uint8_t compcode)
        {
            if (compcode == BLOSC_BLOSCLZ)
            {
                return enums::codec::blosclz;
            }
            else if (compcode == BLOSC_LZ4)
            {
                return enums::codec::lz4;
            }
            else if (compcode == BLOSC_LZ4HC)
            {
                return enums::codec::lz4hc;
            }
            else if (compcode == BLOSC_ZSTD)
            {
                return enums::codec::zstd;
            }
            return enums::codec::blosclz;
        }


        /// Get the minimum size needed to store the compressed data.
        template <size_t ChunkSize>
        constexpr size_t min_compressed_size()
        {
            return ChunkSize + BLOSC2_MAX_OVERHEAD;
        }

        /// Get the minimum size needed to store the compressed data.
        inline constexpr size_t min_compressed_size(size_t chunk_size)
        {
            return chunk_size + BLOSC2_MAX_OVERHEAD;
        }

        /// Get the minimum size needed to store the decompressed data.
        template <size_t ChunkSize>
        constexpr size_t min_decompressed_size()
        {
            return ChunkSize;
        }

        /// Get the minimum size needed to store the decompressed data.
        inline constexpr size_t min_decompressed_size(size_t chunk_size)
        {
            return chunk_size;
        }


        /// Compress the `data` into `chunk` using the provided `context`.
        ///
        /// This function applies Blosc2 compression to the input `data` and stores the compressed
        /// result in `chunk`. If compression fails, it throws a `std::runtime_error` with the
        /// corresponding Blosc2 error code.
        ///
        /// \tparam T The data type of the input buffer.
        /// \param context A raw pointer to the Blosc2 compression context.
        /// \param data The input data to be compressed, provided as a `std::span<T>`.
        /// \param chunk The output chunk where compressed data will be stored, provided as a `std::span<std::byte>`.
        /// \returns The compressed byte size of the chunk. This size includes a header with metadata,
        ///          which Blosc2 internally uses.
        /// \throws std::runtime_error if compression fails, with the Blosc2 error code.
        template <typename T>
        size_t compress(context_raw_ptr context, std::span<T> data, std::span<std::byte> chunk)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            detail::init_filters();
            const auto cbytes = blosc2_compress_ctx(
                context,
                static_cast<const void*>(data.data()),
                static_cast<int32_t>(data.size() * sizeof(T)),
                static_cast<void*>(chunk.data()),
                static_cast<int32_t>(chunk.size())
            );
            if (cbytes < 0)
            {
                throw std::runtime_error(
                    std::format("Unable to compress context using Blosc2 with error code {}", cbytes)
                );
            }

            return cbytes;
        }

        /// Compress the `data` into `chunk` using the provided `context`.
        ///
        /// This function applies Blosc2 compression to the input `data` and stores the compressed
        /// result in `chunk`. If compression fails, it throws a `std::runtime_error` with the
        /// corresponding Blosc2 error code.
        ///
        /// \tparam T The data type of the input buffer.
        /// \param context A raw pointer to the Blosc2 compression context.
        /// \param data The input data to be compressed, provided as a `std::span<T>`.
        /// \param chunk The output chunk where compressed data will be stored, provided as a `std::span<std::byte>`.
        /// \returns The compressed byte size of the chunk. This size includes a header with metadata,
        ///          which Blosc2 internally uses.
        /// \throws std::runtime_error if compression fails, with the Blosc2 error code.
        template <typename T>
        size_t compress(context_raw_ptr context, std::span<const T> data, std::span<std::byte> chunk)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            detail::init_filters();
            const auto cbytes = blosc2_compress_ctx(
                context,
                static_cast<const void*>(data.data()),
                static_cast<int32_t>(data.size() * sizeof(T)),
                static_cast<void*>(chunk.data()),
                static_cast<int32_t>(chunk.size())
            );
            if (cbytes < 0)
            {
                throw std::runtime_error(
                    std::format("Unable to compress context using Blosc2 with error code {}", cbytes)
                );
            }

            return cbytes;
        }

        /// Compress the `data` into `chunk` using the provided `context`.
        ///
        /// This function applies Blosc2 compression to the input `data` and stores the compressed
        /// result in `chunk`. If compression fails, it throws a `std::runtime_error` with the
        /// corresponding Blosc2 error code.
        ///
        /// \tparam T The data type of the input buffer.
        /// \param context A unique pointer to the Blosc2 compression context.
        /// \param data The input data to be compressed, provided as a `std::span<T>`.
        /// \param chunk The output chunk where compressed data will be stored, provided as a `std::span<std::byte>`.
        /// \returns The compressed byte size of the chunk. This size includes a header with metadata,
        ///          which Blosc2 internally uses.
        /// \throws std::runtime_error if compression fails, with the Blosc2 error code.
        template <typename T>
        size_t compress(context_ptr& context, std::span<T> data, std::span<std::byte> chunk)
        {
            return compress(context.get(), data, chunk);
        }

        /// Compress the `data` into `chunk` using the provided `context`.
        ///
        /// This function applies Blosc2 compression to the input `data` and stores the compressed
        /// result in `chunk`. If compression fails, it throws a `std::runtime_error` with the
        /// corresponding Blosc2 error code.
        ///
        /// \tparam T The data type of the input buffer.
        /// \param context A unique pointer to the Blosc2 compression context.
        /// \param data The input data to be compressed, provided as a `std::span<T>`.
        /// \param chunk The output chunk where compressed data will be stored, provided as a `std::span<std::byte>`.
        /// \returns The compressed byte size of the chunk. This size includes a header with metadata,
        ///          which Blosc2 internally uses.
        /// \throws std::runtime_error if compression fails, with the Blosc2 error code.
        template <typename T>
        size_t compress(context_ptr& context, std::span<const T> data, std::span<std::byte> chunk)
        {
            return compress(context.get(), data, chunk);
        }

        template <typename T>
        util::default_init_vector<std::byte> compress_to_chunk(context_raw_ptr context, std::span<T> data)
        {
            _COMPRESSED_PROFILE_FUNCTION();

            const auto required_size = min_compressed_size(data.size_bytes());

            if (auto pool = NAMESPACE_COMPRESSED_IMAGE::detail::scratch_pool_registry::current())
            {
                auto lease = pool->acquire(required_size);
                auto scratch = lease.span();
                const auto csize = compress(context, data, scratch);
                return util::default_init_vector<std::byte>(scratch.begin(), scratch.begin() + csize);
            }

            util::default_init_vector<std::byte> scratch(required_size);
            const auto csize = compress(context, data, std::span<std::byte>(scratch));
            return util::default_init_vector<std::byte>(scratch.begin(), scratch.begin() + csize);
        }

        template <typename T>
        util::default_init_vector<std::byte> compress_to_chunk(context_raw_ptr context, std::span<const T> data)
        {
            _COMPRESSED_PROFILE_FUNCTION();

            const auto required_size = min_compressed_size(data.size_bytes());

            if (auto pool = NAMESPACE_COMPRESSED_IMAGE::detail::scratch_pool_registry::current())
            {
                auto lease = pool->acquire(required_size);
                auto scratch = lease.span();
                const auto csize = compress(context, data, scratch);
                return util::default_init_vector<std::byte>(scratch.begin(), scratch.begin() + csize);
            }

            util::default_init_vector<std::byte> scratch(required_size);
            const auto csize = compress(context, data, std::span<std::byte>(scratch));
            return util::default_init_vector<std::byte>(scratch.begin(), scratch.begin() + csize);
        }

        template <typename T>
        util::default_init_vector<std::byte> compress_to_chunk(context_ptr& context, std::span<T> data)
        {
            return compress_to_chunk(context.get(), data);
        }

        template <typename T>
        util::default_init_vector<std::byte> compress_to_chunk(context_ptr& context, std::span<const T> data)
        {
            return compress_to_chunk(context.get(), data);
        }

        /// Decompress a Blosc2 `chunk` into `buffer` using the provided `context`.
        ///
        /// This function reverses the Blosc2 compression, restoring the original uncompressed data.
        /// If decompression fails, it throws a `std::runtime_error` with the corresponding error code.
        ///
        /// \tparam T The data type of the decompressed output.
        /// \param context A raw pointer to the Blosc2 decompression context.
        /// \param buffer The output buffer where decompressed data will be stored, provided as a `std::span<T>`.
        /// \param chunk The compressed input data to be decompressed, provided as a `std::span<std::byte>`.
        /// \returns The decompressed byte size of the buffer.
        /// \throws std::runtime_error if decompression fails, with the Blosc2 error code.
        template <typename T>
        size_t decompress(context_raw_ptr context, std::span<T> buffer, std::span<const std::byte> chunk)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            detail::init_filters();
            if (buffer.size() * sizeof(T) > std::numeric_limits<int32_t>::max())
            {
                throw std::out_of_range(
                    std::format(
                        "Blosc2 chunk size may not exceed numeric limit of int32_t, got {:L} which would exceed that",
                        buffer.size() * sizeof(T)
                    )
                );
            }

            int decompressed_size = blosc2_decompress_ctx(
                context,
                static_cast<const void*>(chunk.data()),
                std::numeric_limits<int32_t>::max(),
                buffer.data(),
                static_cast<int32_t>(buffer.size() * sizeof(T))
            );

            if (decompressed_size < 0)
            {
                throw std::runtime_error(
                    std::format("Error code {} while decompressing blosc2 chunk", decompressed_size)
                );
            }
            return decompressed_size;
        }


        /// Decompress a Blosc2 `chunk` into `buffer` using the provided `context`.
        ///
        /// This function reverses the Blosc2 compression, restoring the original uncompressed data.
        /// If decompression fails, it throws a `std::runtime_error` with the corresponding error code.
        ///
        /// \tparam T The data type of the decompressed output.
        /// \param context A unique pointer to the Blosc2 decompression context.
        /// \param buffer The output buffer where decompressed data will be stored, provided as a `std::span<T>`.
        /// \param chunk The compressed input data to be decompressed, provided as a `std::span<std::byte>`.
        /// \returns The decompressed byte size of the buffer.
        /// \throws std::runtime_error if decompression fails, with the Blosc2 error code.
        template <typename T>
        size_t decompress(context_ptr& context, std::span<T> buffer, std::span<const std::byte> chunk)
        {
            return decompress(context.get(), buffer, chunk);
        }

        /// Create blosc2 compression parameters for the given input.
        template <typename T>
        blosc2_cparams create_blosc2_cparams(schunk_ptr& schunk,
                                             size_t nthreads,
                                             enums::codec codec,
                                             uint8_t compression_level,
                                             size_t block_size)
        {
            if (nthreads > std::numeric_limits<int16_t>::max())
            {
                throw std::out_of_range(
                    std::format(
                        "Number of threads may not exceed {}, got {:L}",
                        std::numeric_limits<int16_t>::max(),
                        nthreads
                    )
                );
            }
            nthreads = std::max(nthreads, static_cast<size_t>(1));

            assert(std::numeric_limits<int32_t>::max() > block_size);

            detail::init_filters();
            blosc2_cparams cparams = BLOSC2_CPARAMS_DEFAULTS;
            cparams.blocksize = static_cast<int32_t>(block_size);;
            cparams.typesize = sizeof(T);
            cparams.splitmode = BLOSC_AUTO_SPLIT;
            cparams.clevel = compression_level;
            cparams.nthreads = static_cast<int16_t>(nthreads);
            cparams.schunk = schunk.get();
            cparams.compcode = codec_to_blosc2(codec);
            if constexpr (!std::is_integral_v<T>)
            {
                // For the ratio-oriented codecs, mirror the gpu float pipeline (and blosc2's recommended one for
                // floats): byte-shuffle, then a per-lane byte delta. Measured 1.5-5% smaller with zstd; skipped for
                // lz4/blosclz where it bought <1% for ~7% slower decompression. Chunks record their filters, so data
                // written either way still decodes.
                if (codec == enums::codec::zstd || codec == enums::codec::lz4hc)
                {
                    cparams.filters[BLOSC2_MAX_FILTERS - 2] = BLOSC_SHUFFLE;
                    cparams.filters[BLOSC2_MAX_FILTERS - 1] = BLOSC_FILTER_BYTEDELTA;
                    cparams.filters_meta[BLOSC2_MAX_FILTERS - 1] = static_cast<uint8_t>(sizeof(T));
                }
            }

            return cparams;
        }

        /// Create blosc2 compression parameters for the given input.
        template <typename T>
        blosc2_cparams create_blosc2_cparams(size_t nthreads,
                                             enums::codec codec,
                                             uint8_t compression_level,
                                             size_t block_size)
        {
            if (nthreads > std::numeric_limits<int16_t>::max())
            {
                throw std::out_of_range(
                    std::format(
                        "Number of threads may not exceed {}, got {:L}",
                        std::numeric_limits<int16_t>::max(),
                        nthreads
                    )
                );
            }
            nthreads = std::max(nthreads, static_cast<size_t>(1));

            assert(std::numeric_limits<int32_t>::max() > block_size);

            detail::init_filters();
            blosc2_cparams cparams = BLOSC2_CPARAMS_DEFAULTS;
            cparams.blocksize = static_cast<int32_t>(block_size);
            cparams.typesize = sizeof(T);
            cparams.splitmode = BLOSC_AUTO_SPLIT;
            cparams.clevel = compression_level;
            cparams.nthreads = static_cast<int16_t>(nthreads);
            cparams.compcode = codec_to_blosc2(codec);
            if constexpr (!std::is_integral_v<T>)
            {
                // For the ratio-oriented codecs, mirror the gpu float pipeline (and blosc2's recommended one for
                // floats): byte-shuffle, then a per-lane byte delta. Measured 1.5-5% smaller with zstd; skipped for
                // lz4/blosclz where it bought <1% for ~7% slower decompression. Chunks record their filters, so data
                // written either way still decodes.
                if (codec == enums::codec::zstd || codec == enums::codec::lz4hc)
                {
                    cparams.filters[BLOSC2_MAX_FILTERS - 2] = BLOSC_SHUFFLE;
                    cparams.filters[BLOSC2_MAX_FILTERS - 1] = BLOSC_FILTER_BYTEDELTA;
                    cparams.filters_meta[BLOSC2_MAX_FILTERS - 1] = static_cast<uint8_t>(sizeof(T));
                }
            }

            return cparams;
        }

        /// Create a blosc2 compression context with the given number of threads.
        template <typename T>
        blosc2::context_ptr create_compression_context(schunk_ptr& schunk,
                                                       size_t nthreads,
                                                       enums::codec codec,
                                                       uint8_t compression_level,
                                                       size_t block_size)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            detail::init_filters();
            auto cparams = create_blosc2_cparams<T>(schunk, nthreads, codec, compression_level, block_size);
            return blosc2::context_ptr(blosc2_create_cctx(cparams));
        }

        template <typename T>
        blosc2::context_ptr create_compression_context(size_t nthreads,
                                                       enums::codec codec,
                                                       uint8_t compression_level,
                                                       size_t block_size)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            detail::init_filters();
            auto cparams = create_blosc2_cparams<T>(nthreads, codec, compression_level, block_size);
            return blosc2::context_ptr(blosc2_create_cctx(cparams));
        }

        /// Create a blosc2 decompression context with the given number of threads.
        inline blosc2::context_ptr create_decompression_context(schunk_ptr& schunk, size_t nthreads)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            if (nthreads > std::numeric_limits<int16_t>::max())
            {
                throw std::out_of_range(
                    std::format(
                        "Number of threads may not exceed {}, got {:L}",
                        std::numeric_limits<int16_t>::max(),
                        nthreads
                    )
                );
            }
            nthreads = std::max(nthreads, static_cast<size_t>(1));

            detail::init_filters();
            auto dparams = BLOSC2_DPARAMS_DEFAULTS;
            dparams.schunk = schunk.get();
            dparams.nthreads = static_cast<int16_t>(nthreads);

            return blosc2::context_ptr(blosc2_create_dctx(dparams));
        }

        /// Create a blosc2 decompression context with the given number of threads.
        inline blosc2::context_ptr create_decompression_context(size_t nthreads)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            if (nthreads > std::numeric_limits<int16_t>::max())
            {
                throw std::out_of_range(
                    std::format(
                        "Number of threads may not exceed {}, got {:L}",
                        std::numeric_limits<int16_t>::max(),
                        nthreads
                    )
                );
            }
            nthreads = std::max(nthreads, static_cast<size_t>(1));

            detail::init_filters();
            auto dparams = BLOSC2_DPARAMS_DEFAULTS;
            dparams.nthreads = static_cast<int16_t>(nthreads);

            return blosc2::context_ptr(blosc2_create_dctx(dparams));
        }

        /// Get the number of elements of the uncompressed chunk.
        ///
        /// \tparam T the type to check against
        /// \param chunk the compressed chunk to query
        ///
        /// \throws std::runtime_error if we encounter a blosc2 error.
        template <typename T>
        size_t chunk_num_elements(const std::span<const std::byte> chunk)
        {
            int32_t nbytes{};
            int32_t cbytes{};
            int32_t blocksize{};
            auto res = blosc2_cbuffer_sizes(
                static_cast<const void*>(chunk.data()),
                &nbytes,
                &cbytes,
                &blocksize
            );
            if (res < 0)
            {
                throw std::runtime_error(
                    std::format("Unable to find buffer sizes due to blosc2 error: {}", map_error_code(res))
                );
            }

            assert(nbytes > 0);
            assert(nbytes % sizeof(T) == 0);

            return static_cast<size_t>(nbytes) / sizeof(T);
        }
    } // namespace blosc2
} // NAMESPACE_COMPRESSED_IMAGE
