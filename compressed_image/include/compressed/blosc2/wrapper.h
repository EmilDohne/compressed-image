#pragma once

#include <memory>

#include "compressed/macros.h"
#include "compressed/enums.h"
#include "compressed/blosc2/util.h"
#include "compressed/blosc2/filters.h"
#include "compressed/detail/scoped_timer.h"
#include "compressed/detail/scratch_buffer_pool.h"

#include "blosc2.h"

#include "blosc2/filters-registry.h"

#include <BS_thread_pool.hpp>

#include <algorithm>
#include <cstring>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace blosc2
    {
        namespace detail
        {
            /// The single process-wide pool that runs blosc2's parallel jobs (`parallel_jobs`) and our own cpu work.
            ///
            /// Without it every blosc2 context with nthreads > 1 starts its own threads and joins them when freed:
            /// creating contexts per call is then expensive, and a context destroyed during process exit (e.g. a
            /// thread_local one) hangs, because the OS has already terminated its threads. The pool is intentionally
            /// never destroyed, so nothing is ever joined at exit.
            inline BS::thread_pool<>& thread_pool()
            {
                static auto* pool = new BS::thread_pool<>(std::max(1u, std::thread::hardware_concurrency()));
                return *pool;
            }

            /// Runs blosc2's parallel jobs (one per context thread) on the shared `thread_pool`.
            inline void parallel_jobs(void* /* callback_data */, void (*dojob)(void*), int numjobs, size_t jobdata_elsize, void* jobdata)
            {
                auto* base = static_cast<std::byte*>(jobdata);
                thread_pool().submit_loop(0, numjobs, [&](const int job) { dojob(base + static_cast<size_t>(job) * jobdata_elsize); })
                    .wait();
            }

            /// Initialize c-blosc2 exactly once: register its filters and route its threading through
            /// `parallel_jobs`. Since we don't have an explicit entry point this is called from every compress /
            /// decompress / context creation; the function-local static makes it thread-safe and free after the first
            /// call, and it runs before any context could start threads of its own.
            inline void init_filters()
            {
                static const bool registered = (
                    blosc2_init(),
                    register_filters(),
                    register_user_filters(),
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


        namespace detail
        {
            /// Our default pipeline (see `set_filters`): such chunks choose per chunk between it and `shuffle_filters`.
            inline bool is_adaptive(const blosc2_cparams& cparams)
            {
                constexpr int last = BLOSC2_MAX_FILTERS - 1;
                return cparams.filters[last] == s_residual_filter_id && (cparams.filters_meta[last] & s_residual_planes) != 0;
            }

            /// The byte-shuffle alternative to an adaptive `cparams`: shuffle, for floats with zstd / lz4hc followed by a
            /// per-lane byte delta (the pipelines before the residual filter).
            inline blosc2_cparams shuffle_filters(blosc2_cparams cparams)
            {
                const bool is_float = (cparams.filters_meta[BLOSC2_MAX_FILTERS - 1] & s_residual_fmap) != 0;
                std::fill(std::begin(cparams.filters), std::end(cparams.filters), uint8_t{BLOSC_NOFILTER});
                std::fill(std::begin(cparams.filters_meta), std::end(cparams.filters_meta), uint8_t{0});
                if (is_float && (cparams.compcode == BLOSC_ZSTD || cparams.compcode == BLOSC_LZ4HC))
                {
                    cparams.filters[BLOSC2_MAX_FILTERS - 2] = BLOSC_SHUFFLE;
                    cparams.filters[BLOSC2_MAX_FILTERS - 1] = BLOSC_FILTER_BYTEDELTA;
                    cparams.filters_meta[BLOSC2_MAX_FILTERS - 1] = static_cast<uint8_t>(cparams.typesize);
                }
                else
                {
                    cparams.filters[BLOSC2_MAX_FILTERS - 1] = BLOSC_SHUFFLE;
                }
                return cparams;
            }

            /// A full-width context for `cparams`, one per parameter set and calling thread (blosc2 contexts are not
            /// thread-safe). Freeing one at thread exit is safe: with our threads callback no context owns threads.
            inline context_raw_ptr cached_context(const blosc2_cparams& cparams)
            {
                std::string key;
                auto put = [&](const auto& value) { key.append(reinterpret_cast<const char*>(&value), sizeof(value)); };
                put(cparams.compcode);
                put(cparams.clevel);
                put(cparams.typesize);
                put(cparams.nthreads);
                put(cparams.blocksize);
                put(cparams.splitmode);
                put(cparams.filters);
                put(cparams.filters_meta);
                thread_local std::map<std::string, context_ptr> cache;
                auto& ctx = cache[key];
                if (!ctx)
                {
                    blosc2_cparams copy = cparams;
                    copy.schunk = nullptr;
                    ctx = context_ptr(blosc2_create_cctx(copy));
                }
                return ctx.get();
            }

            /// Elements equal to their left neighbour, and elements compared, over the first `nbytes` at `src`.
            template <typename U>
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
            /// cryptomatte), seen as the share of elements equal to their left neighbour in the first 4 KB of 1 block in
            /// 4 (up to 8). Tuned per typesize on the corpus (512-2048 mosaics and Blue/Monza full frames, every cpu
            /// codec) against compressing each chunk both ways: within 0.6% of that oracle in total bytes for lz4, lz4hc
            /// and zstd (2-4% on the small, AOV-heavy Opel mosaics; blosclz loses up to 18% on noisy floats). A trial
            /// compression of sample blocks was as accurate but cost +41% construct time on small images.
            inline bool prefer_shuffle(const std::byte* src, const size_t nbytes, const size_t block, const size_t typesize,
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
                    const auto [e, n] = typesize == 1 ? equal_left<uint8_t>(at, bytes)
                                      : typesize == 2 ? equal_left<uint16_t>(at, bytes)
                                      : typesize == 4 ? equal_left<uint32_t>(at, bytes)
                                                      : equal_left<uint64_t>(at, bytes);
                    equal += e;
                    total += n;
                }
                // Share of equal neighbours (per mille) from which byte shuffle wins: 975 for 1-byte, 955 for 2-byte
                // (915 with lz4, which gains more from shuffle on half-flat beauty), 935 for 4-byte elements; 915 for
                // 8-byte is extrapolated, not measured.
                const size_t threshold = typesize == 1 ? 975
                                       : typesize == 2 ? (compcode == BLOSC_LZ4 ? 915 : 955)
                                       : typesize == 4 ? 935 : 915;
                return total > 0 && equal * 1000 >= threshold * total;
            }

            /// Compress `nbytes` at `src` with `context` into `chunk`. An adaptive context (`is_adaptive`) compresses
            /// piecewise-constant chunks (`prefer_shuffle`) with byte shuffle instead. The chunk header records the
            /// filters that ran, so decoding needs no choice.
            inline size_t compress_bytes(context_raw_ptr context, const std::byte* src, const size_t nbytes, std::span<std::byte> chunk)
            {
                init_filters();
                blosc2_cparams cparams;
                blosc2_ctx_get_cparams(context, &cparams);
                const auto block = static_cast<size_t>(cparams.blocksize);
                if (is_adaptive(cparams) && block > 0 && nbytes >= 2 * block
                    && prefer_shuffle(src, nbytes, block, static_cast<size_t>(cparams.typesize), cparams.compcode))
                {
                    context = cached_context(shuffle_filters(cparams));
                }
                const int cbytes = blosc2_compress_ctx(
                    context,
                    static_cast<const void*>(src),
                    static_cast<int32_t>(nbytes),
                    static_cast<void*>(chunk.data()),
                    static_cast<int32_t>(chunk.size())
                );
                if (cbytes < 0)
                {
                    throw std::runtime_error(
                        std::format("Unable to compress context using Blosc2 with error code {}", cbytes)
                    );
                }
                return static_cast<size_t>(cbytes);
            }
        }

        /// Compress the `data` into `chunk` using the provided `context`.
        ///
        /// Applies Blosc2 compression to `data` and stores the result in `chunk`; a context with our default
        /// `residual` pipeline picks that or byte shuffle per chunk (`detail::compress_bytes`).
        ///
        /// \tparam T The data type of the input buffer.
        /// \param context A raw pointer to the Blosc2 compression context.
        /// \param data The input data to be compressed.
        /// \param chunk The output chunk where compressed data will be stored.
        /// \returns The compressed byte size of the chunk, including blosc2's header.
        /// \throws std::runtime_error if compression fails, with the Blosc2 error code.
        template <typename T>
        size_t compress(context_raw_ptr context, std::span<const T> data, std::span<std::byte> chunk)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            return detail::compress_bytes(context, reinterpret_cast<const std::byte*>(data.data()), data.size_bytes(), chunk);
        }

        /// \copydoc compress(context_raw_ptr, std::span<const T>, std::span<std::byte>)
        template <typename T>
        size_t compress(context_raw_ptr context, std::span<T> data, std::span<std::byte> chunk)
        {
            return compress(context, std::span<const T>(data), chunk);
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

        /// The compressed bytes of a chunk as a vector of exactly their size. Large chunks are copied in 1 MB slices on
        /// the shared pool: the copy writes fresh pages, and their page faults on one thread made the copy-out cost
        /// more than the compression itself.
        inline util::default_init_vector<std::byte> copy_chunk(std::span<const std::byte> bytes)
        {
            constexpr size_t slice = size_t{1} << 20;
            util::default_init_vector<std::byte> out(bytes.size());
            if (bytes.size() < 2 * slice)
            {
                std::copy(bytes.begin(), bytes.end(), out.begin());
                return out;
            }
            detail::thread_pool().submit_loop(size_t{0}, (bytes.size() + slice - 1) / slice, [&](const size_t i)
            {
                const size_t offset = i * slice;
                std::memcpy(out.data() + offset, bytes.data() + offset, std::min(slice, bytes.size() - offset));
            }).wait();
            return out;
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
                return copy_chunk(std::span<const std::byte>(scratch.data(), csize));
            }

            util::default_init_vector<std::byte> scratch(required_size);
            const auto csize = compress(context, data, std::span<std::byte>(scratch));
            return copy_chunk(std::span<const std::byte>(scratch.data(), csize));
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
                return copy_chunk(std::span<const std::byte>(scratch.data(), csize));
            }

            util::default_init_vector<std::byte> scratch(required_size);
            const auto csize = compress(context, data, std::span<std::byte>(scratch));
            return copy_chunk(std::span<const std::byte>(scratch.data(), csize));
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
                static_cast<int32_t>(chunk.size()),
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

        /// Set the filter pipeline of `cparams` for elements of type T: our `residual` filter (fmap for floats, left
        /// delta, sign fold, bit planes) for every codec; `detail::compress_bytes` swaps in byte shuffle for chunks where
        /// that compresses better.
        template <typename T>
        void set_filters(blosc2_cparams& cparams)
        {
            std::fill(std::begin(cparams.filters), std::end(cparams.filters), uint8_t{BLOSC_NOFILTER});
            std::fill(std::begin(cparams.filters_meta), std::end(cparams.filters_meta), uint8_t{0});
            cparams.filters[BLOSC2_MAX_FILTERS - 1] = s_residual_filter_id;
            cparams.filters_meta[BLOSC2_MAX_FILTERS - 1] = residual_meta<T>();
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
            set_filters<T>(cparams);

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
            set_filters<T>(cparams);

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
