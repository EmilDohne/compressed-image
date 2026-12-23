#pragma once

#include <BS_thread_pool.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "blosc2.h"
#include "blosc2/filters-registry.h"

#include "compressed/blosc2/detail/chunk_select.h"
#include "compressed/blosc2/detail/colour.h"
#include "compressed/blosc2/detail/filters.h"
#include "compressed/blosc2/detail/util.h"
#include "compressed/blosc2/kernels/predict.h"
#include "compressed/constants.h"
#include "compressed/detail/scoped_timer.h"
#include "compressed/detail/scratch_buffer_pool.h"
#include "compressed/enums.h"
#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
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
            inline void parallel_jobs(
                void* /* callback_data */,
                void (*dojob)(void*),
                int numjobs,
                size_t jobdata_elsize,
                void* jobdata)
            {
                auto* base = static_cast<std::byte*>(jobdata);
                thread_pool()
                    .submit_loop(
                        0,
                        numjobs,
                        [&](const int job) { dojob(base + static_cast<size_t>(job) * jobdata_elsize); })
                    .wait();
            }

            /// Initialize c-blosc2 exactly once: register its filters and route its threading through
            /// `parallel_jobs`. Since we don't have an explicit entry point this is called from every compress /
            /// decompress / context creation; the function-local static makes it thread-safe and free after the first
            /// call, and it runs before any context could start threads of its own.
            inline void init_filters()
            {
                static const bool registered =
                    (blosc2_init(),
                     register_filters(),
                     register_user_filters(),
                     blosc2_set_threads_callback(&parallel_jobs, nullptr),
                     true);
                (void)registered;
            }
        } // namespace detail

        // Custom deleter for blosc2 structs for use in a smart pointer
        template<typename T>
        struct deleter
        {
        };

        template<>
        struct deleter<blosc2_schunk>
        {
            void operator()(blosc2_schunk* schunk)
            {
                blosc2_schunk_free(schunk);
            }
        };

        template<>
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
        template<size_t ChunkSize>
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
        template<size_t ChunkSize>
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
                return cparams.filters[last] == s_residual_filter_id &&
                       (cparams.filters_meta[last] & s_residual_planes) != 0;
            }

            /// The byte-shuffle alternative to an adaptive `cparams`: shuffle, for floats with zstd / lz4hc followed by
            /// a per-lane byte delta (the pipelines before the residual filter).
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

            /// The row width an adaptive context was created with (`set_filters`), 0 if none.
            inline size_t context_width(const blosc2_cparams& cparams)
            {
                return size_t{cparams.filters_meta[0]} | (size_t{cparams.filters_meta[1]} << 8) |
                       (size_t{cparams.filters_meta[2]} << 16);
            }

            /// Runs `job(i)` for i in [0, count), on the shared pool when `nthreads` > 1.
            template<typename Job>
            void parallel_for(const size_t count, const int nthreads, Job&& job)
            {
                if (nthreads > 1 && count > 1)
                {
                    thread_pool().submit_loop(size_t{0}, count, job).wait();
                    return;
                }
                for (size_t i = 0; i < count; ++i)
                {
                    job(i);
                }
            }

            /// 2D residuals of the `n` elements at `src` into `dest` for `predictor`, strips in parallel.
            inline void predict_chunk(
                const std::byte* src,
                std::byte* dest,
                const size_t n,
                const size_t width,
                const uint8_t meta,
                const uint8_t predictor,
                const int nthreads)
            {
                const size_t rows = (n + width - 1) / width;
                const size_t strips = (rows + s_predict_strip_rows - 1) / s_predict_strip_rows;
                predict_dispatch(
                    meta,
                    predictor,
                    [&]<typename U, bool Fmap, bool Signmag, size_t Stride>()
                    {
                        parallel_for(
                            strips,
                            nthreads,
                            [&](const size_t s)
                            {
                                predict_forward_rows<U, Fmap, Signmag, Stride>(
                                    reinterpret_cast<const U*>(src),
                                    reinterpret_cast<U*>(dest),
                                    n,
                                    width,
                                    s * s_predict_strip_rows,
                                    std::min(rows, (s + 1) * s_predict_strip_rows));
                            });
                    });
            }

            /// The 2D predictor recorded in a chunk's header (`s_predict_meta`), with its row width and `residual`
            /// meta.
            struct chunk_prediction
            {
                uint8_t predictor = s_predict_none;
                size_t width = 0;
                uint8_t meta = 0;
            };

            inline chunk_prediction chunk_predictor(const std::span<const std::byte> chunk)
            {
                if (chunk.size() < BLOSC_EXTENDED_HEADER_LENGTH)
                {
                    return {};
                }
                const auto byte = [&](const size_t offset) { return std::to_integer<uint8_t>(chunk[offset]); };
                constexpr size_t codes = BLOSC2_CHUNK_FILTER_CODES;
                constexpr size_t metas = BLOSC2_CHUNK_FILTER_META;
                constexpr size_t last = BLOSC2_MAX_FILTERS - 1;
                constexpr uint8_t extended = BLOSC_DOSHUFFLE | BLOSC_DOBITSHUFFLE;
                if ((byte(BLOSC2_CHUNK_FLAGS) & extended) != extended || byte(codes + last) != s_planes_filter_id)
                {
                    return {};
                }
                const uint8_t predictor = byte(metas + s_predict_meta);
                if (predictor == s_predict_none)
                {
                    return {};
                }
                return {
                    predictor,
                    size_t{byte(metas)} | (size_t{byte(metas + 1)} << 8) | (size_t{byte(metas + 2)} << 16),
                    byte(metas + last)};
            }

            /// Undo a chunk's 2D prediction (if any) in the decompressed `data` of `nbytes`, strips in parallel.
            inline void unpredict_chunk(
                const std::span<const std::byte> chunk,
                std::byte* data,
                const size_t nbytes,
                const int nthreads)
            {
                const auto prediction = chunk_predictor(chunk);
                if (prediction.predictor == s_predict_none || prediction.width == 0)
                {
                    return;
                }
                const size_t n = nbytes / (prediction.meta & 0x0f);
                const size_t width = prediction.width;
                const size_t rows = (n + width - 1) / width;
                const size_t strips = (rows + s_predict_strip_rows - 1) / s_predict_strip_rows;
                const bool known = predict_dispatch(
                    prediction.meta,
                    prediction.predictor,
                    [&]<typename U, bool Fmap, bool Signmag, size_t Stride>()
                    {
                        parallel_for(
                            strips,
                            nthreads,
                            [&](const size_t s)
                            {
                                predict_backward_rows<U, Fmap, Signmag, Stride>(
                                    reinterpret_cast<U*>(data),
                                    n,
                                    width,
                                    s * s_predict_strip_rows,
                                    std::min(rows, (s + 1) * s_predict_strip_rows));
                            });
                    });
                if (!known)
                {
                    throw std::runtime_error(
                        std::format("Unknown 2D predictor {} in a blosc2 chunk", prediction.predictor));
                }
            }

            /// Decompress a 2D chunk into `out` strip by strip, each strip's blocks decoded (`blosc2_getitem_ctx`) and
            /// inverted by one pool task: one dispatch instead of blosc2's threaded pass and then the inverse's, with
            /// the strip still in cache. Returns the decompressed size, or 0 if the chunk is not 2D (or would not
            /// split) and takes the plain path. A 1.44 MB CFA chunk at 32 threads: blosc2 ~75 + inverse ~75 us as two
            /// passes.
            inline size_t decompress_strips(
                const std::span<const std::byte> chunk,
                const std::span<std::byte> out,
                const int nthreads)
            {
                const auto prediction = chunk_predictor(chunk);
                int32_t nbytes = 0;
                int32_t cbytes = 0;
                int32_t blocksize = 0;
                if (prediction.predictor == s_predict_none || prediction.width == 0 || nthreads <= 1 ||
                    blosc2_cbuffer_sizes(chunk.data(), &nbytes, &cbytes, &blocksize) < 0 || nbytes <= 0 ||
                    static_cast<size_t>(nbytes) > out.size())
                {
                    return 0;
                }
                const size_t typesize = prediction.meta & 0x0f;
                const size_t n = static_cast<size_t>(nbytes) / typesize;
                const size_t width = prediction.width;
                const size_t rows = (n + width - 1) / width;
                const size_t strips = (rows + s_predict_strip_rows - 1) / s_predict_strip_rows;
                if (strips < 2 || n * typesize != static_cast<size_t>(nbytes))
                {
                    return 0;
                }
                std::atomic<int> error{0};
                const bool known = predict_dispatch(
                    prediction.meta,
                    prediction.predictor,
                    [&]<typename U, bool Fmap, bool Signmag, size_t Stride>()
                    {
                        parallel_for(
                            strips,
                            nthreads,
                            [&](const size_t s)
                            {
                                // ponytail: one serial context per pool thread, leaked with the pool (no threads of its
                                // own).
                                thread_local blosc2_context* const serial = []
                                {
                                    blosc2_dparams params = BLOSC2_DPARAMS_DEFAULTS;
                                    params.nthreads = 1;
                                    return blosc2_create_dctx(params);
                                }();
                                const size_t row_begin = s * s_predict_strip_rows;
                                const size_t row_end = std::min(rows, row_begin + s_predict_strip_rows);
                                const size_t begin = row_begin * width;
                                const size_t count = std::min(n, row_end * width) - begin;
                                const int got = blosc2_getitem_ctx(
                                    serial,
                                    chunk.data(),
                                    static_cast<int32_t>(chunk.size()),
                                    static_cast<int>(begin),
                                    static_cast<int>(count),
                                    out.data() + begin * typesize,
                                    static_cast<int32_t>(count * typesize));
                                if (got != static_cast<int>(count * typesize))
                                {
                                    error = got < 0 ? got : BLOSC2_ERROR_DATA;
                                    return;
                                }
                                predict_backward_rows<U, Fmap, Signmag, Stride>(
                                    reinterpret_cast<U*>(out.data()),
                                    n,
                                    width,
                                    row_begin,
                                    row_end);
                            });
                    });
                if (!known)
                {
                    throw std::runtime_error(
                        std::format("Unknown 2D predictor {} in a blosc2 chunk", prediction.predictor));
                }
                if (error != 0)
                {
                    throw std::runtime_error(
                        std::format("Error code {} while decompressing blosc2 chunk", error.load()));
                }
                return static_cast<size_t>(nbytes);
            }

            /// A buffer for the residuals of a 2D chunk, from and back to a few kept for the process: a fresh one costs
            /// page faults (~140 us per MB, as much as compressing a small chunk) on every image.
            // ponytail: at most 4 buffers of at most one default chunk kept; per-size pools if bigger chunks need it.
            class residual_buffer
            {
            public:
                residual_buffer() = default;

                explicit residual_buffer(const size_t size)
                {
                    {
                        std::scoped_lock lock(mutex());
                        auto& kept = buffers();
                        const auto it =
                            std::find_if(kept.begin(), kept.end(), [size](const auto& b) { return b.size() >= size; });
                        if (it != kept.end())
                        {
                            data = std::move(*it);
                            kept.erase(it);
                        }
                    }
                    if (data.size() < size)
                    {
                        data = util::default_init_vector<std::byte>(size);
                    }
                }

                residual_buffer(residual_buffer&& other) noexcept
                    : data(std::move(other.data))
                {
                }

                residual_buffer& operator=(residual_buffer&& other) noexcept
                {
                    if (this != &other)
                    {
                        give_back();
                        data = std::move(other.data);
                    }
                    return *this;
                }

                residual_buffer(const residual_buffer&) = delete;
                residual_buffer& operator=(const residual_buffer&) = delete;

                ~residual_buffer()
                {
                    give_back();
                }

                util::default_init_vector<std::byte> data;

            private:
                void give_back()
                {
                    if (data.empty() || data.size() > s_default_chunk_bytes)
                    {
                        return;
                    }
                    std::scoped_lock lock(mutex());
                    if (buffers().size() < 4)
                    {
                        buffers().push_back(std::move(data));
                    }
                    data = {};
                }

                static std::mutex& mutex()
                {
                    static std::mutex value;
                    return value;
                }

                static std::vector<util::default_init_vector<std::byte>>& buffers()
                {
                    static std::vector<util::default_init_vector<std::byte>> value;
                    return value;
                }
            };

            /// Compress `nbytes` at `src` with `context` into `chunk`. An adaptive context (`is_adaptive`) picks the
            /// pipeline per chunk (`choose_filter`); the chunk header records the filters and the 2D predictor that
            /// ran, so decoding needs no choice.
            /// `colour`: `src` holds differences to a parent channel's chunk; the header then gets
            /// `s_colour_filter_id`.
            inline size_t compress_bytes(
                context_raw_ptr context,
                const std::byte* src,
                const size_t nbytes,
                std::span<std::byte> chunk,
                const bool colour = false)
            {
                init_filters();
                blosc2_cparams cparams;
                blosc2_ctx_get_cparams(context, &cparams);
                const auto block = static_cast<size_t>(cparams.blocksize);
                const std::byte* input = src;
                residual_buffer buffer;
                std::byte* residuals = nullptr;
                const size_t width = is_adaptive(cparams) ? context_width(cparams) : 0;
                // Only 2D chunks keep the row width in their header: the others are written exactly as before it.
                blosc2_cparams plain = cparams;
                std::fill_n(plain.filters_meta, s_predict_meta, uint8_t{0});
                // The parameters of `context` as it ends up, for the colour marker.
                blosc2_cparams chosen = cparams;
                if (width != 0)
                {
                    context = cached_context(plain);
                    chosen = plain;
                }
                if (is_adaptive(cparams) && block > 0 && nbytes >= 2 * block)
                {
                    const uint8_t meta = cparams.filters_meta[BLOSC2_MAX_FILTERS - 1];
                    const size_t typesize = static_cast<size_t>(cparams.typesize);
                    chunk_filter choice = chunk_filter::shuffle;
                    bool estimated = false;
                    if (!prefer_shuffle(src, nbytes, block, typesize, cparams.compcode))
                    {
                        estimated = true;
                        meta_dispatch(
                            meta,
                            [&]<typename U, bool Fmap, bool Signmag>()
                            {
                                choice =
                                    choose_filter<U, Fmap, Signmag>(src, nbytes / typesize, width, cparams.compcode);
                            });
                    }
                    if (choice == chunk_filter::shuffle)
                    {
                        chosen = shuffle_filters(cparams);
                        if (estimated && cparams.compcode == BLOSC_ZSTD)
                        {
                            // Noisy float chunks (`choose_filter`'s lane estimate): their byte lanes shrink by entropy
                            // alone, so the lowest level gives the same bytes (-0.1% on F91) for -27% compress time.
                            chosen.clevel = 1;
                        }
                        context = cached_context(chosen);
                    }
                    else if (choice != chunk_filter::residual)
                    {
                        // A filter id older builds do not know, so they refuse these chunks instead of misreading them.
                        blosc2_cparams raw = choice == chunk_filter::raw ? plain : cparams;
                        raw.filters[BLOSC2_MAX_FILTERS - 1] = s_planes_filter_id;
                        raw.filters_meta[BLOSC2_MAX_FILTERS - 1] = static_cast<uint8_t>(meta | s_residual_raw);
                        if (choice != chunk_filter::raw)
                        {
                            const uint8_t predictor = choice == chunk_filter::med ? s_predict_med : s_predict_bayer;
                            raw.filters_meta[s_predict_meta] = predictor;
                            buffer = residual_buffer(nbytes);
                            residuals = buffer.data.data();
                            predict_chunk(src, residuals, nbytes / typesize, width, meta, predictor, cparams.nthreads);
                            std::memcpy(
                                residuals + nbytes / typesize * typesize,
                                src + nbytes / typesize * typesize,
                                nbytes % typesize);
                            input = residuals;
                        }
                        chosen = raw;
                        context = cached_context(raw);
                    }
                }
                if (colour)
                {
                    chosen.filters[s_colour_slot] = s_colour_filter_id;
                    context = cached_context(chosen);
                }
                const int cbytes = blosc2_compress_ctx(
                    context,
                    static_cast<const void*>(input),
                    static_cast<int32_t>(nbytes),
                    static_cast<void*>(chunk.data()),
                    static_cast<int32_t>(chunk.size()));
                if (cbytes < 0)
                {
                    throw std::runtime_error(
                        std::format("Unable to compress context using Blosc2 with error code {}", cbytes));
                }
                return static_cast<size_t>(cbytes);
            }
        } // namespace detail

        /// Compress the `data` into `chunk` using the provided `context`.
        ///
        /// Applies Blosc2 compression to `data` and stores the result in `chunk`; a context with our default
        /// `residual` pipeline picks that or byte shuffle per chunk (`detail::compress_bytes`).
        ///
        /// \tparam T The data type of the input buffer.
        /// \param context A raw pointer to the Blosc2 compression context.
        /// \param data The input data to be compressed.
        /// \param chunk The output chunk where compressed data will be stored.
        /// \param colour Whether `data` holds colour-predicted differences (marks the chunk with the colour filter).
        /// \returns The compressed byte size of the chunk, including blosc2's header.
        /// \throws std::runtime_error if compression fails, with the Blosc2 error code.
        template<typename T>
        size_t compress(
            context_raw_ptr context,
            std::span<const T> data,
            std::span<std::byte> chunk,
            const bool colour = false)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            return detail::compress_bytes(
                context,
                reinterpret_cast<const std::byte*>(data.data()),
                data.size_bytes(),
                chunk,
                colour);
        }

        /// Compress a mutable span: forwards `data` as `std::span<const T>` to the overload above.
        /// (Not a copydoc: doxygen resolves the const-span signature back to this overload and reports a recursion.)
        template<typename T>
        size_t compress(
            context_raw_ptr context,
            std::span<T> data,
            std::span<std::byte> chunk,
            const bool colour = false)
        {
            return compress(context, std::span<const T>(data), chunk, colour);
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
        template<typename T>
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
        template<typename T>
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
            detail::thread_pool()
                .submit_loop(
                    size_t{0},
                    (bytes.size() + slice - 1) / slice,
                    [&](const size_t i)
                    {
                        const size_t offset = i * slice;
                        std::memcpy(out.data() + offset, bytes.data() + offset, std::min(slice, bytes.size() - offset));
                    })
                .wait();
            return out;
        }

        template<typename T>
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

        /// `colour`: `data` holds differences to a parent channel's chunk (see `detail::colour_forward`).
        template<typename T>
        util::default_init_vector<std::byte> compress_to_chunk(
            context_raw_ptr context,
            std::span<const T> data,
            const bool colour = false)
        {
            _COMPRESSED_PROFILE_FUNCTION();

            const auto required_size = min_compressed_size(data.size_bytes());

            if (auto pool = NAMESPACE_COMPRESSED_IMAGE::detail::scratch_pool_registry::current())
            {
                auto lease = pool->acquire(required_size);
                auto scratch = lease.span();
                const auto csize = compress(context, data, scratch, colour);
                return copy_chunk(std::span<const std::byte>(scratch.data(), csize));
            }

            util::default_init_vector<std::byte> scratch(required_size);
            const auto csize = compress(context, data, std::span<std::byte>(scratch), colour);
            return copy_chunk(std::span<const std::byte>(scratch.data(), csize));
        }

        template<typename T>
        util::default_init_vector<std::byte> compress_to_chunk(context_ptr& context, std::span<T> data)
        {
            return compress_to_chunk(context.get(), data);
        }

        template<typename T>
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
        template<typename T>
        size_t decompress(context_raw_ptr context, std::span<T> buffer, std::span<const std::byte> chunk)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            detail::init_filters();
            if (buffer.size() * sizeof(T) > std::numeric_limits<int32_t>::max())
            {
                throw std::out_of_range(
                    std::format(
                        "Blosc2 chunk size may not exceed numeric limit of int32_t, got {:L} which would exceed that",
                        buffer.size() * sizeof(T)));
            }

            blosc2_dparams dparams;
            blosc2_ctx_get_dparams(context, &dparams);
            if (const size_t strips =
                    detail::decompress_strips(chunk, std::as_writable_bytes(buffer), dparams.nthreads))
            {
                return strips;
            }
            int decompressed_size = blosc2_decompress_ctx(
                context,
                static_cast<const void*>(chunk.data()),
                static_cast<int32_t>(chunk.size()),
                buffer.data(),
                static_cast<int32_t>(buffer.size() * sizeof(T)));

            if (decompressed_size < 0)
            {
                throw std::runtime_error(
                    std::format("Error code {} while decompressing blosc2 chunk", decompressed_size));
            }
            detail::unpredict_chunk(
                chunk,
                reinterpret_cast<std::byte*>(buffer.data()),
                static_cast<size_t>(decompressed_size),
                dparams.nthreads);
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
        template<typename T>
        size_t decompress(context_ptr& context, std::span<T> buffer, std::span<const std::byte> chunk)
        {
            return decompress(context.get(), buffer, chunk);
        }

        /// Set the filter pipeline of `cparams` for elements of type T: our `residual` filter (fmap for floats, left
        /// delta, sign fold, bit planes) for every codec; `detail::compress_bytes` swaps in byte shuffle for chunks
        /// where that compresses better.
        ///
        /// `row_width` (pixels per row of the chunks, 0 unknown) enables the 2D predictors; it goes into the meta bytes
        /// of the unused filter slots (`s_predict_meta`), so widths from 2^24 on disable them.
        template<typename T>
        void set_filters(blosc2_cparams& cparams, const size_t row_width = 0)
        {
            std::fill(std::begin(cparams.filters), std::end(cparams.filters), uint8_t{BLOSC_NOFILTER});
            std::fill(std::begin(cparams.filters_meta), std::end(cparams.filters_meta), uint8_t{0});
            cparams.filters[BLOSC2_MAX_FILTERS - 1] = s_residual_filter_id;
            cparams.filters_meta[BLOSC2_MAX_FILTERS - 1] = residual_meta<T>();
            if (row_width < (size_t{1} << 24))
            {
                cparams.filters_meta[0] = static_cast<uint8_t>(row_width & 0xFF);
                cparams.filters_meta[1] = static_cast<uint8_t>((row_width >> 8) & 0xFF);
                cparams.filters_meta[2] = static_cast<uint8_t>((row_width >> 16) & 0xFF);
            }
        }

        /// Create blosc2 compression parameters for the given input.
        template<typename T>
        blosc2_cparams create_blosc2_cparams(
            schunk_ptr& schunk,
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
                        nthreads));
            }
            nthreads = std::max(nthreads, static_cast<size_t>(1));

            assert(std::numeric_limits<int32_t>::max() > block_size);

            detail::init_filters();
            blosc2_cparams cparams = BLOSC2_CPARAMS_DEFAULTS;
            cparams.blocksize = static_cast<int32_t>(block_size);
            ;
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
        template<typename T>
        blosc2_cparams create_blosc2_cparams(
            size_t nthreads,
            enums::codec codec,
            uint8_t compression_level,
            size_t block_size,
            size_t row_width = 0)
        {
            if (nthreads > std::numeric_limits<int16_t>::max())
            {
                throw std::out_of_range(
                    std::format(
                        "Number of threads may not exceed {}, got {:L}",
                        std::numeric_limits<int16_t>::max(),
                        nthreads));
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
            set_filters<T>(cparams, row_width);

            return cparams;
        }

        /// Create a blosc2 compression context with the given number of threads.
        template<typename T>
        blosc2::context_ptr create_compression_context(
            schunk_ptr& schunk,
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

        template<typename T>
        blosc2::context_ptr create_compression_context(
            size_t nthreads,
            enums::codec codec,
            uint8_t compression_level,
            size_t block_size,
            size_t row_width = 0)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            detail::init_filters();
            auto cparams = create_blosc2_cparams<T>(nthreads, codec, compression_level, block_size, row_width);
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
                        nthreads));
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
                        nthreads));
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
        template<typename T>
        size_t chunk_num_elements(const std::span<const std::byte> chunk)
        {
            int32_t nbytes{};
            int32_t cbytes{};
            int32_t blocksize{};
            auto res = blosc2_cbuffer_sizes(static_cast<const void*>(chunk.data()), &nbytes, &cbytes, &blocksize);
            if (res < 0)
            {
                throw std::runtime_error(
                    std::format("Unable to find buffer sizes due to blosc2 error: {}", map_error_code(res)));
            }

            assert(nbytes > 0);
            assert(nbytes % sizeof(T) == 0);

            return static_cast<size_t>(nbytes) / sizeof(T);
        }
    } // namespace blosc2
} // namespace NAMESPACE_COMPRESSED_IMAGE
