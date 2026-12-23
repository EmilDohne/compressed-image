#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <future>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "compressed/blosc2/typedefs.h"
#include "compressed/blosc2/wrapper.h"
#include "compressed/containers/chunk_span.h"
#include "compressed/context.h"
#include "compressed/cuda/compression.h"
#include "compressed/detail/scoped_timer.h"
#include "compressed/enums.h"
#include "compressed/logger.h"
#include "compressed/macros.h"
#include "compressed/util.h"

namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace detail
    {
        /// Bytes of consecutive gpu chunks the channel iterator decompresses, and compresses back, per call.
        /// Unlike cpu-compressors, gpu-compressors can process many more batches in one go and are most of the time
        /// bound by the number of calls we make. We therefore look-ahead for those operations and decompress
        /// (potentially) multiple chunks at a time.
        inline constexpr size_t s_iterator_window_bytes = size_t{32} << 20;

        /// The compressed gpu chunk at `index`, nullptr for cpu chunks.
        template <typename T>
        const cuda::compressed_chunk<T>* compressed_gpu_chunk(const schunk<T>& _schunk, const size_t index)
        {
            return _schunk.gpu_chunk_at(index);
        }

        /// The compressed gpu chunk at `index`, nullptr for cpu chunks and lazy (single value) ones.
        template <typename T>
        const cuda::compressed_chunk<T>* compressed_gpu_chunk(const lazy_schunk<T>& _schunk, const size_t index)
        {
            const auto* chunk = _schunk.gpu_chunk_at(index);
            return chunk ? std::get_if<gpu_chunk<T>>(&chunk->value) : nullptr;
        }

        /// Serializes reading a sibling channel's chunks with replacing chunks: iterating a colour group's channels
        /// together (zip) writes them back concurrently.
        /// \note This is a global lock rather than a per-group lock for simplicity. If it ever turns out that compressing
        /// multiple groups in parallel is a common access pattern this may need revisiting.
        inline std::mutex& sibling_chunks_mutex()
        {
            static std::mutex mutex;
            return mutex;
        }

        /// Compress modified gpu chunks back into `schunk` at `indices`, each predicted from the current chunk of a
        /// colour-group sibling where that pays (`compress_batch_against`), so editing keeps the cross-channel gain.
        /// Only chunks whose group was predicted at that index (`compressed_chunk::cross_group`) are tried: the others
        /// did not pay at construction, and trying costs a decode of the siblings' chunks.
        /// ponytail: misses an edit that makes an unpredicted group correlate; try every chunk if that ever matters.
        template <typename T>
        void store_gpu_chunks(
            schunk_var<T>& schunk,
            std::span<const std::weak_ptr<schunk_var<T>>> siblings,
            std::span<const size_t> indices,
            std::span<const std::span<const T>> inputs,
            const cuda::nvcomp_context& context,
            const enums::codec codec
        )
        {
            std::vector<std::array<std::shared_ptr<const cuda::compressed_chunk<T>>, 2>> candidates(indices.size());
            std::vector<char> took_part(indices.size(), 0);
            {
                const std::lock_guard lock(sibling_chunks_mutex());
                std::vector<const cuda::compressed_chunk<T>*> old(indices.size(), nullptr);
                std::visit(
                    [&](const auto& _schunk)
                    {
                        for (size_t k = 0; k < indices.size(); ++k)
                        {
                            old[k] = compressed_gpu_chunk(_schunk, indices[k]);
                            took_part[k] = old[k] && old[k]->cross_group;
                        }
                    },
                    schunk
                );
                for (size_t s = 0; s < std::min<size_t>(2, siblings.size()); ++s)
                {
                    const auto sibling = siblings[s].lock();
                    if (!sibling)
                    {
                        continue;
                    }
                    std::visit(
                        [&](const auto& _schunk)
                        {
                            for (size_t k = 0; k < indices.size() && indices[k] < _schunk.num_chunks(); ++k)
                            {
                                if (const auto* chunk = compressed_gpu_chunk(_schunk, indices[k]))
                                {
                                    candidates[k][s] = chunk->share();
                                }
                            }
                        },
                        *sibling
                    );
                }
                for (size_t k = 0; k < indices.size(); ++k)
                {
                    if (!took_part[k])
                    {
                        candidates[k] = {};
                    }
                }
            }

            cuda::device_guard guard(context.gpu_device);
            std::vector<cuda::compressed_chunk<T>> chunks;
            auto compressor = cuda::make_compressor<T>(codec);
            std::visit(
                [&](auto& _compressor)
                {
                    chunks = _compressor.compress_batch_against(
                        inputs,
                        std::span<const std::array<std::shared_ptr<const cuda::compressed_chunk<T>>, 2>>(candidates),
                        context
                    );
                },
                compressor
            );
            const std::lock_guard lock(sibling_chunks_mutex());
            std::visit(
                [&](auto& _schunk)
                {
                    for (size_t k = 0; k < indices.size(); ++k)
                    {
                        chunks[k].cross_group = took_part[k];
                        _schunk.set_chunk(std::move(chunks[k]), indices[k]);
                    }
                },
                schunk
            );
        }
    }

    /// Single-pass (input) iterator over the decompressed chunks of a channel. Copies share one decompression state,
    /// so advancing any copy advances all of them.
    ///
    /// Chunks are decompressed a window at a time: `detail::s_iterator_window_bytes` of gpu chunks in one batched
    /// call, or one cpu chunk. While the caller works on one window the next one is already decompressed in the
    /// background, and the modified chunks of the previous one are compressed back in the background: up to three
    /// windows are held at once. The mutable iterator stores its modifications once the iteration moves past the last chunk or the
    /// iterator (with all its copies) is destroyed, earlier ones may still be in flight until then.
    template <typename T>
    struct channel_iterator
    {
        using storage_type = std::remove_const_t<T>;
        using schunk_pointer = schunk_var_ptr<storage_type>;

        using iterator_category = std::input_iterator_tag;
        using difference_type = std::ptrdiff_t;
        using value_type = container::chunk_span<T>;
        using pointer = void;
        using reference = value_type;

        channel_iterator() = default;

        channel_iterator(
            schunk_pointer schunk,
            size_t chunk_index,
            size_t num_chunks,
            size_t width,
            size_t height,
            enums::codec codec,
            uint8_t compression_level,
            size_t num_threads,
            size_t block_size,
            size_t chunk_size,
            size_t tile_width = 0,
            size_t tile_height = 0,
            std::vector<std::weak_ptr<schunk_var<storage_type>>> siblings = {}
        )
            : m_state(
                std::make_shared<state>(
                    std::move(schunk),
                    detail::scratch_pool_registry::get_or_create_for_channel(),
                    chunk_index,
                    num_chunks,
                    width,
                    height,
                    codec,
                    compression_level,
                    num_threads,
                    block_size,
                    chunk_size,
                    tile_width,
                    tile_height,
                    std::move(siblings)
                )
            )
        {
        }

        value_type operator*() const
        {
            ensure_dereferenceable();
            return m_state->load(m_state->chunk_index);
        }

        channel_iterator& operator++()
        {
            ensure_state();

            if (m_state->chunk_index < m_state->num_chunks)
            {
                ++m_state->chunk_index;
            }

            // Past the last chunk: store everything now, so the channel holds the result as soon as the loop ends
            // rather than when the iterator is destroyed.
            if (m_state->chunk_index == m_state->num_chunks)
            {
                m_state->finish();
            }
            return *this;
        }

        /// Returns nothing: a copy would share the advanced state, so it could not refer to the previous chunk.
        void operator++(int)
        {
            ++(*this);
        }

        bool operator==(const channel_iterator& other) const noexcept
        {
            if (!m_state || !other.m_state)
            {
                return !m_state && !other.m_state;
            }

            return m_state->schunk == other.m_state->schunk && m_state->chunk_index == other.m_state->chunk_index;
        }

        bool operator!=(const channel_iterator& other) const noexcept
        {
            return !(*this == other);
        }

    private:
        using buffer_type = util::default_init_vector<storage_type>;

        /// Decompressed chunks [begin, end) of the channel.
        struct window
        {
            size_t begin = 0;
            size_t end = 0;
            std::vector<buffer_type> buffers;
            std::vector<uint8_t> dirty;
        };

        struct state
        {
            state(
                schunk_pointer schunk_,
                std::shared_ptr<detail::scratch_buffer_pool> scratch_pool_,
                size_t chunk_index_,
                size_t num_chunks_,
                size_t width_,
                size_t height_,
                enums::codec codec_,
                uint8_t compression_level_,
                size_t num_threads_,
                size_t block_size_,
                size_t chunk_size_,
                size_t tile_width_,
                size_t tile_height_,
                std::vector<std::weak_ptr<schunk_var<storage_type>>> siblings_
            )
                : schunk(std::move(schunk_)),
                  siblings(std::move(siblings_)),
                  scratch_pool(std::move(scratch_pool_)),
                  chunk_index(chunk_index_),
                  num_chunks(num_chunks_),
                  width(width_),
                  height(height_),
                  codec(codec_),
                  compression_level(compression_level_),
                  num_threads(num_threads_),
                  block_size(block_size_),
                  chunk_size(chunk_size_),
                  tile_width(tile_width_),
                  tile_height(tile_height_),
                  // Cpu chunks are one blosc2 call on all threads each: a window of several only costs memory.
                  window_chunks(
                      enums::is_gpu_codec(codec_)
                          ? std::max<size_t>(1, detail::s_iterator_window_bytes / std::max<size_t>(1, chunk_size_))
                          : 1
                  )
            {
            }

            state(const state&) = delete;
            state& operator=(const state&) = delete;

            ~state()
            {
                // Iterators must not throw from destructors, but losing the modified chunks must not go unnoticed.
                try
                {
                    finish();
                }
                catch (const std::exception& e)
                {
                    NAMESPACE_COMPRESSED_IMAGE::get_logger()->error("compressed::channel_iterator: storing the modified chunks failed: {}", e.what());
                }
                catch (...)
                {
                    NAMESPACE_COMPRESSED_IMAGE::get_logger()->error("compressed::channel_iterator: storing the modified chunks failed.");
                }
            }

            schunk_pointer schunk = nullptr;
            /// The colour-group siblings' storage, see `detail::store_gpu_chunks`.
            std::vector<std::weak_ptr<schunk_var<storage_type>>> siblings{};
            std::shared_ptr<detail::scratch_buffer_pool> scratch_pool = nullptr;
            size_t chunk_index = 0;
            size_t num_chunks = 0;
            size_t width = 0;
            size_t height = 0;
            enums::codec codec = enums::codec::lz4;
            uint8_t compression_level = 9;
            size_t num_threads = 1;
            size_t block_size = 0;
            size_t chunk_size = 0;
            size_t tile_width = 0;
            size_t tile_height = 0;
            size_t window_chunks = 1;

            std::optional<compression_context_var> context{};

            window current{};
            window spare{};                   ///< Buffers of a finished window, reused by the next read.
            std::future<window> prefetch{};   ///< The window after `current`, being decompressed.
            std::future<window> writeback{};  ///< The window before `current`, being compressed back.

            /// The chunk at `index`, decompressed; the mutable iterator marks it modified.
            value_type load(const size_t index)
            {
                if (index < current.begin || index >= current.end)
                {
                    advance(index);
                }

                const size_t slot = index - current.begin;
                if constexpr (!std::is_const_v<T>)
                {
                    current.dirty[slot] = true;
                }
                auto& buffer = current.buffers[slot];
                return value_type(
                    std::span<T>(buffer.data(), buffer.size()),
                    width,
                    height,
                    index,
                    chunk_size / sizeof(storage_type),
                    tile_width,
                    tile_height
                );
            }

            /// Wait for the background work, then store the modified chunks of the current window.
            void finish()
            {
                if (prefetch.valid())
                {
                    prefetch.get();
                }
                if (writeback.valid())
                {
                    writeback.get();
                }
                current = store(std::move(current));
            }

        private:
            /// Make the window holding `index` current: the previous one goes to the background writeback, the
            /// prefetched one (or a synchronous read if the caller skipped past it) becomes current, and the read of
            /// the window after it starts.
            void advance(const size_t index)
            {
                ensure_context();

                // At most one writeback in flight: bounds the iterator to three windows.
                if (writeback.valid())
                {
                    recycle(writeback.get());
                }
                if (std::ranges::find(current.dirty, uint8_t{1}) != current.dirty.end())
                {
                    writeback = std::async(
                        std::launch::async,
                        [this, w = std::move(current)]() mutable
                        {
                            return store(std::move(w));
                        }
                    );
                }
                else
                {
                    recycle(std::move(current));
                }
                current = {};

                if (prefetch.valid())
                {
                    window next = prefetch.get();
                    if (index >= next.begin && index < next.end)
                    {
                        current = std::move(next);
                    }
                    else
                    {
                        recycle(std::move(next));
                    }
                }
                if (current.buffers.empty())
                {
                    current = read(index, std::exchange(spare.buffers, {}));
                }

                if (current.end < num_chunks)
                {
                    prefetch = std::async(
                        std::launch::async,
                        [this, begin = current.end, buffers = std::exchange(spare.buffers, {})]() mutable
                        {
                            return read(begin, std::move(buffers));
                        }
                    );
                }
            }

            /// Keep the buffers of a window no longer in use for the next read.
            void recycle(window w)
            {
                if (spare.buffers.empty())
                {
                    spare = std::move(w);
                }
            }

            /// Decompress the window starting at chunk `begin` into `buffers` (reused where large enough), every gpu
            /// chunk of it in one batched call.
            window read(const size_t begin, std::vector<buffer_type> buffers) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                window w;
                w.begin = begin;
                w.end = std::min(begin + window_chunks, num_chunks);
                w.dirty.assign(w.end - w.begin, 0);
                buffers.resize(w.end - w.begin);

                std::vector<const cuda::compressed_chunk<storage_type>*> gpu_chunks;
                std::vector<std::span<storage_type>> gpu_outputs;
                std::visit(
                    [&](const auto& _schunk)
                    {
                        for (size_t idx = w.begin; idx < w.end; ++idx)
                        {
                            auto& buffer = buffers[idx - w.begin];
                            buffer.resize(_schunk.chunk_elements(idx));
                            if (const auto* chunk = detail::compressed_gpu_chunk(_schunk, idx))
                            {
                                gpu_chunks.push_back(chunk);
                                gpu_outputs.emplace_back(buffer);
                            }
                            else if (_schunk.is_gpu_chunk(idx))
                            {
                                // A lazy (single value) gpu chunk: filled on the host.
                                _schunk.chunk(std::span<storage_type>(buffer), idx);
                            }
                            else
                            {
                                // Cpu codecs; the lazy chunks of a gpu channel are cpu chunks too and never touch the
                                // (then missing) blosc2 context.
                                _schunk.chunk(decompression_context(), std::span<storage_type>(buffer), idx);
                            }
                        }
                    },
                    *schunk
                );

                if (!gpu_chunks.empty())
                {
                    cuda::device_guard guard(gpu_chunks.front()->context.gpu_device);
                    auto compressor = cuda::make_compressor<storage_type>(codec);
                    std::visit(
                        [&](auto& _compressor)
                        {
                            _compressor.decompress_batch(
                                std::span<const cuda::compressed_chunk<storage_type>* const>(gpu_chunks),
                                std::span<const std::span<storage_type>>(gpu_outputs)
                            );
                        },
                        compressor
                    );
                }
                w.buffers = std::move(buffers);
                return w;
            }

            /// Compress the modified chunks of `w` back into the schunk, gpu chunks in one batched call. Returns `w`
            /// (now clean) so its buffers can be reused.
            window store(window w)
            {
                _COMPRESSED_PROFILE_FUNCTION();
                std::vector<size_t> slots;
                for (size_t slot = 0; slot < w.dirty.size(); ++slot)
                {
                    if (w.dirty[slot])
                    {
                        slots.push_back(slot);
                    }
                }
                if (slots.empty())
                {
                    return w;
                }

                if (const auto* gpu = std::get_if<gpu_compression_context>(&*context))
                {
                    std::vector<std::span<const storage_type>> inputs;
                    std::vector<size_t> indices;
                    for (const size_t slot : slots)
                    {
                        inputs.emplace_back(w.buffers[slot]);
                        indices.push_back(w.begin + slot);
                    }
                    detail::store_gpu_chunks<storage_type>(*schunk, siblings, indices, inputs, gpu->ctx, codec);
                }
                else
                {
                    auto& compression_ctx = std::get<cpu_compression_context>(*context).compression_ctx;
                    std::visit(
                        [&](auto& _schunk)
                        {
                            for (const size_t slot : slots)
                            {
                                _schunk.set_chunk(
                                    compression_ctx,
                                    std::span<storage_type>(w.buffers[slot]),
                                    w.begin + slot,
                                    false
                                );
                            }
                        },
                        *schunk
                    );
                }
                std::ranges::fill(w.dirty, uint8_t{0});
                return w;
            }

            /// The blosc2 decompression context, nullptr with a gpu codec.
            blosc2::context_raw_ptr decompression_context() const
            {
                const auto* cpu = std::get_if<cpu_compression_context>(&*context);
                return cpu ? cpu->decompression_ctx.get() : nullptr;
            }

            /// Create the (de)compression context on the iterating thread, before any background work uses it.
            void ensure_context()
            {
                if (context.has_value())
                {
                    return;
                }

                if (enums::is_gpu_codec(codec))
                {
                    context = gpu_compression_context{
                        .ctx = cuda::make_compression_context<storage_type>(
                            codec,
                            cuda::current_device(),
                            block_size,
                            tile_width ? tile_width : width
                        )
                    };
                    return;
                }

                context = cpu_compression_context{
                    .compression_ctx = blosc2::create_compression_context<storage_type>(
                        num_threads,
                        codec,
                        compression_level,
                        block_size,
                        tile_width ? tile_width : width
                    ),
                    .decompression_ctx = blosc2::create_decompression_context(num_threads),
                    .nthreads = num_threads
                };
            }
        };

        std::shared_ptr<state> m_state{};

        void ensure_state() const
        {
            if (!m_state || !m_state->schunk)
            {
                throw std::runtime_error("Invalid channel iterator state.");
            }
        }

        void ensure_dereferenceable() const
        {
            ensure_state();

            if (m_state->chunk_index >= m_state->num_chunks)
            {
                throw std::out_of_range("Cannot dereference end channel iterator.");
            }
        }
    };
} // NAMESPACE_COMPRESSED_IMAGE
