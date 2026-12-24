/*
An iterator over the chunks of a channel, which decompresses them and compresses the modified ones again.

This header file includes the following:

channel_iterator
    The iterator.

detail::store_gpu_chunks
    Compresses the modified chunks of a gpu codec.
*/

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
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

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace detail
    {
        /// How many bytes of a channel the iterator decompresses and compresses per call if it uses a gpu codec.
        ///
        /// These codecs are faster for several chunks at once than for one after the other.
        inline constexpr size_t s_iterator_window_bytes = size_t{32} << 20;

        /// The compressed gpu chunk at `index`, nullptr for cpu chunks.
        template<typename T>
        const cuda::compressed_chunk<T>* compressed_gpu_chunk(const schunk<T>& _schunk, const size_t index)
        {
            return _schunk.gpu_chunk_at(index);
        }

        /// The compressed gpu chunk at `index`, nullptr for cpu chunks and those that only hold a single value.
        template<typename T>
        const cuda::compressed_chunk<T>* compressed_gpu_chunk(const lazy_schunk<T>& _schunk, const size_t index)
        {
            const auto* chunk = _schunk.gpu_chunk_at(index);
            return chunk ? std::get_if<gpu_chunk<T>>(&chunk->value) : nullptr;
        }

        /// Guards the chunks of all channels while they are replaced or read to predict another channel from them. The
        /// channels of a colour group may be modified at the same time by iterating over them together.
        inline std::mutex& sibling_chunks_mutex()
        {
            static std::mutex mutex;
            return mutex;
        }

        /// Compress modified chunks with a gpu codec and store them in a channel.
        ///
        /// If the chunks of the colour group were predicted from each other before (see
        /// `compressed_chunk::cross_group`), this tries to predict the new ones from the other channels as well.
        ///
        /// \param schunk   The channel to store the chunks in.
        /// \param siblings The other channels of the colour group, only the first two are used.
        /// \param indices  The indices of the chunks.
        /// \param inputs   The uncompressed data of each chunk.
        /// \param context  The compression context.
        /// \param codec    The gpu codec to use.
        template<typename T>
        void store_gpu_chunks(
            schunk_var<T>& schunk,
            std::span<const std::weak_ptr<schunk_var<T>>> siblings,
            std::span<const size_t> indices,
            std::span<const std::span<const T>> inputs,
            const cuda::nvcomp_context& context,
            const enums::codec codec)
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
                    schunk);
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
                        *sibling);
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
                        context);
                },
                compressor);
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
                schunk);
        }
    } // namespace detail

    /// An iterator over the decompressed chunks of a channel, which can only go over them once. All copies of an
    /// iterator share their state, so advancing one advances all of them.
    ///
    /// The next chunks are decompressed in the background and the modified ones are compressed in the background as
    /// well. All of them are stored once the iterator reaches the end or is destroyed together with its copies.
    template<typename T>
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
            std::vector<std::weak_ptr<schunk_var<storage_type>>> siblings = {})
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
                      std::move(siblings)))
        {
        }

        value_type operator*() const
        {
            this->ensure_dereferenceable();
            return m_state->load(m_state->chunk_index);
        }

        /// Keeps the pixels of the current chunk alive. The iterator only reuses their memory once this is released.
        ///
        /// Changes to the pixels are not stored anymore once the iterator moved on.
        std::shared_ptr<const void> chunk_owner() const
        {
            this->ensure_dereferenceable();
            return m_state->owner(m_state->chunk_index);
        }

        /// Wait until all modified chunks before the current window are stored.
        ///
        /// The channel must not be read before that, as the chunks are replaced in the background.
        void wait_for_stores()
        {
            this->ensure_state();
            m_state->wait_for_stores();
        }

        /// Store all modified chunks including the current one, which the iterator also does once it reaches the end.
        ///
        /// Unlike the destructor this throws if a chunk can not be compressed.
        void store()
        {
            this->ensure_state();
            m_state->finish();
        }

        channel_iterator& operator++()
        {
            this->ensure_state();

            if (m_state->chunk_index < m_state->num_chunks)
            {
                ++m_state->chunk_index;
            }

            // Store all modified chunks at the end of the loop, as the iterator may be destroyed a lot later.
            if (m_state->chunk_index == m_state->num_chunks)
            {
                m_state->finish();
            }
            return *this;
        }

        /// This returns nothing as a copy of the iterator advances as well.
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
        /// The pixels of a chunk, which `chunk_owner` shares with the caller.
        using buffer_type = std::shared_ptr<util::default_init_vector<storage_type>>;

        /// Several consecutive decompressed chunks of the channel.
        struct window
        {
            /// The index of the first chunk.
            size_t begin = 0;
            /// The index after the last chunk.
            size_t end = 0;
            std::vector<buffer_type> buffers;
            /// Whether each of the chunks may have been modified.
            std::vector<uint8_t> dirty;
        };

        /// The state shared by all copies of an iterator.
        struct state
        {
            state(
                schunk_pointer _schunk,
                std::shared_ptr<detail::scratch_buffer_pool> _scratch_pool,
                size_t _chunk_index,
                size_t _num_chunks,
                size_t _width,
                size_t _height,
                enums::codec _codec,
                uint8_t _compression_level,
                size_t _num_threads,
                size_t _block_size,
                size_t _chunk_size,
                size_t _tile_width,
                size_t _tile_height,
                std::vector<std::weak_ptr<schunk_var<storage_type>>> _siblings)
                : schunk(std::move(_schunk))
                , siblings(std::move(_siblings))
                , scratch_pool(std::move(_scratch_pool))
                , chunk_index(_chunk_index)
                , num_chunks(_num_chunks)
                , width(_width)
                , height(_height)
                , codec(_codec)
                , compression_level(_compression_level)
                , num_threads(_num_threads)
                , block_size(_block_size)
                , chunk_size(_chunk_size)
                , tile_width(_tile_width)
                , tile_height(_tile_height)
                , window_chunks(state::chunks_per_window(_codec, _chunk_size))
            {
            }

            state(const state&) = delete;
            state& operator=(const state&) = delete;

            ~state()
            {
                // The destructor must not throw, so log if the modified chunks are lost.
                try
                {
                    this->finish();
                }
                catch (const std::exception& e)
                {
                    NAMESPACE_COMPRESSED_IMAGE::get_logger()->error(
                        "Unable to store the modified chunks of a channel iterator: {}",
                        e.what());
                }
                catch (...)
                {
                    NAMESPACE_COMPRESSED_IMAGE::get_logger()->error(
                        "Unable to store the modified chunks of a channel iterator");
                }
            }

            schunk_pointer schunk = nullptr;
            /// The chunks of the other channels of the colour group, see `detail::store_gpu_chunks`.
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
            /// The buffers of the windows that are no longer needed, which are reused for the next ones.
            std::vector<buffer_type> spares{};
            /// The window after `current`, which is being decompressed.
            std::future<window> prefetch{};
            /// The window before `current`, which is being compressed.
            std::future<window> writeback{};

            /// Get the decompressed chunk at `index`. If the iterator is mutable the chunk is marked as modified.
            value_type load(const size_t index)
            {
                if (index < current.begin || index >= current.end)
                {
                    this->advance(index);
                }

                const size_t slot = index - current.begin;
                if constexpr (!std::is_const_v<T>)
                {
                    current.dirty[slot] = true;
                }
                auto& buffer = *current.buffers[slot];
                return value_type(
                    std::span<T>(buffer.data(), buffer.size()),
                    width,
                    height,
                    index,
                    chunk_size / sizeof(storage_type),
                    tile_width,
                    tile_height);
            }

            /// The buffer of the decompressed chunk at `index`.
            std::shared_ptr<const void> owner(const size_t index)
            {
                if (index < current.begin || index >= current.end)
                {
                    this->advance(index);
                }
                return current.buffers[index - current.begin];
            }

            /// Wait until the window before `current` is stored.
            void wait_for_stores()
            {
                if (writeback.valid())
                {
                    this->recycle(writeback.get());
                }
            }

            /// Wait for the background work and store the modified chunks of the current window.
            void finish()
            {
                if (prefetch.valid())
                {
                    prefetch.get();
                }
                this->wait_for_stores();
                current = this->store(std::move(current));
            }

        private:
            /// The number of chunks in a window. The cpu codecs use one as they already compress it with all threads.
            static size_t chunks_per_window(const enums::codec _codec, const size_t _chunk_size)
            {
                if (!enums::is_gpu_codec(_codec))
                {
                    return 1;
                }
                return std::max<size_t>(1, detail::s_iterator_window_bytes / std::max<size_t>(1, _chunk_size));
            }

            /// Move on to the window with the chunk at `index`. This starts to compress the previous one and to
            /// decompress the one after it.
            void advance(const size_t index)
            {
                this->ensure_context();

                // Wait for the previous writeback so there are never more than three windows.
                this->wait_for_stores();
                if (std::ranges::find(current.dirty, uint8_t{1}) != current.dirty.end())
                {
                    writeback = std::async(
                        std::launch::async,
                        [this, w = std::move(current)]() mutable { return this->store(std::move(w)); });
                }
                else
                {
                    this->recycle(std::move(current));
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
                        this->recycle(std::move(next));
                    }
                }
                if (current.buffers.empty())
                {
                    current = this->read(index, this->take_spares());
                }

                if (current.end < num_chunks)
                {
                    prefetch = std::async(
                        std::launch::async,
                        [this, begin = current.end, buffers = this->take_spares()]() mutable
                        { return this->read(begin, std::move(buffers)); });
                }
            }

            /// Keep the buffers of a window that is no longer needed for the next ones.
            void recycle(window w)
            {
                std::ranges::move(w.buffers, std::back_inserter(spares));
                // The caller may still hold those of the last chunks, so keep enough for two windows.
                if (spares.size() > 2 * window_chunks)
                {
                    spares.erase(spares.begin(), spares.end() - static_cast<std::ptrdiff_t>(2 * window_chunks));
                }
            }

            /// Take up to a window of the spare buffers that the caller does not hold anymore.
            std::vector<buffer_type> take_spares()
            {
                std::vector<buffer_type> free;
                for (auto& buffer : spares)
                {
                    if (free.size() < window_chunks && buffer.use_count() == 1)
                    {
                        free.push_back(std::move(buffer));
                    }
                }
                std::erase(spares, nullptr);
                // The other owners may have been released by another thread, whose reads have to finish first.
                std::atomic_thread_fence(std::memory_order_acquire);
                return free;
            }

            /// Decompress the window starting at the chunk `begin`.
            ///
            /// \param begin   The index of the first chunk.
            /// \param buffers The buffers of another window to reuse, may be empty.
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
                            if (!buffers[idx - w.begin])
                            {
                                buffers[idx - w.begin] = std::make_shared<util::default_init_vector<storage_type>>();
                            }
                            auto& buffer = *buffers[idx - w.begin];
                            buffer.resize(_schunk.chunk_elements(idx));
                            if (const auto* chunk = detail::compressed_gpu_chunk(_schunk, idx))
                            {
                                gpu_chunks.push_back(chunk);
                                gpu_outputs.emplace_back(buffer);
                            }
                            else if (_schunk.is_gpu_chunk(idx))
                            {
                                // This chunk only holds a single value.
                                _schunk.chunk(std::span<storage_type>(buffer), idx);
                            }
                            else
                            {
                                // This includes the chunks of a gpu codec that only hold a single value, for which the
                                // context is a nullptr but not used.
                                _schunk.chunk(this->decompression_context(), std::span<storage_type>(buffer), idx);
                            }
                        }
                    },
                    *schunk);

                if (!gpu_chunks.empty())
                {
                    cuda::device_guard guard(gpu_chunks.front()->context.gpu_device);
                    auto compressor = cuda::make_compressor<storage_type>(codec);
                    std::visit(
                        [&](auto& _compressor)
                        {
                            _compressor.decompress_batch(
                                std::span<const cuda::compressed_chunk<storage_type>* const>(gpu_chunks),
                                std::span<const std::span<storage_type>>(gpu_outputs));
                        },
                        compressor);
                }
                w.buffers = std::move(buffers);
                return w;
            }

            /// Compress and store the modified chunks of a window.
            ///
            /// \return The window, whose chunks are no longer marked as modified.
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
                        inputs.emplace_back(*w.buffers[slot]);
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
                                    std::span<storage_type>(*w.buffers[slot]),
                                    w.begin + slot,
                                    false);
                            }
                        },
                        *schunk);
                }
                std::ranges::fill(w.dirty, uint8_t{0});
                return w;
            }

            /// The decompression context for the cpu codecs, nullptr for the gpu codecs.
            blosc2::context_raw_ptr decompression_context() const
            {
                const auto* cpu = std::get_if<cpu_compression_context>(&*context);
                return cpu ? cpu->decompression_ctx.get() : nullptr;
            }

            /// Create the context if there is none yet. This has to be called before starting any background work.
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
                            tile_width ? tile_width : width)};
                    return;
                }

                context = cpu_compression_context{
                    .compression_ctx = blosc2::create_compression_context<storage_type>(
                        num_threads,
                        codec,
                        compression_level,
                        block_size,
                        tile_width ? tile_width : width),
                    .decompression_ctx = blosc2::create_decompression_context(num_threads),
                    .nthreads = num_threads};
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
            this->ensure_state();

            if (m_state->chunk_index >= m_state->num_chunks)
            {
                throw std::out_of_range("Cannot dereference end channel iterator.");
            }
        }
    };
} // namespace NAMESPACE_COMPRESSED_IMAGE
