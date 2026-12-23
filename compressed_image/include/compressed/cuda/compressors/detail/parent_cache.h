/*
A cache for the decompressed chunks other chunks are predicted from.
*/

#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "compressed/cuda/memory.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace detail
        {
            /// \brief Keeps decompressed chunks in device memory for the next batch that needs them.
            ///
            /// Decompressing a chunk that is predicted from another one decompresses its parent as well. If the
            /// channels of a colour group are decompressed one after the other they all need the same parents.
            ///
            /// The chunks are identified by their compressed data, which this does not keep alive. The size of the
            /// cache is limited by `gpu_settings::parent_cache_bytes`.
            ///
            /// \note A batch has to hold on to the buffers it gets from this until all work on them is done.
            class parent_cache
            {
            public:
                /// The decompressed data of a chunk.
                using buffer = std::shared_ptr<const cuda_device_buffer_async<std::byte>>;
                /// The compressed data of a chunk.
                using key = std::shared_ptr<const cuda_device_buffer_async<std::byte>>;

                static parent_cache& instance()
                {
                    static parent_cache cache;
                    return cache;
                }

                /// Start a new batch.
                ///
                /// \return The number of the batch, which is passed to all other functions.
                size_t begin_batch()
                {
                    return ++m_batches;
                }

                /// Get the decompressed data of a chunk, nullptr if it is not in the cache.
                buffer find(const key& compressed, const int device, const size_t batch)
                {
                    std::lock_guard lock(m_mutex);
                    const auto it = m_entries.find(compressed.get());
                    if (it == m_entries.end() || it->second.compressed.expired() || it->second.device != device)
                    {
                        return nullptr;
                    }
                    it->second.last_use = batch;
                    return it->second.decoded;
                }

                /// Whether `insert` would keep a chunk with a decompressed size of `bytes`. This removes unused entries
                /// if there is not enough space.
                bool has_room(const key& compressed, const size_t bytes, const size_t batch, const size_t budget)
                {
                    std::lock_guard lock(m_mutex);
                    if (const auto it = m_entries.find(compressed.get());
                        it != m_entries.end() && !it->second.compressed.expired())
                    {
                        return false;
                    }
                    this->make_room(bytes, batch, budget);
                    return m_bytes + bytes <= budget;
                }

                /// Add the decompressed data of a chunk if there is enough space for it.
                ///
                /// \param compressed The compressed data of the chunk.
                /// \param device     The device the data is on.
                /// \param decoded    The decompressed data, all work that writes to it has to be done.
                /// \param batch      The number of the batch.
                /// \param budget     The maximum size of the cache in bytes.
                void insert(
                    const key& compressed,
                    const int device,
                    buffer decoded,
                    const size_t batch,
                    const size_t budget)
                {
                    std::lock_guard lock(m_mutex);
                    if (const auto it = m_entries.find(compressed.get()); it != m_entries.end())
                    {
                        if (!it->second.compressed.expired())
                        {
                            return;
                        }
                        // This belongs to a chunk that was destroyed, whose address is used by another one now.
                        m_bytes -= it->second.decoded->bytes();
                        m_entries.erase(it);
                    }
                    this->make_room(decoded->bytes(), batch, budget);
                    if (m_bytes + decoded->bytes() > budget)
                    {
                        return;
                    }
                    m_bytes += decoded->bytes();
                    m_entries[compressed.get()] = entry{compressed, device, std::move(decoded), batch};
                }

            private:
                /// How many batches an entry is kept for after it was last used if there is not enough space.
                static constexpr size_t s_keep_batches = 8;

                /// Remove the entries of destroyed chunks and unused ones if there is no space for `bytes`. The mutex
                /// has to be locked by the caller.
                void make_room(const size_t bytes, const size_t batch, const size_t budget)
                {
                    if (m_bytes + bytes <= budget)
                    {
                        return;
                    }
                    for (auto it = m_entries.begin(); it != m_entries.end();)
                    {
                        if (it->second.compressed.expired() || it->second.last_use + s_keep_batches < batch)
                        {
                            m_bytes -= it->second.decoded->bytes();
                            it = m_entries.erase(it);
                        }
                        else
                        {
                            ++it;
                        }
                    }
                }

                struct entry
                {
                    std::weak_ptr<const cuda_device_buffer_async<std::byte>> compressed;
                    int device = 0;
                    buffer decoded;
                    size_t last_use = 0;
                };

                std::mutex m_mutex;
                std::unordered_map<const void*, entry> m_entries;
                size_t m_bytes = 0;
                std::atomic<size_t> m_batches{0};
            };
        } // namespace detail
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
