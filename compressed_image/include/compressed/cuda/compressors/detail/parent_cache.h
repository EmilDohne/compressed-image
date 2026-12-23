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
            /// \brief Decoded cross-channel parents kept on the device for the next batch that needs them again.
            ///
            /// Decoding a predicted chunk decodes its parent too (as scratch), so reading a colour group one channel
            /// per call decoded the parent once per member (+50% decode work into device memory), and the channel
            /// iterator decoded it once more to re-predict the written-back chunks. Scratch parents are kept here;
            /// a later batch copies them instead of decoding. Keyed by the compressed bytes, held weakly: a replaced
            /// or freed chunk never matches again and its entry is dropped. Entries are published only once their
            /// copy is complete and handed out as shared buffers a batch holds until it has synchronized, so frees
            /// never race a reader (only the synchronous decode paths use it).
            ///
            /// ponytail: one process-wide byte budget (gpu_settings::parent_cache_bytes), and an entry no batch has
            /// used in the last `s_keep_batches` batches makes room; per-image caches if several images interleave.
            class parent_cache
            {
            public:
                using buffer = std::shared_ptr<const cuda_device_buffer_async<std::byte>>;
                using key = std::shared_ptr<const cuda_device_buffer_async<std::byte>>;

                static parent_cache& instance()
                {
                    static parent_cache cache;
                    return cache;
                }

                /// A new batch: its number orders the entries' last use.
                size_t begin_batch()
                {
                    return ++m_batches;
                }

                /// The decoded bytes of the chunk with the compressed bytes `compressed`, null if not kept.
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

                /// Whether `insert` would keep `bytes` for `compressed` now (dropping stale entries to make room), so a
                /// batch copies only what is kept.
                bool has_room(const key& compressed, const size_t bytes, const size_t batch, const size_t budget)
                {
                    std::lock_guard lock(m_mutex);
                    if (const auto it = m_entries.find(compressed.get());
                        it != m_entries.end() && !it->second.compressed.expired())
                    {
                        return false;
                    }
                    make_room(bytes, batch, budget);
                    return m_bytes + bytes <= budget;
                }

                /// Keep `decoded` (complete: the caller has synchronized) as the chunk with `compressed` bytes, if the
                /// budget allows after dropping stale entries.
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
                        // A freed chunk's bytes, now at the same address as a new chunk's.
                        m_bytes -= it->second.decoded->bytes();
                        m_entries.erase(it);
                    }
                    make_room(decoded->bytes(), batch, budget);
                    if (m_bytes + decoded->bytes() > budget)
                    {
                        return;
                    }
                    m_bytes += decoded->bytes();
                    m_entries[compressed.get()] = entry{compressed, device, std::move(decoded), batch};
                }

            private:
                static constexpr size_t s_keep_batches = 8;

                /// Drop expired entries and those unused for `s_keep_batches` batches if `bytes` do not fit (locked).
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
