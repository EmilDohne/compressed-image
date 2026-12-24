/*
The temporary device memory nvcomp needs for a call, reused by the batches of a compression or decompression.
*/

#pragma once

#include <concepts>
#include <cstddef>
#include <functional>
#include <mutex>
#include <optional>
#include <utility>

#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/cuda/memory.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace detail
        {
            /// \brief A device buffer that several streams use one after the other.
            ///
            /// Lanes sharing one take turns on the device, so their nvcomp kernels do not overlap. All other work of
            /// the lanes still does.
            class shared_scratch
            {
            public:
                /// \brief Enqueue work that uses the buffer on the stream of the calling thread.
                ///
                /// The work is executed after that of all previous calls. This does not block the host.
                ///
                /// \param bytes   The size the buffer needs to have at least.
                /// \param enqueue Called with the buffer to enqueue the work.
                template<typename Fn>
                    requires std::invocable<Fn, cuda_device_buffer_async<std::byte>&>
                void use(const size_t bytes, Fn&& enqueue)
                {
                    std::scoped_lock lock(m_mutex);
                    if (m_last_use)
                    {
                        m_last_use->wait_on();
                    }
                    else
                    {
                        m_last_use.emplace();
                    }

                    if (m_buffer.size < bytes)
                    {
                        // Free the old buffer before allocating the new one so that both never exist together.
                        m_buffer = {};
                        m_buffer = make_device_buffer_async<std::byte>(bytes);
                    }
                    std::invoke(std::forward<Fn>(enqueue), m_buffer);
                    m_last_use->record();
                }

            private:
                std::mutex m_mutex;
                cuda_device_buffer_async<std::byte> m_buffer;
                /// The end of the work of the last call.
                std::optional<event> m_last_use;
            };
        } // namespace detail
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
