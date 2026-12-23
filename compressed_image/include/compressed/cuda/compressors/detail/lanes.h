/*
Batch lanes: a compress / decompress call spreads its batches over a few lanes per device, each serialized by a
process-wide mutex (shared by every element type, like the pinned staging slots it guards).
*/

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

#include "compressed/cuda/gpu.h"
#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/cuda/memory.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace detail
        {
            /// \brief Serializes the use of one lane (its staging slots and its share of device memory).
            inline std::mutex& lane_mutex(const int device, const size_t lane)
            {
                static std::array<std::array<std::mutex, 4>, 16> mutexes;
                return mutexes[static_cast<size_t>(device) % 16][lane % 4];
            }

            /// \brief Split `pending` into batches of at most `max_batch_bytes` (by `bytes_of`), never between
            /// pending[k] and pending[k + 1] where `glue[k]` is set (members of one colour group).
            template<typename BytesOf>
            std::vector<std::span<const size_t>> split_batches(
                const std::vector<size_t>& pending,
                const size_t max_batch_bytes,
                BytesOf&& bytes_of,
                std::span<const char> glue = {})
            {
                std::vector<std::span<const size_t>> batches;
                size_t begin = 0;
                while (begin < pending.size())
                {
                    size_t end = begin;
                    size_t batch_bytes = 0;
                    while (end < pending.size() &&
                           (end == begin || batch_bytes + bytes_of(pending[end]) <= max_batch_bytes ||
                            (!glue.empty() && glue[end - 1])))
                    {
                        batch_bytes += bytes_of(pending[end]);
                        ++end;
                    }
                    batches.emplace_back(pending.data() + begin, end - begin);
                    begin = end;
                }
                return batches;
            }

            /// \brief Run `fn(batch, lane)` for every batch, spreading them over the device's lanes.
            ///
            /// Lane 0 runs on the calling thread, the others on short-lived threads (each with its own per-thread
            /// stream, which is what lets their copies and kernels overlap). Worker streams first wait for all
            /// work already enqueued on the caller's stream (e.g. kernels producing device inputs), and every batch
            /// synchronizes its own stream before returning, so callers see finished results.
            template<typename Fn>
            void run_lanes(const int device, const size_t count, const bool allow_workers, Fn&& fn)
            {
                const size_t lanes = allow_workers ? std::min(get_gpu_settings().lanes, count) : size_t{1};
                std::atomic<size_t> next{0};
                std::exception_ptr error;
                std::mutex error_mutex;
                auto fail = [&]
                {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!error)
                    {
                        error = std::current_exception();
                    }
                    next = count;
                };
                auto work = [&](const size_t lane)
                {
                    try
                    {
                        for (size_t i = next++; i < count; i = next++)
                        {
                            std::lock_guard<std::mutex> lock(lane_mutex(device, lane));
                            fn(i, lane);
                        }
                    }
                    catch (...)
                    {
                        fail();
                    }
                };
                if (lanes <= 1)
                {
                    work(0);
                }
                else
                {
                    auto& api = cuda_api::instance();
                    cudaEvent_t ready = api.event_create();
                    api.event_record(ready, cudaStreamPerThread);
                    std::vector<std::thread> workers;
                    for (size_t lane = 1; lane < lanes; ++lane)
                    {
                        workers.emplace_back(
                            [&, lane]
                            {
                                try
                                {
                                    device_guard guard(device);
                                    cuda_api::instance().stream_wait_event(cudaStreamPerThread, ready);
                                    work(lane);
                                }
                                catch (...)
                                {
                                    fail();
                                }
                            });
                    }
                    work(0);
                    for (auto& worker : workers)
                    {
                        worker.join();
                    }
                    api.event_destroy(ready);
                }
                if (error)
                {
                    std::rethrow_exception(error);
                }
            }
        } // namespace detail
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
