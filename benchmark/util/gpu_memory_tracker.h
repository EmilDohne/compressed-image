#pragma once

#include <algorithm>
#include <atomic>
#include <mutex>
#include <unordered_map>

#include "compressed/cuda/hooks/cuda_hook.h"

/// \brief Tracks the device memory allocated by the library.
class cuda_memory_tracker
{
public:
    /// \brief Start tracking, which has to be called once at the start of the program.
    static void initialize()
    {
        auto& api = NAMESPACE_COMPRESSED_IMAGE::cuda::cuda_api::instance();

        api.set_alloc_callback(
            [](void* ptr, size_t size)
            {
                std::lock_guard<std::mutex> lock(get_mutex());
                get_map()[ptr] = size;
                const size_t total = get_total_bytes().fetch_add(size, std::memory_order_relaxed) + size;
                auto& peak = get_peak_bytes_ref();
                peak.store(std::max(peak.load(std::memory_order_relaxed), total), std::memory_order_relaxed);
            });

        api.set_free_callback(
            [](void* ptr)
            {
                std::lock_guard<std::mutex> lock(get_mutex());
                auto& map = get_map();
                auto it = map.find(ptr);
                if (it != map.end())
                {
                    get_total_bytes().fetch_sub(it->second, std::memory_order_relaxed);
                    map.erase(it);
                }
            });
    }

    /// \brief The memory that is currently allocated.
    static size_t get_bytes_used()
    {
        return get_total_bytes().load(std::memory_order_relaxed);
    }

    /// \brief The most memory that was allocated since the last call to reset_peak().
    static size_t get_peak_bytes()
    {
        return get_peak_bytes_ref().load(std::memory_order_relaxed);
    }

    /// \brief Set the peak to the memory that is currently allocated.
    static void reset_peak()
    {
        std::lock_guard<std::mutex> lock(get_mutex());
        get_peak_bytes_ref().store(get_total_bytes().load(std::memory_order_relaxed), std::memory_order_relaxed);
    }

private:
    static std::mutex& get_mutex()
    {
        static std::mutex mtx;
        return mtx;
    }

    static std::unordered_map<void*, size_t>& get_map()
    {
        static std::unordered_map<void*, size_t> map;
        return map;
    }

    static std::atomic<size_t>& get_total_bytes()
    {
        static std::atomic<size_t> total{0};
        return total;
    }

    static std::atomic<size_t>& get_peak_bytes_ref()
    {
        static std::atomic<size_t> peak{0};
        return peak;
    }
};
