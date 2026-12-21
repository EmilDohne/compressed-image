#pragma once

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <atomic>

#include "compressed/cuda/hooks/cuda_hook.h"

class cuda_memory_tracker
{
public:
    // Call this once at the start of your program (e.g., in main())
    static void initialize()
    {
        auto& api = NAMESPACE_COMPRESSED_IMAGE::cuda::cuda_api::instance();

        api.set_alloc_callback(
            [](void* ptr, size_t size)
            {
                std::lock_guard<std::mutex> lock(get_mutex());
                get_map()[ptr] = size;
                const size_t total = get_total_bytes().fetch_add(size, std::memory_order_relaxed) + size;
                // Exact high-water mark: every device allocation passes through here, so no sample can miss it.
                auto& peak = get_peak_bytes_ref();
                peak.store(std::max(peak.load(std::memory_order_relaxed), total), std::memory_order_relaxed);
            }
        );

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
            }
        );
    }

    static size_t get_bytes_used()
    {
        return get_total_bytes().load(std::memory_order_relaxed);
    }

    /// Highest live device allocation total since the last reset_peak().
    static size_t get_peak_bytes()
    {
        return get_peak_bytes_ref().load(std::memory_order_relaxed);
    }

    /// Restart the high-water mark from the current live total.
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
