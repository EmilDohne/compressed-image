#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <ctime>
#endif

#include <benchmark/benchmark.h>

#include "gpu_memory_tracker.h"
#include "memory_tracker.h"

namespace bench_util
{
    namespace detail
    {
        inline constexpr size_t s_mem_sampling_interval_ms = 1;

        /// Whether the thread that samples the memory should continue.
        inline std::atomic<bool> s_sampling{false};
        inline std::mutex s_mem_mutex;

        /// The host memory before the current iteration.
        inline std::atomic<size_t> s_base_memory{0};

        /// The sampled host memory relative to s_base_memory, and the sampled device memory.
        inline std::vector<int64_t> s_memory_diffs;
        inline std::vector<int64_t> s_vram_usage;
    } // namespace detail

    /// \brief The cpu time of all threads of this process in seconds.
    inline double process_cpu_seconds()
    {
#ifdef _WIN32
        FILETIME create, exit, kernel, user;
        GetProcessTimes(GetCurrentProcess(), &create, &exit, &kernel, &user);
        auto seconds = [](FILETIME t)
        { return (static_cast<double>(t.dwHighDateTime) * 4294967296.0 + t.dwLowDateTime) * 1e-7; };
        return seconds(kernel) + seconds(user);
#else
        timespec ts{};
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
        return static_cast<double>(ts.tv_sec) + ts.tv_nsec * 1e-9;
#endif
    }

    /// Whether to print '@@begin' and '@@end' around the timed loop for tools/ab_bench.py.
    inline const bool s_print_markers = std::getenv("COMPRESSED_BENCH_MARKERS") != nullptr;

    /// \brief Sample the memory until s_sampling is false.
    inline void memory_profiler()
    {
        while (detail::s_sampling)
        {
            size_t mem_used = memory_tracker::get_bytes_used();
            size_t vram_used = cuda_memory_tracker::get_bytes_used();

            size_t base_mem = detail::s_base_memory.load(std::memory_order_relaxed);

            int64_t mem_diff = static_cast<int64_t>(mem_used) - static_cast<int64_t>(base_mem);

            {
                std::lock_guard<std::mutex> lock(detail::s_mem_mutex);
                detail::s_memory_diffs.push_back(mem_diff);
                detail::s_vram_usage.push_back(vram_used);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(detail::s_mem_sampling_interval_ms));
        }
    }

    /// \brief Benchmark `func` and add its memory and cpu usage to the counters.
    template<typename Func>
    void run_with_memory_sampling(benchmark::State& state, Func&& func)
    {
        {
            std::lock_guard<std::mutex> lock(detail::s_mem_mutex);
            detail::s_memory_diffs.clear();
            detail::s_vram_usage.clear();
        }

        // The most device memory that an iteration allocated.
        size_t gpu_peak = 0;

        detail::s_base_memory.store(memory_tracker::get_bytes_used(), std::memory_order_relaxed);

        detail::s_sampling = true;
        std::thread mem_thread(memory_profiler);

        if (s_print_markers)
        {
            std::cout << "@@begin" << std::endl;
        }
        const double cpu_start = process_cpu_seconds();
        const auto wall_start = std::chrono::steady_clock::now();
        for (auto _ : state)
        {
            state.PauseTiming();
            detail::s_base_memory.store(memory_tracker::get_bytes_used(), std::memory_order_relaxed);
            const size_t vram_base = cuda_memory_tracker::get_bytes_used();
            cuda_memory_tracker::reset_peak();
            state.ResumeTiming();

            func();

            state.PauseTiming();
            gpu_peak = std::max(gpu_peak, cuda_memory_tracker::get_peak_bytes() - vram_base);
            state.ResumeTiming();
        }
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
        const double cpu = process_cpu_seconds() - cpu_start;
        if (s_print_markers)
        {
            std::cout << "@@end" << std::endl;
        }
        // The average number of cores in use, which includes the thread that samples the memory.
        state.counters["cpu_cores"] = wall > 0 ? cpu / wall : 0.0;

        detail::s_sampling = false;
        if (mem_thread.joinable())
        {
            mem_thread.join();
        }

        int64_t min_mem_diff = std::numeric_limits<int64_t>::max();
        int64_t max_mem_diff = std::numeric_limits<int64_t>::min();
        int64_t total_mem_diff = 0;

        size_t min_vram = std::numeric_limits<size_t>::max();
        size_t max_vram = std::numeric_limits<size_t>::min();
        size_t total_vram = 0;

        size_t mem_samples_count = 0;
        size_t vram_samples_count = 0;

        {
            std::lock_guard<std::mutex> lock(detail::s_mem_mutex);
            mem_samples_count = detail::s_memory_diffs.size();
            vram_samples_count = detail::s_vram_usage.size();

            for (int64_t diff : detail::s_memory_diffs)
            {
                min_mem_diff = std::min(min_mem_diff, diff);
                max_mem_diff = std::max(max_mem_diff, diff);
                total_mem_diff += diff;
            }
            for (size_t usage : detail::s_vram_usage)
            {
                min_vram = std::min(min_vram, usage);
                max_vram = std::max(max_vram, usage);
                total_vram += usage;
            }
        }

        constexpr double mb_divisor = 1024.0 * 1024.0;

        if (mem_samples_count > 0)
        {
            state.counters["mem_min_mb"] = static_cast<double>(min_mem_diff) / mb_divisor;
            state.counters["mem_max_mb"] = static_cast<double>(max_mem_diff) / mb_divisor;
            state.counters["mem_avg_mb"] = static_cast<double>(total_mem_diff) / (mb_divisor * mem_samples_count);
        }

        state.counters["gpu_peak_mb"] = static_cast<double>(gpu_peak) / mb_divisor;

        if (vram_samples_count > 0)
        {
            state.counters["gpu_min_mb"] = static_cast<double>(min_vram) / mb_divisor;
            state.counters["gpu_max_mb"] = static_cast<double>(max_vram) / mb_divisor;
            state.counters["gpu_avg_mb"] = static_cast<double>(total_vram) / (mb_divisor * vram_samples_count);
        }
    }
} // namespace bench_util
