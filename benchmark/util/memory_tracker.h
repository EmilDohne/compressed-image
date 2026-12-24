/*
The host memory used by this process on every supported platform.
*/

#pragma once

#include <cstddef>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
// psapi.h needs the types of windows.h.
// clang-format off
#include <windows.h>
#include <psapi.h>
// clang-format on
#elif defined(__unix__) || defined(__unix)
#include <fstream>
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace bench_util
{
    /// \brief The memory held by this process in bytes, 0 if the platform cannot tell.
    inline size_t get_memory_used_by_current_process()
    {
#if defined(_WIN32)
        PROCESS_MEMORY_COUNTERS_EX counters{};
        if (!GetProcessMemoryInfo(
                GetCurrentProcess(),
                reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                sizeof(counters)))
        {
            return 0;
        }
        return counters.PrivateUsage;
#elif defined(__unix__) || defined(__unix)
        // The second value is the resident set size in pages.
        std::ifstream statm("/proc/self/statm");
        size_t total_pages = 0;
        size_t resident_pages = 0;
        if (!(statm >> total_pages >> resident_pages))
        {
            return 0;
        }
        return resident_pages * static_cast<size_t>(sysconf(_SC_PAGESIZE));
#elif defined(__APPLE__)
        task_basic_info info{};
        mach_msg_type_number_t count = TASK_BASIC_INFO_COUNT;
        const kern_return_t status =
            task_info(mach_task_self(), TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count);
        if (status != KERN_SUCCESS)
        {
            return 0;
        }
        return static_cast<size_t>(info.resident_size);
#else
        return 0;
#endif
    }

    struct memory_tracker
    {
        inline static size_t get_bytes_used() noexcept
        {
            return get_memory_used_by_current_process();
        }

        inline static double get_kb_used() noexcept
        {
            return static_cast<double>(get_memory_used_by_current_process()) / 1024;
        }

        inline static double get_mb_used() noexcept
        {
            return static_cast<double>(get_memory_used_by_current_process()) / 1024 / 1024;
        }

        inline static double get_gb_used() noexcept
        {
            return static_cast<double>(get_memory_used_by_current_process()) / 1024 / 1024 / 1024;
        }
    };
} // namespace bench_util
