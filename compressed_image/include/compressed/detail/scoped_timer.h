/*
Basic instrumentation profiler by Cherno to be used for chrome://tracing. This does nothing unless _COMPRESSED_PROFILE
is defined.

instrumentor::get().begin_session("Session Name");
{
    // Place this in the scopes you'd like to include in the profile.
    _COMPRESSED_PROFILE_FUNCTION();
}
instrumentor::get().end_session();
*/

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

#include "compressed/macros.h"

#ifdef _COMPRESSED_PROFILE
#define CONCAT_2_IMPL(x, y) x##y
#define CONCAT_2(x, y) CONCAT_2_IMPL(x, y)

#define _COMPRESSED_PROFILE_SCOPE(name)                                                                                \
    NAMESPACE_COMPRESSED_IMAGE::detail::instrumentation_timer CONCAT_2(timer, __LINE__)(name)
#define _COMPRESSED_PROFILE_FUNCTION()                                                                                 \
    NAMESPACE_COMPRESSED_IMAGE::detail::instrumentation_timer CONCAT_2(timer, __LINE__)(__FUNCTION__)
#else
#define _COMPRESSED_PROFILE_SCOPE(name)
#define _COMPRESSED_PROFILE_FUNCTION()
#endif

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace detail
    {
        /// \brief The time a scope took in microseconds.
        struct profile_result
        {
            std::string name;
            long long start = 0;
            long long end = 0;
            uint32_t thread_id = 0;
        };

        /// \brief Writes the results of a session to a file.
        class instrumentor
        {
        public:
            /// Start writing to `filepath`. All results until the end of the session are included.
            void begin_session(const std::string& filepath = "results.json")
            {
                m_output_stream.open(filepath);
                this->write_header();
            }

            void end_session()
            {
                this->write_footer();
                m_output_stream.close();
                m_profile_count = 0;
            }

            void write_profile(const profile_result& result)
            {
                std::lock_guard<std::mutex> lock(m_mutex);

                if (m_profile_count++ > 0)
                {
                    m_output_stream << ",";
                }

                std::string name = result.name;
                std::replace(name.begin(), name.end(), '"', '\'');

                m_output_stream << "{";
                m_output_stream << "\"cat\":\"function\",";
                m_output_stream << "\"dur\":" << (result.end - result.start) << ',';
                m_output_stream << "\"name\":\"" << name << "\",";
                m_output_stream << "\"ph\":\"X\",";
                m_output_stream << "\"pid\":0,";
                m_output_stream << "\"tid\":" << result.thread_id << ",";
                m_output_stream << "\"ts\":" << result.start;
                m_output_stream << "}";

                m_output_stream.flush();
            }

            static instrumentor& get()
            {
                static instrumentor instance;
                return instance;
            }

        private:
            void write_header()
            {
                m_output_stream << "{\"otherData\": {},\"traceEvents\":[";
                m_output_stream.flush();
            }

            void write_footer()
            {
                m_output_stream << "]}";
                m_output_stream.flush();
            }

            std::ofstream m_output_stream;
            int m_profile_count = 0;
            std::mutex m_mutex;
        };

        /// \brief Measures the time until it is destroyed.
        class instrumentation_timer
        {
        public:
            explicit instrumentation_timer(const char* name)
                : m_name(name)
                , m_start(std::chrono::high_resolution_clock::now())
            {
            }

            ~instrumentation_timer()
            {
                if (!m_stopped)
                {
                    this->stop();
                }
            }

            instrumentation_timer(const instrumentation_timer&) = delete;
            instrumentation_timer& operator=(const instrumentation_timer&) = delete;

            /// Write the result before the timer is destroyed.
            void stop()
            {
                const auto end = std::chrono::high_resolution_clock::now();
                const auto microseconds = [](const auto time)
                { return std::chrono::time_point_cast<std::chrono::microseconds>(time).time_since_epoch().count(); };

                instrumentor::get().write_profile(
                    {.name = m_name,
                     .start = microseconds(m_start),
                     .end = microseconds(end),
                     .thread_id = static_cast<uint32_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()))});

                m_stopped = true;
            }

        private:
            std::string m_name;
            std::chrono::time_point<std::chrono::high_resolution_clock> m_start;
            bool m_stopped = false;
        };
    } // namespace detail
} // namespace NAMESPACE_COMPRESSED_IMAGE
