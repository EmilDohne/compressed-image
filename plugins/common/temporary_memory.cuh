/*
Device memory for the duration of a call.
*/

#pragma once

#include <cstddef>
#include <cuda_runtime.h>

#include "common/launch.cuh"


namespace plugin
{
    /// \brief Owns memory that is allocated and freed in the order of a stream.
    class temporary_memory
    {
    public:
        /// \throws error if the allocation fails.
        temporary_memory(const size_t bytes, const cudaStream_t stream)
            : m_stream(stream)
        {
            check(cudaMallocAsync(&m_data, bytes, stream));
        }

        ~temporary_memory()
        {
            // There is nothing left to do about a failure here.
            (void)cudaFreeAsync(m_data, m_stream);
        }

        temporary_memory(const temporary_memory&) = delete;
        temporary_memory& operator=(const temporary_memory&) = delete;
        temporary_memory(temporary_memory&&) = delete;
        temporary_memory& operator=(temporary_memory&&) = delete;

        [[nodiscard]] void* get() const noexcept
        {
            return m_data;
        }

    private:
        void* m_data = nullptr;
        cudaStream_t m_stream = nullptr;
    };
} // namespace plugin
