/*
What every plugin needs to implement its entry points.

This header file includes the following:

PLUGIN_EXPORT
    Exports an entry point from the shared library.

abi
    The types of the entry points, shared with the library.

error, check, guarded
    Errors of the CUDA runtime are exceptions inside of a plugin and a cudaError_t outside of it.

dispatch
    Calls a function with the unsigned integer type of a given size.

blocks_for, for_each_slice, thread_index
    The grid of a kernel that processes many segments in one launch.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <exception>

#include "compressed/cuda/plugins/abi.h"

#if defined(_WIN32)
#define PLUGIN_EXPORT __declspec(dllexport)
#else
#define PLUGIN_EXPORT __attribute__((visibility("default")))
#endif


namespace plugin
{
    namespace abi = NAMESPACE_COMPRESSED_IMAGE::cuda::abi;

    // ##########################################################################
    // Errors
    // ##########################################################################

    /// \brief A failed call to the CUDA runtime or invalid arguments.
    class error : public std::exception
    {
    public:
        explicit error(const cudaError_t code) noexcept
            : m_code(code)
        {
        }

        [[nodiscard]] cudaError_t code() const noexcept
        {
            return m_code;
        }

        [[nodiscard]] const char* what() const noexcept override
        {
            return cudaGetErrorString(m_code);
        }

    private:
        cudaError_t m_code;
    };

    /// \brief Throw an `error` unless `code` is cudaSuccess.
    inline void check(const cudaError_t code)
    {
        if (code != cudaSuccess)
        {
            throw error(code);
        }
    }

    /// \brief The body of an entry point, which no exception may leave.
    ///
    /// \return The code of the error thrown by `fn`, cudaErrorUnknown for any other exception.
    template<typename Fn>
    [[nodiscard]] cudaError_t guarded(Fn&& fn) noexcept
    {
        try
        {
            fn();
            return cudaSuccess;
        }
        catch (const error& e)
        {
            return e.code();
        }
        catch (...)
        {
            return cudaErrorUnknown;
        }
    }

    // ##########################################################################
    // Dispatch and launch
    // ##########################################################################

    /// \brief Call `fn.operator()<T>()` for the type out of `Types` that has a size of `typesize` bytes.
    ///
    /// \throws error if there is none.
    template<typename... Types, typename Fn>
    void dispatch(const size_t typesize, Fn&& fn)
    {
        const auto call = [&]<typename T>()
        {
            if (sizeof(T) != typesize)
            {
                return false;
            }
            fn.template operator()<T>();
            return true;
        };
        if (!(call.template operator()<Types>() || ...))
        {
            throw error(cudaErrorInvalidValue);
        }
    }

    /// The threads per block of the kernels that process one element per thread.
    inline constexpr unsigned int s_threads = 256;

    /// The most segments a single launch covers, which is the limit of grid.y.
    inline constexpr size_t s_max_slice = 65535;

    /// \brief The blocks of `threads` threads needed to cover `items`, at least one.
    [[nodiscard]] inline unsigned int blocks_for(const size_t items, const size_t threads = s_threads)
    {
        const size_t blocks = (items + threads - 1) / threads;
        return static_cast<unsigned int>(blocks > 0 ? blocks : 1);
    }

    /// \brief Call `launch(grid, first)` for consecutive slices of the segments.
    ///
    /// `launch` starts one kernel over `grid`, in which the blocks (x, y) process the segment `first + y`.
    ///
    /// \param count  The number of segments.
    /// \param blocks The number of blocks per segment.
    /// \param launch Called once per slice.
    template<typename Launch>
    void for_each_slice(const size_t count, const unsigned int blocks, Launch&& launch)
    {
        for (size_t first = 0; first < count; first += s_max_slice)
        {
            const size_t rows = count - first < s_max_slice ? count - first : s_max_slice;
            launch(dim3(blocks, static_cast<unsigned int>(rows)), first);
            check(cudaGetLastError());
        }
    }

    /// \brief The index of the calling thread among all threads of its row of the grid.
    __device__ __forceinline__ size_t thread_index()
    {
        return static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    }
} // namespace plugin
