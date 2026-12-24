/*
Batched copies between device buffers in a single launch, which is faster than one cudaMemcpyAsync per buffer as each of
these costs time on the host.
*/

#include <cstddef>
#include <cstdint>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include "common/launch.cuh"
#include "common/temporary_memory.cuh"


namespace gather
{
    /// The most blocks a rectangle is spread over.
    constexpr size_t s_max_blocks = 4096;

    /// \brief Copy the rows of a rectangle in units of `Unit`. A thread copies every `stride`-th unit from `first` on.
    template<typename Unit>
    __device__ void copy_rows(const plugin::abi::copy_rectangle& rectangle, const size_t first, const size_t stride)
    {
        const size_t units = rectangle.row_bytes / sizeof(Unit);
        const size_t total = units * rectangle.rows;
        for (size_t u = first; u < total; u += stride)
        {
            const size_t row = u / units;
            const size_t x = u - row * units;
            const auto* src = reinterpret_cast<const Unit*>(rectangle.src + row * rectangle.src_pitch);
            auto* dst = reinterpret_cast<Unit*>(rectangle.dst + row * rectangle.dst_pitch);
            dst[x] = src[x];
        }
    }

    /// \brief Copy each rectangle in the widest units that all of its addresses, pitches and rows are aligned to.
    __global__ void gather_2d_kernel(const plugin::abi::copy_rectangle* rectangles, const size_t first_rectangle)
    {
        const plugin::abi::copy_rectangle& rectangle = rectangles[first_rectangle + blockIdx.y];
        const size_t first = plugin::thread_index();
        const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
        const size_t alignment = reinterpret_cast<size_t>(rectangle.dst) | reinterpret_cast<size_t>(rectangle.src) |
                                 rectangle.dst_pitch | rectangle.src_pitch | rectangle.row_bytes;
        if (alignment % 16 == 0)
        {
            copy_rows<uint4>(rectangle, first, stride);
        }
        else if (alignment % 8 == 0)
        {
            copy_rows<uint2>(rectangle, first, stride);
        }
        else if (alignment % 4 == 0)
        {
            copy_rows<uint32_t>(rectangle, first, stride);
        }
        else if (alignment % 2 == 0)
        {
            copy_rows<uint16_t>(rectangle, first, stride);
        }
        else
        {
            copy_rows<uint8_t>(rectangle, first, stride);
        }
    }
} // namespace gather


extern "C"
{
    /// Copy `sizes[i]` bytes from `srcs[i]` to `dsts[i]` for each of the `count` entries.
    PLUGIN_EXPORT cudaError_t run_gather(
        const std::byte* const* srcs,
        std::byte* const* dsts,
        const size_t* sizes,
        const size_t count,
        const cudaStream_t stream)
    {
        return plugin::guarded(
            [&]
            {
                if (count == 0)
                {
                    return;
                }

                const auto copy = [&](void* temp, size_t& temp_bytes)
                {
                    plugin::check(
                        cub::DeviceMemcpy::Batched(
                            temp,
                            temp_bytes,
                            srcs,
                            dsts,
                            sizes,
                            static_cast<cuda::std::int64_t>(count),
                            stream));
                };

                // The first call only reports the size of the temporary memory.
                size_t temp_bytes = 0;
                copy(nullptr, temp_bytes);
                const plugin::temporary_memory temp(temp_bytes, stream);
                copy(temp.get(), temp_bytes);
            });
    }

    /// Copy `count` rectangles, the largest of which holds `max_bytes`.
    PLUGIN_EXPORT cudaError_t run_gather_2d(
        const plugin::abi::copy_rectangle* rectangles,
        const size_t count,
        const size_t max_bytes,
        const cudaStream_t stream)
    {
        return plugin::guarded(
            [&]
            {
                // Four units of 16 bytes per thread.
                constexpr size_t bytes_per_block = 4 * sizeof(uint4) * plugin::s_threads;
                const size_t max_blocked = max_bytes < gather::s_max_blocks * bytes_per_block
                                               ? max_bytes
                                               : gather::s_max_blocks * bytes_per_block;
                plugin::for_each_slice(
                    count,
                    plugin::blocks_for(max_blocked, bytes_per_block),
                    [&](const dim3& grid, const size_t first)
                    { gather::gather_2d_kernel<<<grid, plugin::s_threads, 0, stream>>>(rectangles, first); });
            });
    }
}
