/*
The `bitshuffle` filter: groups the bits of a segment by their position within the element.

Plane k holds bit k of every element in element order, packed little-endian, so element e is bit `e % 32` of the uint32
`e / 32` of the plane. The planes are stored from the lowest to the highest bit. The high planes of small integers
therefore are long runs of zeros.

Only full groups of 32 elements are transposed. The elements after the last full group are copied to the end.

One warp transposes one group with a ballot per plane. The blocks collect their planes in shared memory to read and
write them in consecutive runs.
*/

#include <cstddef>
#include <cstdint>
#include <cuda/std/array>
#include <cuda_runtime.h>

#include "common/launch.cuh"
#include "common/segments.cuh"


namespace
{
    /// The elements of a group, which is what one warp transposes.
    constexpr int s_group = 32;
    constexpr int s_warps_per_block = 32;
    constexpr int s_threads_per_block = s_warps_per_block * s_group;

    /// The planes of the groups of one block, indexed by the plane and the group within the block.
    template<typename T>
    using block_planes = cuda::std::array<cuda::std::array<uint32_t, s_warps_per_block>, sizeof(T) * 8>;

    /// \brief Have the first block of a segment copy the bytes after the last full group.
    __device__ __forceinline__ void copy_tail(
        const uint8_t* input,
        uint8_t* output,
        const size_t body_bytes,
        const size_t length)
    {
        if (blockIdx.x == 0)
        {
            for (size_t i = body_bytes + threadIdx.x; i < length; i += blockDim.x)
            {
                output[i] = input[i];
            }
        }
    }

    template<typename T>
    __global__ void bitshuffle_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const size_t first)
    {
        constexpr int bits = sizeof(T) * 8;
        __shared__ block_planes<T> planes;

        const size_t s = first + blockIdx.y;
        const size_t length = segs.lengths[s];
        const size_t groups = length / sizeof(T) / s_group;
        copy_tail(
            segs.data<uint8_t>(d_input, s),
            segs.data<uint8_t>(d_output, s),
            groups * s_group * sizeof(T),
            length);

        const size_t first_group = static_cast<size_t>(blockIdx.x) * s_warps_per_block;
        if (first_group >= groups)
        {
            // All threads of the block return here, so none is missing at the barrier below.
            return;
        }

        const T* input = segs.data<T>(d_input, s);
        uint32_t* output = segs.data<uint32_t>(d_output, s);
        const int warp = static_cast<int>(threadIdx.x) / 32;
        const int lane = static_cast<int>(threadIdx.x) % 32;
        const size_t group = first_group + warp;
        if (group < groups)
        {
            const T value = input[group * s_group + lane];
#pragma unroll
            for (int k = 0; k < bits; ++k)
            {
                const uint32_t plane = __ballot_sync(0xffffffffu, static_cast<int>((value >> k) & 1));
                if (lane == 0)
                {
                    planes[k][warp] = plane;
                }
            }
        }
        __syncthreads();

        for (int i = static_cast<int>(threadIdx.x); i < bits * s_warps_per_block; i += s_threads_per_block)
        {
            const int k = i / s_warps_per_block;
            const int w = i % s_warps_per_block;
            if (first_group + w < groups)
            {
                output[k * groups + first_group + w] = planes[k][w];
            }
        }
    }

    template<typename T>
    __global__ void unbitshuffle_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const size_t first)
    {
        constexpr int bits = sizeof(T) * 8;
        __shared__ block_planes<T> planes;

        const size_t s = first + blockIdx.y;
        const size_t length = segs.lengths[s];
        const size_t groups = length / sizeof(T) / s_group;
        copy_tail(
            segs.data<uint8_t>(d_input, s),
            segs.data<uint8_t>(d_output, s),
            groups * s_group * sizeof(T),
            length);

        const size_t first_group = static_cast<size_t>(blockIdx.x) * s_warps_per_block;
        if (first_group >= groups)
        {
            // All threads of the block return here, so none is missing at the barrier below.
            return;
        }

        const uint32_t* input = segs.data<uint32_t>(d_input, s);
        T* output = segs.data<T>(d_output, s);
        for (int i = static_cast<int>(threadIdx.x); i < bits * s_warps_per_block; i += s_threads_per_block)
        {
            const int k = i / s_warps_per_block;
            const int w = i % s_warps_per_block;
            if (first_group + w < groups)
            {
                planes[k][w] = input[k * groups + first_group + w];
            }
        }
        __syncthreads();

        const int warp = static_cast<int>(threadIdx.x) / 32;
        const int lane = static_cast<int>(threadIdx.x) % 32;
        const size_t group = first_group + warp;
        if (group < groups)
        {
            T value = 0;
#pragma unroll
            for (int k = 0; k < bits; ++k)
            {
                value |= static_cast<T>(static_cast<T>((planes[k][warp] >> lane) & 1u) << k);
            }
            output[group * s_group + lane] = value;
        }
    }

    template<typename T>
    [[nodiscard]] unsigned int blocks_per_segment(const plugin::abi::filter_batch& batch)
    {
        return plugin::blocks_for(batch.segments.max_length / sizeof(T) / s_group, s_warps_per_block);
    }

    template<typename T>
    void launch_forward(const plugin::abi::filter_batch& batch)
    {
        plugin::for_each_slice(
            batch.segments.count,
            blocks_per_segment<T>(batch),
            [&](const dim3& grid, const size_t first)
            {
                bitshuffle_kernel<T><<<grid, s_threads_per_block, 0, batch.stream>>>(
                    batch.input,
                    batch.output,
                    plugin::segments(batch.segments),
                    first);
            });
    }

    template<typename T>
    void launch_backward(const plugin::abi::filter_batch& batch)
    {
        plugin::for_each_slice(
            batch.segments.count,
            blocks_per_segment<T>(batch),
            [&](const dim3& grid, const size_t first)
            {
                unbitshuffle_kernel<T><<<grid, s_threads_per_block, 0, batch.stream>>>(
                    batch.input,
                    batch.output,
                    plugin::segments(batch.segments),
                    first);
            });
    }
} // namespace


extern "C"
{
    PLUGIN_EXPORT cudaError_t run_bitshuffle_forward(const plugin::abi::filter_batch& batch)
    {
        return plugin::guarded(
            [&]
            {
                plugin::dispatch<uint8_t, uint16_t, uint32_t, uint64_t>(
                    batch.typesize,
                    [&]<typename T>() { launch_forward<T>(batch); });
            });
    }

    PLUGIN_EXPORT cudaError_t run_bitshuffle_backward(const plugin::abi::filter_batch& batch)
    {
        return plugin::guarded(
            [&]
            {
                plugin::dispatch<uint8_t, uint16_t, uint32_t, uint64_t>(
                    batch.typesize,
                    [&]<typename T>() { launch_backward<T>(batch); });
            });
    }
}
