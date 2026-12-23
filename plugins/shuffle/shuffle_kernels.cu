/*
The `shuffle` filter: groups the bytes of a segment by their position within the element, so byte i of element j moves
to `i * elements + j`.
*/

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "common/launch.cuh"
#include "common/segments.cuh"


namespace shuffle
{
    __global__ void shuffle_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const size_t typesize,
        const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t length = segs.lengths[s];
        const size_t position = plugin::thread_index();
        if (position < length)
        {
            const size_t elements = length / typesize;
            const size_t element = position / typesize;
            const size_t byte = position % typesize;
            d_output[segs.offsets[s] + byte * elements + element] = d_input[segs.offsets[s] + position];
        }
    }

    __global__ void unshuffle_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const size_t typesize,
        const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t length = segs.lengths[s];
        const size_t position = plugin::thread_index();
        if (position < length)
        {
            const size_t elements = length / typesize;
            const size_t byte = position / elements;
            const size_t element = position % elements;
            d_output[segs.offsets[s] + element * typesize + byte] = d_input[segs.offsets[s] + position];
        }
    }
} // namespace shuffle


extern "C"
{
    PLUGIN_EXPORT cudaError_t run_shuffle_forward(const plugin::abi::filter_batch& batch)
    {
        return plugin::guarded(
            [&]
            {
                plugin::for_each_slice(
                    batch.segments.count,
                    plugin::blocks_for(batch.segments.max_length),
                    [&](const dim3& grid, const size_t first)
                    {
                        shuffle::shuffle_kernel<<<grid, plugin::s_threads, 0, batch.stream>>>(
                            batch.input,
                            batch.output,
                            plugin::segments(batch.segments),
                            batch.typesize,
                            first);
                    });
            });
    }

    PLUGIN_EXPORT cudaError_t run_shuffle_backward(const plugin::abi::filter_batch& batch)
    {
        return plugin::guarded(
            [&]
            {
                plugin::for_each_slice(
                    batch.segments.count,
                    plugin::blocks_for(batch.segments.max_length),
                    [&](const dim3& grid, const size_t first)
                    {
                        shuffle::unshuffle_kernel<<<grid, plugin::s_threads, 0, batch.stream>>>(
                            batch.input,
                            batch.output,
                            plugin::segments(batch.segments),
                            batch.typesize,
                            first);
                    });
            });
    }
}
