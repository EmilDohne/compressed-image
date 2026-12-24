/*
The `bytedelta` filter: the difference of each byte to the one before it within the byte lanes of shuffled data.

The input has to be shuffled, so a segment consists of `typesize` lanes of `length / typesize` bytes each. The first
byte of a lane is stored as it is. The backward pass is a prefix scan over the whole batch, keyed by the segment and
lane.
*/

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "common/launch.cuh"
#include "common/neighbour_delta.cuh"
#include "common/segments.cuh"


namespace bytedelta
{
    __global__ void bytedelta_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const size_t typesize,
        const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t length = segs.lengths[s];
        const size_t i = plugin::thread_index();
        if (i < length)
        {
            const uint8_t* input = segs.data<uint8_t>(d_input, s);
            uint8_t* output = segs.data<uint8_t>(d_output, s);
            const size_t lane_length = length / typesize;
            if (i % lane_length == 0)
            {
                output[i] = input[i];
            }
            else
            {
                output[i] = static_cast<uint8_t>(input[i] - input[i - 1]);
            }
        }
    }

    /// \brief Maps the position of a byte in the batch to its segment and lane. The padding after a segment is a lane
    /// of its own.
    struct lane_key
    {
        plugin::segments segs;
        size_t typesize;

        __host__ __device__ size_t operator()(const size_t position) const
        {
            const size_t s = segs.segment_of(position);
            const size_t local = position - segs.offsets[s];
            const size_t lane_length = segs.lengths[s] / typesize;
            size_t lane = typesize;
            if (local < lane_length * typesize)
            {
                lane = local / lane_length;
            }
            return s * (typesize + 1) + lane;
        }
    };

    struct add_bytes
    {
        __host__ __device__ uint8_t operator()(const uint8_t a, const uint8_t b) const
        {
            return static_cast<uint8_t>(a + b);
        }
    };
} // namespace bytedelta


extern "C"
{
    PLUGIN_EXPORT cudaError_t run_bytedelta_forward(const plugin::abi::filter_batch& batch)
    {
        return plugin::guarded(
            [&]
            {
                plugin::for_each_slice(
                    batch.segments.count,
                    plugin::blocks_for(batch.segments.max_length),
                    [&](const dim3& grid, const size_t first)
                    {
                        bytedelta::bytedelta_kernel<<<grid, plugin::s_threads, 0, batch.stream>>>(
                            batch.input,
                            batch.output,
                            plugin::segments(batch.segments),
                            batch.typesize,
                            first);
                    });
            });
    }

    PLUGIN_EXPORT cudaError_t run_bytedelta_backward(const plugin::abi::filter_batch& batch)
    {
        return plugin::guarded(
            [&]
            {
                plugin::inclusive_scan_by_key(
                    reinterpret_cast<const uint8_t*>(batch.input),
                    reinterpret_cast<uint8_t*>(batch.output),
                    batch.segments.span,
                    bytedelta::lane_key{plugin::segments(batch.segments), batch.typesize},
                    bytedelta::add_bytes{},
                    batch.stream);
            });
    }
}
