#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cuda/std/functional>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cstdint>

#include "common/segments.cuh"

// ##########################################################################
// bytedelta kernels
// ##########################################################################
//
// Runs on already-shuffled data: each segment (chunk) is `typesize` independent byte lanes, each
// `stream_len = length / typesize` bytes long. Flat 1D horizontal byte delta within each lane.
// `row_stride` is accepted only for ABI parity and is ignored.

// A named namespace: nvcc warns (C4211) for non-template kernels in an anonymous one.
namespace bytedelta_detail
{
    __global__ void bytedelta_forward_kernel(const uint8_t* __restrict__ d_input,
                                             uint8_t* __restrict__ d_output,
                                             const plugin::segments segs,
                                             const size_t type_size,
                                             const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t length = segs.bytes(s);
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid < length)
        {
            const uint8_t* input = d_input + segs.offset(s);
            uint8_t* output = d_output + segs.offset(s);
            const size_t stream_len = length / type_size;
            if (tid % stream_len == 0)
            {
                output[tid] = input[tid];
            }
            else
            {
                output[tid] = static_cast<uint8_t>(input[tid] - input[tid - 1]);
            }
        }
    }

    // The backward pass is a prefix sum (mod 256) that restarts at every lane of every segment: a scan keyed by
    // (segment, lane), done by cub's single-pass decoupled-lookback scan over the whole buffer (one block per lane
    // was ~100x slower). Bytes past a segment's lanes (padding) get a key of their own.
    struct lane_key
    {
        plugin::segments segs;
        size_t type_size;

        __host__ __device__ size_t operator()(const size_t position) const
        {
            const size_t s = segs.segment_of(position);
            const size_t local = position - segs.offset(s);
            const size_t stream_len = segs.bytes(s) / type_size;
            size_t lane = type_size;
            if (local < stream_len * type_size)
            {
                lane = local / stream_len;
            }
            return s * (type_size + 1) + lane;
        }
    };

    struct add_mod_256
    {
        __host__ __device__ uint8_t operator()(uint8_t a, uint8_t b) const
        {
            return static_cast<uint8_t>(a + b);
        }
    };

    cudaError_t run_bytedelta_forward_impl(const uint8_t* d_input,
                                           uint8_t* d_output,
                                           const plugin::segments& segs,
                                           size_t max_length,
                                           size_t type_size,
                                           cudaStream_t stream)
    {
        constexpr size_t threads = 256;
        const unsigned int blocks = plugin::blocks_for(max_length, threads);
        return plugin::for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
        {
            bytedelta_forward_kernel<<<dim3(blocks, n), threads, 0, stream>>>(d_input, d_output, segs, type_size, first);
        });
    }

    cudaError_t run_bytedelta_backward_impl(const uint8_t* d_input,
                                            uint8_t* d_output,
                                            const plugin::segments& segs,
                                            size_t span,
                                            size_t type_size,
                                            cudaStream_t stream)
    {
        // One segment: only its full lanes (stream_len * type_size bytes), as the per-chunk filter always did.
        size_t count = span;
        if (segs.offsets == nullptr)
        {
            count = span / type_size * type_size;
        }
        if (count == 0)
        {
            return cudaSuccess;
        }
        const auto keys = thrust::make_transform_iterator(thrust::counting_iterator<size_t>(0), lane_key{segs, type_size});

        size_t temp_bytes = 0;
        cudaError_t err = cub::DeviceScan::InclusiveScanByKey(
            nullptr, temp_bytes, keys, d_input, d_output, add_mod_256{}, count, cuda::std::equal_to<>{}, stream);
        if (err != cudaSuccess)
        {
            return err;
        }
        void* temp = nullptr;
        err = cudaMallocAsync(&temp, temp_bytes, stream);
        if (err != cudaSuccess)
        {
            return err;
        }
        err = cub::DeviceScan::InclusiveScanByKey(
            temp, temp_bytes, keys, d_input, d_output, add_mod_256{}, count, cuda::std::equal_to<>{}, stream);
        const cudaError_t free_err = cudaFreeAsync(temp, stream);
        if (err != cudaSuccess)
        {
            return err;
        }
        return free_err;
    }
}

// ##########################################################################
// C-/C++-API exports
// ##########################################################################

using namespace bytedelta_detail;

extern "C" {

PLUGIN_EXPORT cudaError_t run_bytedelta_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length,
    size_t typesize,
    size_t row_stride,
    cudaStream_t stream)
{
    (void)row_stride; // accepted for ABI parity; this 1D filter does not use it.
    // A partial element would leave the backward unable to invert the tail (it inverts whole lanes only).
    if (length == 0 || typesize == 0 || length % typesize != 0)
    {
        return cudaErrorInvalidValue;
    }
    return run_bytedelta_forward_impl(d_input, d_output, plugin::segments{nullptr, nullptr, 1, length}, length,
                                      typesize, stream);
}

PLUGIN_EXPORT cudaError_t run_bytedelta_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    const size_t length,
    const size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    (void)row_stride;
    if (length == 0 || type_size == 0 || length % type_size != 0)
    {
        return cudaErrorInvalidValue;
    }
    return run_bytedelta_backward_impl(d_input, d_output, plugin::segments{nullptr, nullptr, 1, length}, length,
                                       type_size, stream);
}

/// Every segment of a batch buffer in one launch (see plugin::segments); `span` = end of the last segment.
PLUGIN_EXPORT cudaError_t run_bytedelta_forward_segments(
    const uint8_t* d_input,
    uint8_t* d_output,
    const size_t* d_offsets,
    const size_t* d_lengths,
    size_t count,
    size_t max_length,
    size_t span,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    (void)span;
    (void)row_stride;
    return run_bytedelta_forward_impl(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length,
                                      type_size, stream);
}

PLUGIN_EXPORT cudaError_t run_bytedelta_backward_segments(
    const uint8_t* d_input,
    uint8_t* d_output,
    const size_t* d_offsets,
    const size_t* d_lengths,
    size_t count,
    size_t max_length,
    size_t span,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    (void)max_length;
    (void)row_stride;
    return run_bytedelta_backward_impl(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, span,
                                       type_size, stream);
}

} // extern "C"
