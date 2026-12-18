#include <cuda_runtime.h>
#include <cstdint>

#include "common/segments.cuh"

// ##########################################################################
// shuffle Kernels (compressed_shuffle_plugin)
//
// Byte shuffle of each segment (chunk): byte i of element j moves to i * stream_len + j, stream_len = length /
// typesize, so all i-th bytes of the segment sit together. A pure transpose; it has no notion of rows.
// ##########################################################################

// A named namespace: nvcc warns (C4211) for non-template kernels in an anonymous one.
namespace shuffle_detail
{
    __global__ void shuffle_forward_kernel(const uint8_t* __restrict__ d_input,
                                           uint8_t* __restrict__ d_output,
                                           const plugin::segments segs,
                                           const size_t typesize,
                                           const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t length = segs.bytes(s);
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid < length)
        {
            // j is the element index, i the byte offset within the element.
            const size_t stream_len = length / typesize;
            const size_t j = tid / typesize;
            const size_t i = tid % typesize;
            d_output[segs.offset(s) + i * stream_len + j] = d_input[segs.offset(s) + tid];
        }
    }

    __global__ void shuffle_backward_kernel(const uint8_t* __restrict__ d_input,
                                            uint8_t* __restrict__ d_output,
                                            const plugin::segments segs,
                                            const size_t typesize,
                                            const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t length = segs.bytes(s);
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid < length)
        {
            // The input is grouped by byte index: i is the byte offset within the element, j the element index.
            const size_t stream_len = length / typesize;
            const size_t i = tid / stream_len;
            const size_t j = tid % stream_len;
            d_output[segs.offset(s) + j * typesize + i] = d_input[segs.offset(s) + tid];
        }
    }

    cudaError_t run_shuffle(const uint8_t* d_input,
                            uint8_t* d_output,
                            const plugin::segments& segs,
                            size_t max_length,
                            size_t typesize,
                            bool forward,
                            cudaStream_t stream)
    {
        if (typesize == 0)
        {
            return cudaErrorInvalidValue;
        }
        constexpr size_t threads = 256;
        const unsigned int blocks = plugin::blocks_for(max_length, threads);
        return plugin::for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
        {
            if (forward)
            {
                shuffle_forward_kernel<<<dim3(blocks, n), threads, 0, stream>>>(d_input, d_output, segs, typesize, first);
            }
            else
            {
                shuffle_backward_kernel<<<dim3(blocks, n), threads, 0, stream>>>(d_input, d_output, segs, typesize, first);
            }
        });
    }

    cudaError_t run_shuffle_chunk(const uint8_t* d_input,
                                  uint8_t* d_output,
                                  size_t length,
                                  size_t typesize,
                                  bool forward,
                                  cudaStream_t stream)
    {
        if (length == 0)
        {
            return cudaErrorInvalidValue;
        }
        return run_shuffle(d_input, d_output, plugin::segments{nullptr, nullptr, 1, length}, length, typesize, forward,
                           stream);
    }
}

// ##########################################################################
// C-/C++-API exports
// ##########################################################################

using namespace shuffle_detail;

extern "C" {

PLUGIN_EXPORT cudaError_t run_shuffle_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length,
    size_t typesize,
    size_t row_stride,
    cudaStream_t stream)
{
    // shuffle is a pure transpose; it has no notion of rows, so row_stride is ignored.
    (void)row_stride;
    return run_shuffle_chunk(d_input, d_output, length, typesize, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_shuffle_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length,
    size_t typesize,
    size_t row_stride,
    cudaStream_t stream)
{
    // shuffle is a pure transpose; it has no notion of rows, so row_stride is ignored.
    (void)row_stride;
    return run_shuffle_chunk(d_input, d_output, length, typesize, /*forward=*/false, stream);
}

/// Every segment of a batch buffer in one launch (see plugin::segments).
PLUGIN_EXPORT cudaError_t run_shuffle_forward_segments(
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
    return run_shuffle(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                       /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_shuffle_backward_segments(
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
    return run_shuffle(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                       /*forward=*/false, stream);
}

} // extern "C"
