#include <cuda_runtime.h>
#include <cstdint>

#include "common/f2h.cuh"
#include "common/segments.cuh"

// ##########################################################################
// f2h Kernels (compressed_f2h_plugin)
//
// Half data held as float32 (an image of mixed half / float channels read as one type) wastes 16 bits per element
// and makes the bit-plane tail see float residuals. f2h (common/f2h.cuh) maps every exact half to a small ordered code
// 0x10000 | order(half) and back: an involution over all 2^32 patterns, lossless on any data, forward == backward.
// ##########################################################################

namespace
{
    __global__ void f2h_kernel(const uint8_t* __restrict__ d_input,
                               uint8_t* __restrict__ d_output,
                               const plugin::segments segs,
                               const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid < segs.bytes(s) / sizeof(uint32_t))
        {
            const auto* input = reinterpret_cast<const uint32_t*>(d_input + segs.offset(s));
            auto* output = reinterpret_cast<uint32_t*>(d_output + segs.offset(s));
            output[tid] = plugin::f2h::apply(input[tid]);
        }
    }

    /// Forward and backward are the same involution.
    cudaError_t run_f2h(const uint8_t* d_input,
                        uint8_t* d_output,
                        const plugin::segments& segs,
                        size_t max_length,
                        size_t type_size,
                        cudaStream_t stream)
    {
        if (type_size != 4)
        {
            return cudaErrorInvalidValue;
        }
        constexpr size_t threads = 256;
        const unsigned int blocks = plugin::blocks_for(max_length / sizeof(uint32_t), threads);
        return plugin::for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
        {
            f2h_kernel<<<dim3(blocks, n), threads, 0, stream>>>(d_input, d_output, segs, first);
        });
    }

    cudaError_t run_f2h_chunk(const uint8_t* d_input,
                              uint8_t* d_output,
                              size_t length_bytes,
                              size_t type_size,
                              cudaStream_t stream)
    {
        if (length_bytes == 0 || type_size == 0 || length_bytes % type_size != 0)
        {
            return cudaErrorInvalidValue;
        }
        return run_f2h(d_input, d_output, plugin::segments{nullptr, nullptr, 1, length_bytes}, length_bytes,
                       type_size, stream);
    }
}

// ##########################################################################
// C-/C++-API exports
// ##########################################################################

extern "C" {

PLUGIN_EXPORT cudaError_t run_f2h_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    (void)row_stride;
    return run_f2h_chunk(d_input, d_output, length_bytes, type_size, stream);
}

PLUGIN_EXPORT cudaError_t run_f2h_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    (void)row_stride;
    return run_f2h_chunk(d_input, d_output, length_bytes, type_size, stream);
}

/// Every segment of a batch buffer in one launch (see plugin::segments).
PLUGIN_EXPORT cudaError_t run_f2h_forward_segments(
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
    return run_f2h(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size, stream);
}

PLUGIN_EXPORT cudaError_t run_f2h_backward_segments(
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
    return run_f2h(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size, stream);
}

} // extern "C"
