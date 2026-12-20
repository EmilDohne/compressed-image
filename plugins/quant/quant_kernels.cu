#include <cuda_runtime.h>
#include <cstdint>

#include "common/quant.cuh"
#include "common/segments.cuh"

// ##########################################################################
// quant Kernels (compressed_quant_plugin: the q255 and q65535 filters)
//
// Integer images read as float32 / half hold levels k * float(1 / N); q<N> (common/quant.cuh) maps each to its small
// integer k and back: an involution over all bit patterns, lossless on any data, forward == backward. Replaces `fmap`
// at the head of the float pipeline for such chunks. typesize 2 (half, levels k <= 255 for q65535) or 4.
// ##########################################################################

namespace
{
    template <uint32_t N, typename U>
    __global__ void quant_kernel(const uint8_t* __restrict__ d_input,
                                 uint8_t* __restrict__ d_output,
                                 const plugin::segments segs,
                                 const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid < segs.bytes(s) / sizeof(U))
        {
            const auto* input = reinterpret_cast<const U*>(d_input + segs.offset(s));
            auto* output = reinterpret_cast<U*>(d_output + segs.offset(s));
            output[tid] = plugin::quant::apply<N, U>(input[tid]);
        }
    }

    template <uint32_t N, typename U>
    void launch(const uint8_t* d_input,
                uint8_t* d_output,
                const plugin::segments& segs,
                const size_t first,
                const unsigned int blocks,
                const unsigned int count,
                cudaStream_t stream)
    {
        constexpr unsigned int threads = 256;
        quant_kernel<N, U><<<dim3(blocks, count), threads, 0, stream>>>(d_input, d_output, segs, first);
    }

    /// Forward and backward are the same involution.
    template <uint32_t N>
    cudaError_t run_quant(const uint8_t* d_input,
                          uint8_t* d_output,
                          const plugin::segments& segs,
                          size_t max_length,
                          size_t type_size,
                          cudaStream_t stream)
    {
        if (type_size != 2 && type_size != 4)
        {
            return cudaErrorInvalidValue;
        }
        constexpr size_t threads = 256;
        const unsigned int blocks = plugin::blocks_for(max_length / type_size, threads);
        return plugin::for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
        {
            if (type_size == 2)
            {
                launch<N, uint16_t>(d_input, d_output, segs, first, blocks, n, stream);
            }
            else
            {
                launch<N, uint32_t>(d_input, d_output, segs, first, blocks, n, stream);
            }
        });
    }

    template <uint32_t N>
    cudaError_t run_quant_chunk(const uint8_t* d_input,
                                uint8_t* d_output,
                                size_t length_bytes,
                                size_t type_size,
                                cudaStream_t stream)
    {
        if (length_bytes == 0 || type_size == 0)
        {
            return cudaErrorInvalidValue;
        }
        return run_quant<N>(d_input, d_output, plugin::segments{nullptr, nullptr, 1, length_bytes}, length_bytes,
                            type_size, stream);
    }

    template <uint32_t N>
    cudaError_t run_quant_segments(const uint8_t* d_input,
                                   uint8_t* d_output,
                                   const size_t* d_offsets,
                                   const size_t* d_lengths,
                                   size_t count,
                                   size_t max_length,
                                   size_t type_size,
                                   cudaStream_t stream)
    {
        return run_quant<N>(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length,
                            type_size, stream);
    }
}

// ##########################################################################
// C-/C++-API exports
// ##########################################################################

extern "C" {

PLUGIN_EXPORT cudaError_t run_q255_forward(const uint8_t* d_input, uint8_t* d_output, size_t length_bytes,
                                           size_t type_size, size_t row_stride, cudaStream_t stream)
{
    (void)row_stride;
    return run_quant_chunk<255>(d_input, d_output, length_bytes, type_size, stream);
}

PLUGIN_EXPORT cudaError_t run_q255_backward(const uint8_t* d_input, uint8_t* d_output, size_t length_bytes,
                                            size_t type_size, size_t row_stride, cudaStream_t stream)
{
    (void)row_stride;
    return run_quant_chunk<255>(d_input, d_output, length_bytes, type_size, stream);
}

PLUGIN_EXPORT cudaError_t run_q65535_forward(const uint8_t* d_input, uint8_t* d_output, size_t length_bytes,
                                             size_t type_size, size_t row_stride, cudaStream_t stream)
{
    (void)row_stride;
    return run_quant_chunk<65535>(d_input, d_output, length_bytes, type_size, stream);
}

PLUGIN_EXPORT cudaError_t run_q65535_backward(const uint8_t* d_input, uint8_t* d_output, size_t length_bytes,
                                              size_t type_size, size_t row_stride, cudaStream_t stream)
{
    (void)row_stride;
    return run_quant_chunk<65535>(d_input, d_output, length_bytes, type_size, stream);
}

/// Every segment of a batch buffer in one launch (see plugin::segments).
PLUGIN_EXPORT cudaError_t run_q255_forward_segments(const uint8_t* d_input, uint8_t* d_output, const size_t* d_offsets,
                                                    const size_t* d_lengths, size_t count, size_t max_length,
                                                    size_t span, size_t type_size, size_t row_stride,
                                                    cudaStream_t stream)
{
    (void)span;
    (void)row_stride;
    return run_quant_segments<255>(d_input, d_output, d_offsets, d_lengths, count, max_length, type_size, stream);
}

PLUGIN_EXPORT cudaError_t run_q255_backward_segments(const uint8_t* d_input, uint8_t* d_output, const size_t* d_offsets,
                                                     const size_t* d_lengths, size_t count, size_t max_length,
                                                     size_t span, size_t type_size, size_t row_stride,
                                                     cudaStream_t stream)
{
    (void)span;
    (void)row_stride;
    return run_quant_segments<255>(d_input, d_output, d_offsets, d_lengths, count, max_length, type_size, stream);
}

PLUGIN_EXPORT cudaError_t run_q65535_forward_segments(const uint8_t* d_input, uint8_t* d_output,
                                                      const size_t* d_offsets, const size_t* d_lengths, size_t count,
                                                      size_t max_length, size_t span, size_t type_size,
                                                      size_t row_stride, cudaStream_t stream)
{
    (void)span;
    (void)row_stride;
    return run_quant_segments<65535>(d_input, d_output, d_offsets, d_lengths, count, max_length, type_size, stream);
}

PLUGIN_EXPORT cudaError_t run_q65535_backward_segments(const uint8_t* d_input, uint8_t* d_output,
                                                       const size_t* d_offsets, const size_t* d_lengths, size_t count,
                                                       size_t max_length, size_t span, size_t type_size,
                                                       size_t row_stride, cudaStream_t stream)
{
    (void)span;
    (void)row_stride;
    return run_quant_segments<65535>(d_input, d_output, d_offsets, d_lengths, count, max_length, type_size, stream);
}

} // extern "C"
