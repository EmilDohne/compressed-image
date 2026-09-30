#include <cuda_runtime.h>
#include <cstdint>

#include "common/segments.cuh"

// ##########################################################################
// zigzag Kernels (compressed_zigzag_plugin)
//
// Element-wise signed -> unsigned remap of (delta) residuals: 0, -1, 1, -2, 2 ... -> 0, 1, 2, 3, 4 ...
// Small magnitudes of either sign end up with their high bits clear, which a following bitshuffle (or
// shuffle) turns into all-zero planes. Bijective over all bit patterns, typesize 1/2/4/8.
//
// Prefer signmag for data whose residuals carry trailing zero bits (quantised / converted data): zigzag
// maps a negative residual to 2|r|-1, which turns those zeros into ones and copies the sign into every
// low bit plane. zigzag wins where there is no such structure (8-bit data).
// ##########################################################################

namespace
{

    template <typename T>
    __global__ void zigzag_forward_kernel(const uint8_t* __restrict__ d_input,
                                        uint8_t* __restrict__ d_output,
                                        const plugin::segments segs,
                                        const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid < segs.bytes(s) / sizeof(T))
        {
            const T* input = reinterpret_cast<const T*>(d_input + segs.offset(s));
            T* output = reinterpret_cast<T*>(d_output + segs.offset(s));
            constexpr int shift = sizeof(T) * 8 - 1;
            const T v = input[tid];
            // All ones for a negative residual, all zeros otherwise (an arithmetic shift on the unsigned type).
            const T sign = static_cast<T>(static_cast<T>(0) - static_cast<T>(v >> shift));
            output[tid] = static_cast<T>(static_cast<T>(v << 1) ^ sign);
        }
    }

    template <typename T>
    __global__ void zigzag_backward_kernel(const uint8_t* __restrict__ d_input,
                                        uint8_t* __restrict__ d_output,
                                        const plugin::segments segs,
                                        const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid < segs.bytes(s) / sizeof(T))
        {
            const T* input = reinterpret_cast<const T*>(d_input + segs.offset(s));
            T* output = reinterpret_cast<T*>(d_output + segs.offset(s));
            const T u = input[tid];
            const T sign = static_cast<T>(static_cast<T>(0) - static_cast<T>(u & 1));
            output[tid] = static_cast<T>(static_cast<T>(u >> 1) ^ sign);
        }
    }

    template <typename T>
    cudaError_t launch_zigzag(const uint8_t* d_input,
                            uint8_t* d_output,
                            const plugin::segments& segs,
                            size_t max_length,
                            bool forward,
                            cudaStream_t stream)
    {
        constexpr size_t threads = 256;
        const unsigned int blocks = plugin::blocks_for(max_length / sizeof(T), threads);
        return plugin::for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
        {
            if (forward)
            {
                zigzag_forward_kernel<T><<<dim3(blocks, n), threads, 0, stream>>>(d_input, d_output, segs, first);
            }
            else
            {
                zigzag_backward_kernel<T><<<dim3(blocks, n), threads, 0, stream>>>(d_input, d_output, segs, first);
            }
        });
    }

    cudaError_t run_zigzag(const uint8_t* d_input,
                         uint8_t* d_output,
                         const plugin::segments& segs,
                         size_t max_length,
                         size_t type_size,
                         bool forward,
                         cudaStream_t stream)
    {
        switch (type_size)
        {
        case 1: return launch_zigzag<uint8_t>(d_input, d_output, segs, max_length, forward, stream);
        case 2: return launch_zigzag<uint16_t>(d_input, d_output, segs, max_length, forward, stream);
        case 4: return launch_zigzag<uint32_t>(d_input, d_output, segs, max_length, forward, stream);
        case 8: return launch_zigzag<uint64_t>(d_input, d_output, segs, max_length, forward, stream);
        default: return cudaErrorInvalidValue;
        }
    }

    cudaError_t run_zigzag_chunk(const uint8_t* d_input,
                               uint8_t* d_output,
                               size_t length_bytes,
                               size_t type_size,
                               bool forward,
                               cudaStream_t stream)
    {
        if (length_bytes == 0 || type_size == 0 || length_bytes % type_size != 0)
        {
            return cudaErrorInvalidValue;
        }
        return run_zigzag(d_input, d_output, plugin::segments{nullptr, nullptr, 1, length_bytes}, length_bytes,
                        type_size, forward, stream);
    }
}

// ##########################################################################
// C-/C++-API exports
// ##########################################################################

extern "C" {

PLUGIN_EXPORT cudaError_t run_zigzag_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    // zigzag is element-wise; it has no notion of rows.
    (void)row_stride;
    return run_zigzag_chunk(d_input, d_output, length_bytes, type_size, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_zigzag_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    // zigzag is element-wise; it has no notion of rows.
    (void)row_stride;
    return run_zigzag_chunk(d_input, d_output, length_bytes, type_size, /*forward=*/false, stream);
}

/// Every segment of a batch buffer in one launch (see plugin::segments).
PLUGIN_EXPORT cudaError_t run_zigzag_forward_segments(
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
    return run_zigzag(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                      /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_zigzag_backward_segments(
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
    return run_zigzag(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                      /*forward=*/false, stream);
}

} // extern "C"
