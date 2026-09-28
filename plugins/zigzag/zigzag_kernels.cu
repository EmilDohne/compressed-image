#include <cuda_runtime.h>
#include <cstdint>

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
    __global__ void zigzag_forward_kernel(const T* __restrict__ input, T* __restrict__ output, size_t num_elements)
    {
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid < num_elements)
        {
            constexpr int shift = sizeof(T) * 8 - 1;
            const T v = input[tid];
            // All ones for a negative residual, all zeros otherwise (an arithmetic shift on the unsigned type).
            const T sign = static_cast<T>(static_cast<T>(0) - static_cast<T>(v >> shift));
            output[tid] = static_cast<T>(static_cast<T>(v << 1) ^ sign);
        }
    }

    template <typename T>
    __global__ void zigzag_backward_kernel(const T* __restrict__ input, T* __restrict__ output, size_t num_elements)
    {
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid < num_elements)
        {
            const T u = input[tid];
            const T sign = static_cast<T>(static_cast<T>(0) - static_cast<T>(u & 1));
            output[tid] = static_cast<T>(static_cast<T>(u >> 1) ^ sign);
        }
    }

    template <typename T>
    cudaError_t launch_zigzag(const uint8_t* d_input,
                              uint8_t* d_output,
                              size_t num_elements,
                              bool forward,
                              cudaStream_t stream)
    {
        constexpr int threads = 256;
        const size_t blocks = (num_elements + threads - 1) / threads;
        const auto* input = reinterpret_cast<const T*>(d_input);
        auto* output = reinterpret_cast<T*>(d_output);

        if (forward)
        {
            zigzag_forward_kernel<T><<<blocks, threads, 0, stream>>>(input, output, num_elements);
        }
        else
        {
            zigzag_backward_kernel<T><<<blocks, threads, 0, stream>>>(input, output, num_elements);
        }
        return cudaGetLastError();
    }

    cudaError_t run_zigzag(const uint8_t* d_input,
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

        const size_t num_elements = length_bytes / type_size;
        switch (type_size)
        {
        case 1: return launch_zigzag<uint8_t>(d_input, d_output, num_elements, forward, stream);
        case 2: return launch_zigzag<uint16_t>(d_input, d_output, num_elements, forward, stream);
        case 4: return launch_zigzag<uint32_t>(d_input, d_output, num_elements, forward, stream);
        case 8: return launch_zigzag<uint64_t>(d_input, d_output, num_elements, forward, stream);
        default: return cudaErrorInvalidValue;
        }
    }
}

// ##########################################################################
// C-/C++-API exports
// ##########################################################################

#if defined(_WIN32)
#define PLUGIN_EXPORT __declspec(dllexport)
#else
#define PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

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
    return run_zigzag(d_input, d_output, length_bytes, type_size, /*forward=*/true, stream);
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
    return run_zigzag(d_input, d_output, length_bytes, type_size, /*forward=*/false, stream);
}

} // extern "C"
