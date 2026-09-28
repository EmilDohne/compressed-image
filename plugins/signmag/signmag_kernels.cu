#include <cuda_runtime.h>
#include <cstdint>

// ##########################################################################
// signmag Kernels (compressed_signmag_plugin)
//
// Element-wise signed -> unsigned remap of (delta) residuals as sign-magnitude: r -> (|r| << 1) | (r < 0).
// Like zigzag it clears the high bits of small residuals of either sign, but unlike zigzag (-> 2|r|-1 for
// negatives) it keeps trailing zero bits of the magnitude zero. Data converted from a narrower type (half
// read as float, quantised integers) has such trailing zeros in every residual; with zigzag the sign of
// each residual is copied into all of those low bit planes, with signmag they stay constant zero planes.
//
// Bijective over all bit patterns, typesize 1/2/4/8: the one magnitude that does not fit, INT_MIN, maps to
// 1 (|r| << 1 wraps to 0), which is otherwise unused since there is no negative zero.
// ##########################################################################

namespace
{
    template <typename T>
    __device__ __forceinline__ T sign_bit()
    {
        return static_cast<T>(static_cast<T>(1) << (sizeof(T) * 8 - 1));
    }

    template <typename T>
    __global__ void signmag_forward_kernel(const T* __restrict__ input, T* __restrict__ output, size_t num_elements)
    {
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid < num_elements)
        {
            const T v = input[tid];
            const bool negative = (v & sign_bit<T>()) != 0;
            T magnitude = v;
            if (negative)
            {
                magnitude = static_cast<T>(static_cast<T>(0) - v);
            }
            output[tid] = static_cast<T>(static_cast<T>(magnitude << 1) | static_cast<T>(negative));
        }
    }

    template <typename T>
    __global__ void signmag_backward_kernel(const T* __restrict__ input, T* __restrict__ output, size_t num_elements)
    {
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid < num_elements)
        {
            const T u = input[tid];
            const T magnitude = static_cast<T>(u >> 1);
            if ((u & 1) == 0)
            {
                output[tid] = magnitude;
            }
            else if (magnitude == 0)
            {
                output[tid] = sign_bit<T>(); // INT_MIN
            }
            else
            {
                output[tid] = static_cast<T>(static_cast<T>(0) - magnitude);
            }
        }
    }

    template <typename T>
    cudaError_t launch_signmag(const uint8_t* d_input,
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
            signmag_forward_kernel<T><<<blocks, threads, 0, stream>>>(input, output, num_elements);
        }
        else
        {
            signmag_backward_kernel<T><<<blocks, threads, 0, stream>>>(input, output, num_elements);
        }
        return cudaGetLastError();
    }

    cudaError_t run_signmag(const uint8_t* d_input,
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
        case 1: return launch_signmag<uint8_t>(d_input, d_output, num_elements, forward, stream);
        case 2: return launch_signmag<uint16_t>(d_input, d_output, num_elements, forward, stream);
        case 4: return launch_signmag<uint32_t>(d_input, d_output, num_elements, forward, stream);
        case 8: return launch_signmag<uint64_t>(d_input, d_output, num_elements, forward, stream);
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

PLUGIN_EXPORT cudaError_t run_signmag_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    // signmag is element-wise; it has no notion of rows.
    (void)row_stride;
    return run_signmag(d_input, d_output, length_bytes, type_size, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_signmag_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    // signmag is element-wise; it has no notion of rows.
    (void)row_stride;
    return run_signmag(d_input, d_output, length_bytes, type_size, /*forward=*/false, stream);
}

} // extern "C"
