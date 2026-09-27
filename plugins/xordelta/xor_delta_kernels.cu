#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <stdint.h>

// ##########################################################################
// XOR Delta Kernels (Bitwise XOR)
// ##########################################################################
//
// Flat 1D horizontal XOR delta (against the left neighbour). `row_stride` is accepted only for
// ABI parity and is ignored.

/// \brief Functor for computing the bitwise XOR of two elements in CUB scans
struct XorOp
{
    template <typename T>
    __host__ __device__ __forceinline__ T operator()(const T& a, const T& b) const
    {
        return a ^ b;
    }
};

template <typename T>
__global__ void xor_delta_forward_kernel(const T* input, T* output, size_t num_elements)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < num_elements)
    {
        if (tid == 0)
        {
            output[tid] = input[tid];
        }
        else
        {
            output[tid] = input[tid] ^ input[tid - 1];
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

namespace
{
template <typename T>
void launch_xor_forward(const uint8_t* d_in, uint8_t* d_out, size_t num_elements, cudaStream_t stream)
{
    const auto* in = reinterpret_cast<const T*>(d_in);
    auto* out = reinterpret_cast<T*>(d_out);
    const int threads = 256;
    size_t blocks = (num_elements + threads - 1) / threads;
    xor_delta_forward_kernel<T><<<blocks, threads, 0, stream>>>(in, out, num_elements);
}

// The backward pass is an inclusive XOR prefix scan, done by cub's single-pass decoupled-lookback device scan; the
// former single-block loop serialized the whole buffer on one SM.
template <typename T>
cudaError_t launch_xor_backward(const uint8_t* d_in, uint8_t* d_out, size_t num_elements, cudaStream_t stream)
{
    const auto* in = reinterpret_cast<const T*>(d_in);
    auto* out = reinterpret_cast<T*>(d_out);
    size_t temp_bytes = 0;
    cudaError_t err = cub::DeviceScan::InclusiveScan(nullptr, temp_bytes, in, out, XorOp{}, num_elements, stream);
    if (err != cudaSuccess) return err;
    void* temp = nullptr;
    err = cudaMallocAsync(&temp, temp_bytes, stream);
    if (err != cudaSuccess) return err;
    err = cub::DeviceScan::InclusiveScan(temp, temp_bytes, in, out, XorOp{}, num_elements, stream);
    const cudaError_t free_err = cudaFreeAsync(temp, stream);
    return err != cudaSuccess ? err : free_err;
}
}

extern "C" {
PLUGIN_EXPORT cudaError_t run_xor_delta_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    (void)row_stride;
    if (length_bytes == 0 || type_size == 0) return cudaErrorInvalidValue;

    size_t num_elements = length_bytes / type_size;

    switch (type_size)
    {
    case 1: launch_xor_forward<uint8_t>(d_input, d_output, num_elements, stream); break;
    case 2: launch_xor_forward<uint16_t>(d_input, d_output, num_elements, stream); break;
    case 4: launch_xor_forward<uint32_t>(d_input, d_output, num_elements, stream); break;
    case 8: launch_xor_forward<uint64_t>(d_input, d_output, num_elements, stream); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

PLUGIN_EXPORT cudaError_t run_xor_delta_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    const size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    (void)row_stride;
    if (length_bytes == 0 || type_size == 0) return cudaErrorInvalidValue;

    size_t num_elements = length_bytes / type_size;

    if (num_elements == 0) return cudaSuccess;
    switch (type_size)
    {
    case 1: return launch_xor_backward<uint8_t>(d_input, d_output, num_elements, stream);
    case 2: return launch_xor_backward<uint16_t>(d_input, d_output, num_elements, stream);
    case 4: return launch_xor_backward<uint32_t>(d_input, d_output, num_elements, stream);
    case 8: return launch_xor_backward<uint64_t>(d_input, d_output, num_elements, stream);
    default: return cudaErrorInvalidValue;
    }
}
}
