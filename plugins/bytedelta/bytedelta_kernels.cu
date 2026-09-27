#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cuda/std/functional>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <stdint.h>

// ##########################################################################
// bytedelta kernels
// ##########################################################################
//
// Runs on already-shuffled data: the buffer is `typesize` independent byte lanes, each
// `stream_len = length / typesize` bytes long. Flat 1D horizontal byte delta within each lane.
// `row_stride` is accepted only for ABI parity and is ignored.

__global__ void bytedelta_forward_kernel(const uint8_t* input, uint8_t* output, size_t length, size_t stream_len)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < length)
    {
        if (tid % stream_len == 0)
        {
            output[tid] = input[tid];
        }
        else
        {
            output[tid] = input[tid] - input[tid - 1];
        }
    }
}

// The backward pass is a prefix sum (mod 256) that restarts at every lane: a segmented scan keyed by the lane index,
// done by cub's single-pass decoupled-lookback scan over the whole buffer (one block per lane was ~100x slower).
struct lane_of
{
    size_t stream_len;
    __host__ __device__ size_t operator()(size_t i) const { return i / stream_len; }
};

struct add_mod_256
{
    __host__ __device__ uint8_t operator()(uint8_t a, uint8_t b) const { return static_cast<uint8_t>(a + b); }
};

// ##########################################################################
// C-/C++-API exports
// ##########################################################################

#if defined(_WIN32)
#define PLUGIN_EXPORT __declspec(dllexport)
#else
#define PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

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
    if (length == 0 || typesize == 0) return cudaErrorInvalidValue;

    size_t stream_len = length / typesize;
    int threads = 256;
    size_t blocks = (length + threads - 1) / threads;

    bytedelta_forward_kernel<<<blocks, threads, 0, stream>>>(d_input, d_output, length, stream_len);
    return cudaGetLastError();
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
    if (length == 0 || type_size == 0) return cudaErrorInvalidValue;

    const size_t stream_len = length / type_size;
    const size_t count = stream_len * type_size;
    if (count == 0) return cudaSuccess;
    const auto keys = thrust::make_transform_iterator(thrust::counting_iterator<size_t>(0), lane_of{stream_len});

    size_t temp_bytes = 0;
    cudaError_t err = cub::DeviceScan::InclusiveScanByKey(
        nullptr, temp_bytes, keys, d_input, d_output, add_mod_256{}, count, cuda::std::equal_to<>{}, stream);
    if (err != cudaSuccess) return err;
    void* temp = nullptr;
    err = cudaMallocAsync(&temp, temp_bytes, stream);
    if (err != cudaSuccess) return err;
    err = cub::DeviceScan::InclusiveScanByKey(
        temp, temp_bytes, keys, d_input, d_output, add_mod_256{}, count, cuda::std::equal_to<>{}, stream);
    const cudaError_t free_err = cudaFreeAsync(temp, stream);
    return err != cudaSuccess ? err : free_err;
}
}
