#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <stdint.h>

// ##########################################################################
// gather: many device-to-device copies in one kernel
// ##########################################################################
//
// Compacts nvcomp's fixed-stride compressed blocks into tightly packed chunk buffers. One cudaMemcpyAsync per block
// (or cudaMemcpyBatchAsync, which the driver still splits up) costs ~8 us of host time per block; cub's batched
// memcpy does all of them in a single launch.

#if defined(_WIN32)
#define PLUGIN_EXPORT __declspec(dllexport)
#else
#define PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {
/// Copy `sizes[i]` bytes from `srcs[i]` to `dsts[i]` for every i < count. All three arrays live in device memory.
PLUGIN_EXPORT cudaError_t run_gather(
    const uint8_t* const* d_srcs,
    uint8_t* const* d_dsts,
    const size_t* d_sizes,
    size_t count,
    cudaStream_t stream)
{
    if (count == 0) return cudaSuccess;
    const auto n = static_cast<::cuda::std::int64_t>(count);
    size_t temp_bytes = 0;
    cudaError_t err = cub::DeviceMemcpy::Batched(nullptr, temp_bytes, d_srcs, d_dsts, d_sizes, n, stream);
    if (err != cudaSuccess) return err;
    void* temp = nullptr;
    err = cudaMallocAsync(&temp, temp_bytes, stream);
    if (err != cudaSuccess) return err;
    err = cub::DeviceMemcpy::Batched(temp, temp_bytes, d_srcs, d_dsts, d_sizes, n, stream);
    const cudaError_t free_err = cudaFreeAsync(temp, stream);
    return err != cudaSuccess ? err : free_err;
}
}
