#include <cstdint>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

// ##########################################################################
// gather: many device-to-device copies in one kernel
// ##########################################################################
//
// Compacts nvcomp's fixed-stride compressed blocks into tightly packed chunk buffers. One cudaMemcpyAsync per block
// (or cudaMemcpyBatchAsync, which the driver still splits up) costs ~8 us of host time per block; cub's batched
// memcpy does all of them in a single launch.
//
// gather_2d: many rectangle copies (tiles into their place in a channel) in one kernel. cub's batched memcpy over one
// entry per row reached ~130 GB/s on 2 KB rows (a quarter of decompress-to-device time on tiled float frames).

#if defined(_WIN32)
#define PLUGIN_EXPORT __declspec(dllexport)
#else
#define PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

namespace
{
    /// Copy every row of one rectangle (`item`: dst, src, dst pitch, src pitch, row bytes, rows) in units of W.
    template<typename W>
    __device__ void copy_rows(const size_t* item, const size_t first, const size_t stride)
    {
        auto* dst = reinterpret_cast<uint8_t*>(item[0]);
        const auto* src = reinterpret_cast<const uint8_t*>(item[1]);
        const size_t units = item[4] / sizeof(W);
        const size_t total = units * item[5];
        for (size_t u = first; u < total; u += stride)
        {
            const size_t row = u / units;
            const size_t x = u - row * units;
            reinterpret_cast<W*>(dst + row * item[2])[x] = reinterpret_cast<const W*>(src + row * item[3])[x];
        }
    }

    /// One rectangle per blockIdx.y (offset by `first_item`), its units spread over the blocks of blockIdx.x; the
    /// widest unit every address, pitch and row length is a multiple of.
    __global__ void gather_2d_kernel(const size_t* items, const size_t first_item)
    {
        const size_t* item = items + (first_item + blockIdx.y) * 6;
        const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
        const size_t align = item[0] | item[1] | item[2] | item[3] | item[4];
        if (align % 16 == 0)
        {
            copy_rows<uint4>(item, first, stride);
        }
        else if (align % 8 == 0)
        {
            copy_rows<uint2>(item, first, stride);
        }
        else if (align % 4 == 0)
        {
            copy_rows<uint32_t>(item, first, stride);
        }
        else if (align % 2 == 0)
        {
            copy_rows<uint16_t>(item, first, stride);
        }
        else
        {
            copy_rows<uint8_t>(item, first, stride);
        }
    }
} // namespace

extern "C"
{
    /// Copy `sizes[i]` bytes from `srcs[i]` to `dsts[i]` for every i < count. All three arrays live in device memory.
    PLUGIN_EXPORT cudaError_t run_gather(
        const uint8_t* const* d_srcs,
        uint8_t* const* d_dsts,
        const size_t* d_sizes,
        size_t count,
        cudaStream_t stream)
    {
        if (count == 0)
            return cudaSuccess;
        const auto n = static_cast<::cuda::std::int64_t>(count);
        size_t temp_bytes = 0;
        cudaError_t err = cub::DeviceMemcpy::Batched(nullptr, temp_bytes, d_srcs, d_dsts, d_sizes, n, stream);
        if (err != cudaSuccess)
            return err;
        void* temp = nullptr;
        err = cudaMallocAsync(&temp, temp_bytes, stream);
        if (err != cudaSuccess)
            return err;
        err = cub::DeviceMemcpy::Batched(temp, temp_bytes, d_srcs, d_dsts, d_sizes, n, stream);
        const cudaError_t free_err = cudaFreeAsync(temp, stream);
        return err != cudaSuccess ? err : free_err;
    }

    /// Copy `count` rectangles (6 size_t per item in device memory: dst, src, dst pitch, src pitch, row bytes, rows) in
    /// one launch per 65535 items. `max_bytes`: the largest rectangle's bytes, which sizes the grid.
    PLUGIN_EXPORT cudaError_t run_gather_2d(const size_t* d_items, size_t count, size_t max_bytes, cudaStream_t stream)
    {
        constexpr unsigned int threads = 256;
        constexpr size_t bytes_per_block = 16 * threads * 4; // ~4 uint4 per thread
        const size_t blocks = (max_bytes + bytes_per_block - 1) / bytes_per_block;
        const dim3 block(threads);
        for (size_t first = 0; first < count; first += 65535)
        {
            const size_t items = count - first < 65535 ? count - first : 65535;
            const dim3 grid(
                static_cast<unsigned int>(blocks < 1 ? 1 : (blocks > 4096 ? 4096 : blocks)),
                static_cast<unsigned int>(items));
            gather_2d_kernel<<<grid, block, 0, stream>>>(d_items, first);
        }
        return cudaGetLastError();
    }
}
