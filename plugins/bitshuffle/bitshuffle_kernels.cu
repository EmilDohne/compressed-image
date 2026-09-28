#include <cuda_runtime.h>
#include <cuda/std/array>
#include <cstdint>

// ##########################################################################
// bitshuffle Kernels (compressed_bitshuffle_plugin)
//
// Bit-plane transpose over the whole buffer: plane k holds bit k of every element, in element order, packed
// little-endian (element e -> bit e % 32 of 32-bit word e / 32). Planes are stored LSB plane first, each
// n / 32 words long. Where byte shuffle keeps a byte's live and dead bits together, this separates them, so
// the leading-zero planes of small (zigzag / signmag) residuals become runs of zeros the codec removes.
//
// Planes span the whole filtered buffer (the chunk), not the codec block: one plane is homogeneous data
// and compresses best on its own. Only full groups of 32 elements are transposed; the tail (the remaining
// n % 32 elements plus any bytes past the last element) is copied through unchanged.
//
// One warp builds the 8 * typesize plane words of one 32-element group with __ballot_sync. A block of 32
// warps stages its words in shared memory so that each plane is written / read as 32 consecutive words.
// ##########################################################################

namespace
{
    constexpr int s_warps_per_block = 32;
    constexpr int s_threads_per_block = s_warps_per_block * 32;

    /// Plane words of one block: words[k][w] = plane k of the block's w-th 32-element group.
    template <typename T>
    using plane_words = cuda::std::array<cuda::std::array<uint32_t, s_warps_per_block>, sizeof(T) * 8>;

    // ##########################################################################
    // Kernels
    // ##########################################################################

    template <typename T>
    __global__ void bitshuffle_forward_kernel(const T* __restrict__ input, uint32_t* __restrict__ output, size_t groups)
    {
        constexpr int bits = sizeof(T) * 8;
        __shared__ plane_words<T> words;

        const int warp = static_cast<int>(threadIdx.x) / 32;
        const int lane = static_cast<int>(threadIdx.x) % 32;
        const size_t first_group = static_cast<size_t>(blockIdx.x) * s_warps_per_block;
        const size_t group = first_group + warp;

        // Whole warps drop out together, so the full ballot mask stays valid.
        if (group < groups)
        {
            const T value = input[group * 32 + lane];
#pragma unroll
            for (int k = 0; k < bits; ++k)
            {
                const uint32_t plane = __ballot_sync(0xffffffffu, static_cast<int>((value >> k) & 1));
                if (lane == 0)
                {
                    words[k][warp] = plane;
                }
            }
        }
        __syncthreads();

        for (int i = static_cast<int>(threadIdx.x); i < bits * s_warps_per_block; i += s_threads_per_block)
        {
            const int k = i / s_warps_per_block;
            const int w = i % s_warps_per_block;
            if (first_group + w < groups)
            {
                output[k * groups + first_group + w] = words[k][w];
            }
        }
    }

    template <typename T>
    __global__ void bitshuffle_backward_kernel(const uint32_t* __restrict__ input, T* __restrict__ output, size_t groups)
    {
        constexpr int bits = sizeof(T) * 8;
        __shared__ plane_words<T> words;

        const size_t first_group = static_cast<size_t>(blockIdx.x) * s_warps_per_block;
        for (int i = static_cast<int>(threadIdx.x); i < bits * s_warps_per_block; i += s_threads_per_block)
        {
            const int k = i / s_warps_per_block;
            const int w = i % s_warps_per_block;
            if (first_group + w < groups)
            {
                words[k][w] = input[k * groups + first_group + w];
            }
        }
        __syncthreads();

        const int warp = static_cast<int>(threadIdx.x) / 32;
        const int lane = static_cast<int>(threadIdx.x) % 32;
        const size_t group = first_group + warp;
        if (group < groups)
        {
            T value = 0;
#pragma unroll
            for (int k = 0; k < bits; ++k)
            {
                value |= static_cast<T>(static_cast<T>((words[k][warp] >> lane) & 1u) << k);
            }
            output[group * 32 + lane] = value;
        }
    }

    // ##########################################################################
    // Launch
    // ##########################################################################

    template <typename T>
    cudaError_t launch_bitshuffle(const uint8_t* d_input,
                                  uint8_t* d_output,
                                  size_t length_bytes,
                                  bool forward,
                                  cudaStream_t stream)
    {
        const size_t groups = length_bytes / sizeof(T) / 32;
        const size_t body_bytes = groups * 32 * sizeof(T);

        if (groups > 0)
        {
            const size_t blocks = (groups + s_warps_per_block - 1) / s_warps_per_block;
            if (forward)
            {
                bitshuffle_forward_kernel<T><<<blocks, s_threads_per_block, 0, stream>>>(
                    reinterpret_cast<const T*>(d_input), reinterpret_cast<uint32_t*>(d_output), groups);
            }
            else
            {
                bitshuffle_backward_kernel<T><<<blocks, s_threads_per_block, 0, stream>>>(
                    reinterpret_cast<const uint32_t*>(d_input), reinterpret_cast<T*>(d_output), groups);
            }

            if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess)
            {
                return err;
            }
        }

        if (length_bytes > body_bytes)
        {
            return cudaMemcpyAsync(d_output + body_bytes,
                                   d_input + body_bytes,
                                   length_bytes - body_bytes,
                                   cudaMemcpyDeviceToDevice,
                                   stream);
        }
        return cudaSuccess;
    }

    cudaError_t run_bitshuffle(const uint8_t* d_input,
                               uint8_t* d_output,
                               size_t length_bytes,
                               size_t type_size,
                               bool forward,
                               cudaStream_t stream)
    {
        if (length_bytes == 0 || type_size == 0)
        {
            return cudaErrorInvalidValue;
        }

        switch (type_size)
        {
        case 1: return launch_bitshuffle<uint8_t>(d_input, d_output, length_bytes, forward, stream);
        case 2: return launch_bitshuffle<uint16_t>(d_input, d_output, length_bytes, forward, stream);
        case 4: return launch_bitshuffle<uint32_t>(d_input, d_output, length_bytes, forward, stream);
        case 8: return launch_bitshuffle<uint64_t>(d_input, d_output, length_bytes, forward, stream);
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

PLUGIN_EXPORT cudaError_t run_bitshuffle_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    // bitshuffle transposes the whole buffer; it has no notion of rows.
    (void)row_stride;
    return run_bitshuffle(d_input, d_output, length_bytes, type_size, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_bitshuffle_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    // bitshuffle transposes the whole buffer; it has no notion of rows.
    (void)row_stride;
    return run_bitshuffle(d_input, d_output, length_bytes, type_size, /*forward=*/false, stream);
}

} // extern "C"
