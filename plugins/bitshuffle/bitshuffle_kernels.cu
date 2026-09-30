#include <cuda_runtime.h>
#include <cuda/std/array>
#include <cstdint>

#include "common/segments.cuh"

// ##########################################################################
// bitshuffle Kernels (compressed_bitshuffle_plugin)
//
// Bit-plane transpose over the whole buffer: plane k holds bit k of every element, in element order, packed
// little-endian (element e -> bit e % 32 of 32-bit word e / 32). Planes are stored LSB plane first, each
// n / 32 words long. Where byte shuffle keeps a byte's live and dead bits together, this separates them, so
// the leading-zero planes of small (zigzag / signmag) residuals become runs of zeros the codec removes.
//
// Planes span the whole filtered buffer (the chunk / segment), not the codec block: one plane is homogeneous
// data and compresses best on its own. Only full groups of 32 elements are transposed; the tail (the remaining
// n % 32 elements plus any bytes past the last element) is copied through unchanged by block 0 of the segment.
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

    /// Block 0 of each segment copies the bytes past the last full group of 32 elements.
    __device__ __forceinline__ void copy_tail(const uint8_t* input, uint8_t* output, size_t body_bytes, size_t length)
    {
        if (blockIdx.x == 0)
        {
            for (size_t i = body_bytes + threadIdx.x; i < length; i += blockDim.x)
            {
                output[i] = input[i];
            }
        }
    }

    template <typename T>
    __global__ void bitshuffle_forward_kernel(const uint8_t* __restrict__ d_input,
                                              uint8_t* __restrict__ d_output,
                                              const plugin::segments segs,
                                              const size_t first)
    {
        constexpr int bits = sizeof(T) * 8;
        __shared__ plane_words<T> words;

        const size_t s = first + blockIdx.y;
        const size_t length = segs.bytes(s);
        const size_t groups = length / sizeof(T) / 32;
        const uint8_t* segment_input = d_input + segs.offset(s);
        uint8_t* segment_output = d_output + segs.offset(s);
        copy_tail(segment_input, segment_output, groups * 32 * sizeof(T), length);

        const size_t first_group = static_cast<size_t>(blockIdx.x) * s_warps_per_block;
        if (first_group >= groups)
        {
            return; // uniform across the block, before any barrier
        }
        const T* input = reinterpret_cast<const T*>(segment_input);
        auto* output = reinterpret_cast<uint32_t*>(segment_output);
        const int warp = static_cast<int>(threadIdx.x) / 32;
        const int lane = static_cast<int>(threadIdx.x) % 32;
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
    __global__ void bitshuffle_backward_kernel(const uint8_t* __restrict__ d_input,
                                               uint8_t* __restrict__ d_output,
                                               const plugin::segments segs,
                                               const size_t first)
    {
        constexpr int bits = sizeof(T) * 8;
        __shared__ plane_words<T> words;

        const size_t s = first + blockIdx.y;
        const size_t length = segs.bytes(s);
        const size_t groups = length / sizeof(T) / 32;
        const uint8_t* segment_input = d_input + segs.offset(s);
        uint8_t* segment_output = d_output + segs.offset(s);
        copy_tail(segment_input, segment_output, groups * 32 * sizeof(T), length);

        const size_t first_group = static_cast<size_t>(blockIdx.x) * s_warps_per_block;
        if (first_group >= groups)
        {
            return; // uniform across the block, before any barrier
        }
        const auto* input = reinterpret_cast<const uint32_t*>(segment_input);
        T* output = reinterpret_cast<T*>(segment_output);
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
                                  const plugin::segments& segs,
                                  size_t max_length,
                                  bool forward,
                                  cudaStream_t stream)
    {
        const unsigned int blocks = plugin::blocks_for(max_length / sizeof(T) / 32, s_warps_per_block);
        return plugin::for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
        {
            if (forward)
            {
                bitshuffle_forward_kernel<T><<<dim3(blocks, n), s_threads_per_block, 0, stream>>>(
                    d_input, d_output, segs, first);
            }
            else
            {
                bitshuffle_backward_kernel<T><<<dim3(blocks, n), s_threads_per_block, 0, stream>>>(
                    d_input, d_output, segs, first);
            }
        });
    }

    cudaError_t run_bitshuffle(const uint8_t* d_input,
                               uint8_t* d_output,
                               const plugin::segments& segs,
                               size_t max_length,
                               size_t type_size,
                               bool forward,
                               cudaStream_t stream)
    {
        switch (type_size)
        {
        case 1: return launch_bitshuffle<uint8_t>(d_input, d_output, segs, max_length, forward, stream);
        case 2: return launch_bitshuffle<uint16_t>(d_input, d_output, segs, max_length, forward, stream);
        case 4: return launch_bitshuffle<uint32_t>(d_input, d_output, segs, max_length, forward, stream);
        case 8: return launch_bitshuffle<uint64_t>(d_input, d_output, segs, max_length, forward, stream);
        default: return cudaErrorInvalidValue;
        }
    }

    cudaError_t run_bitshuffle_chunk(const uint8_t* d_input,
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
        return run_bitshuffle(d_input, d_output, plugin::segments{nullptr, nullptr, 1, length_bytes}, length_bytes,
                              type_size, forward, stream);
    }
}

// ##########################################################################
// C-/C++-API exports
// ##########################################################################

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
    return run_bitshuffle_chunk(d_input, d_output, length_bytes, type_size, /*forward=*/true, stream);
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
    return run_bitshuffle_chunk(d_input, d_output, length_bytes, type_size, /*forward=*/false, stream);
}

/// Every segment of a batch buffer in one launch (see plugin::segments).
PLUGIN_EXPORT cudaError_t run_bitshuffle_forward_segments(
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
    return run_bitshuffle(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                          /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_bitshuffle_backward_segments(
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
    return run_bitshuffle(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                          /*forward=*/false, stream);
}

} // extern "C"
