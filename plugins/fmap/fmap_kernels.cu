#include <cuda_runtime.h>
#include <cstdint>

#include "common/segments.cuh"

// ##########################################################################
// fmap Kernels (compressed_fmap_plugin)
//
// Monotonic order map for IEEE-754 bit patterns. IEEE floats are
// sign-magnitude: as raw integers, negative values sort above positive ones
// and in *reverse* order among themselves, so arithmetic deltas across sign
// or magnitude changes produce huge residuals.
//
// This bijection remaps the bits so that unsigned integer ordering matches
// numeric ordering (the same trick used to radix-sort floats):
//
//   forward:  sign set  -> flip ALL bits   (un-reverses the negatives)
//             sign clear-> flip sign bit   (moves positives above negatives)
//   backward: exact inverse
//
// After the map, x < y numerically  <=>  map(x) < map(y) as unsigned ints,
// so a subsequent (wrapped) integer delta produces small, magnitude-ordered
// residuals on smooth data -- exactly what zigzag + shuffle exploit.
//
// Properties:
//   - Bijection over ALL bit patterns: NaN payloads, +/-Inf, -0.0 vs +0.0
//     and denormals round-trip bit-exactly. Strictly lossless.
//   - Element-wise and branch-cheap; safe in-place or out-of-place.
//   - type_size 2 = half, 4 = float, 8 = double. (1 is rejected: there is
//     no 8-bit float type in this pipeline.)
//
// Intended pipeline position: FIRST, before delta:
//   forward:  fmap -> delta(+zigzag) -> shuffle -> compressor
//   backward: un-shuffle -> un-delta -> un-fmap
// (The backward pipeline iterates filters in reverse, so just list it first.)
// ##########################################################################

namespace
{
    template <typename T>
    __device__ __forceinline__ T sign_mask()
    {
        return static_cast<T>(static_cast<T>(1) << (sizeof(T) * 8 - 1));
    }

    template <typename T>
    __global__ void fmap_forward_kernel(const uint8_t* __restrict__ d_input,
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
            const T v = input[tid];
            const T sign = sign_mask<T>();
            // negative: flip all bits; positive: flip just the sign bit
            output[tid] = (v & sign) ? static_cast<T>(~v) : static_cast<T>(v | sign);
        }
    }

    template <typename T>
    __global__ void fmap_backward_kernel(const uint8_t* __restrict__ d_input,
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
            const T v = input[tid];
            const T sign = sign_mask<T>();
            // mapped positives have the sign bit set, mapped negatives do not
            output[tid] = (v & sign) ? static_cast<T>(v & static_cast<T>(~sign)) : static_cast<T>(~v);
        }
    }

    template <typename T>
    cudaError_t launch_fmap(const uint8_t* d_input,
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
                fmap_forward_kernel<T><<<dim3(blocks, n), threads, 0, stream>>>(d_input, d_output, segs, first);
            }
            else
            {
                fmap_backward_kernel<T><<<dim3(blocks, n), threads, 0, stream>>>(d_input, d_output, segs, first);
            }
        });
    }

    cudaError_t run_fmap(const uint8_t* d_input,
                         uint8_t* d_output,
                         const plugin::segments& segs,
                         size_t max_length,
                         size_t type_size,
                         bool forward,
                         cudaStream_t stream)
    {
        switch (type_size)
        {
        case 2: return launch_fmap<uint16_t>(d_input, d_output, segs, max_length, forward, stream); // half
        case 4: return launch_fmap<uint32_t>(d_input, d_output, segs, max_length, forward, stream); // float
        case 8: return launch_fmap<uint64_t>(d_input, d_output, segs, max_length, forward, stream); // double (no 8-bit float type)
        default: return cudaErrorInvalidValue;
        }
    }

    cudaError_t run_fmap_chunk(const uint8_t* d_input,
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
        return run_fmap(d_input, d_output, plugin::segments{nullptr, nullptr, 1, length_bytes}, length_bytes,
                        type_size, forward, stream);
    }
}

// ##########################################################################
// C-/C++-API exports
// ##########################################################################

extern "C" {

PLUGIN_EXPORT cudaError_t run_fmap_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    // fmap is an element-wise IEEE-754 order map; it has no notion of rows.
    (void)row_stride;
    return run_fmap_chunk(d_input, d_output, length_bytes, type_size, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_fmap_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    // fmap is an element-wise IEEE-754 order map; it has no notion of rows.
    (void)row_stride;
    return run_fmap_chunk(d_input, d_output, length_bytes, type_size, /*forward=*/false, stream);
}

/// Every segment of a batch buffer in one launch (see plugin::segments).
PLUGIN_EXPORT cudaError_t run_fmap_forward_segments(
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
    return run_fmap(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                      /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_fmap_backward_segments(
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
    return run_fmap(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                      /*forward=*/false, stream);
}

} // extern "C"
