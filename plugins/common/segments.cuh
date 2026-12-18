#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// ##########################################################################
// Segments (shared by the filter plugins)
//
// A batch buffer holds many chunks back to back (at ascending, 256-byte aligned offsets). Every filter treats each
// chunk - a segment - exactly like a buffer of its own, which is what the compressed format records, so one launch
// over all the segments of a batch writes the bytes one launch per chunk did. Kernels take the segment from
// blockIdx.y (+ the slice's first segment) and the position inside it from blockIdx.x; blocks past a segment's own
// length return at once. The per-chunk entry points are the one-segment case.
// ##########################################################################

namespace plugin
{
    /// \brief `count` segments of a buffer: segment s is lengths[s] bytes at byte offsets[s] (device arrays,
    /// offsets ascending). With offsets == nullptr it is one segment of `length` bytes at 0.
    struct segments
    {
        const size_t* offsets = nullptr;
        const size_t* lengths = nullptr;
        size_t count = 1;
        size_t length = 0;

        __host__ __device__ __forceinline__ size_t offset(const size_t s) const
        {
            if (offsets == nullptr)
            {
                return 0;
            }
            return offsets[s];
        }

        __host__ __device__ __forceinline__ size_t bytes(const size_t s) const
        {
            if (offsets == nullptr)
            {
                return length;
            }
            return lengths[s];
        }

        /// The segment holding byte `position`; bytes between a segment's end and the next offset (padding)
        /// belong to the segment before them.
        __host__ __device__ __forceinline__ size_t segment_of(const size_t position) const
        {
            if (offsets == nullptr)
            {
                return 0;
            }
            size_t lo = 0;
            size_t hi = count;
            while (hi - lo > 1)
            {
                const size_t mid = (lo + hi) / 2;
                if (offsets[mid] <= position)
                {
                    lo = mid;
                }
                else
                {
                    hi = mid;
                }
            }
            return lo;
        }
    };

    /// The most segments one launch covers (the grid.y limit).
    constexpr size_t s_max_grid_y = 65535;

    /// \brief Call `launch(first, n)` for consecutive slices of at most s_max_grid_y segments; stops at the first
    /// error. `launch` enqueues one kernel with grid.y == n whose segment index is first + blockIdx.y.
    template <typename Launch>
    cudaError_t for_each_slice(const size_t count, Launch&& launch)
    {
        for (size_t first = 0; first < count; first += s_max_grid_y)
        {
            const size_t n = count - first < s_max_grid_y ? count - first : s_max_grid_y;
            launch(first, static_cast<unsigned int>(n));
            if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess)
            {
                return err;
            }
        }
        return cudaSuccess;
    }

    /// Blocks of `threads` needed to cover `items`, at least one (a grid dimension of 0 is invalid).
    inline unsigned int blocks_for(const size_t items, const size_t threads)
    {
        const size_t blocks = (items + threads - 1) / threads;
        return static_cast<unsigned int>(blocks > 0 ? blocks : 1);
    }

    /// \brief Copy every segment unchanged (a filter whose transform is the identity for this layout).
    static __global__ void copy_kernel(const uint8_t* __restrict__ input,
                                       uint8_t* __restrict__ output,
                                       const segments segs,
                                       const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < segs.bytes(s))
        {
            output[segs.offset(s) + i] = input[segs.offset(s) + i];
        }
    }

    inline cudaError_t copy_segments(const uint8_t* input,
                                     uint8_t* output,
                                     const segments& segs,
                                     const size_t max_length,
                                     cudaStream_t stream)
    {
        constexpr size_t threads = 256;
        return for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
        {
            copy_kernel<<<dim3(blocks_for(max_length, threads), n), threads, 0, stream>>>(input, output, segs, first);
        });
    }
}

#if defined(_WIN32)
#define PLUGIN_EXPORT __declspec(dllexport)
#else
#define PLUGIN_EXPORT __attribute__((visibility("default")))
#endif
