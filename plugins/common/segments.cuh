/*
The segments of a batch buffer in device code.

A batch buffer holds many chunks at ascending offsets that are aligned to 256 bytes. A filter treats each of them, a
segment, exactly like a buffer of its own, which is what the compressed format records. The filters therefore process
all segments in one launch: a kernel takes the segment from blockIdx.y and the position in it from blockIdx.x.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "common/launch.cuh"


namespace plugin
{
    /// \brief The device view of abi::device_segments.
    struct segments
    {
        /// The byte offset of each segment in ascending order.
        const size_t* offsets = nullptr;
        /// The length of each segment in bytes.
        const size_t* lengths = nullptr;
        size_t count = 0;

        segments() = default;

        explicit segments(const abi::device_segments& table)
            : offsets(table.offsets)
            , lengths(table.lengths)
            , count(table.count)
        {
        }

        /// \brief The first element of segment `s` in `buffer`.
        template<typename T>
        __device__ __forceinline__ const T* data(const std::byte* buffer, const size_t s) const
        {
            return reinterpret_cast<const T*>(buffer + offsets[s]);
        }

        template<typename T>
        __device__ __forceinline__ T* data(std::byte* buffer, const size_t s) const
        {
            return reinterpret_cast<T*>(buffer + offsets[s]);
        }

        /// \brief The number of elements of segment `s`.
        template<typename T>
        __device__ __forceinline__ size_t size(const size_t s) const
        {
            return lengths[s] / sizeof(T);
        }

        /// \brief The segment holding the byte `position`. The padding after a segment belongs to that segment.
        __host__ __device__ __forceinline__ size_t segment_of(const size_t position) const
        {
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


    template<typename T>
    __global__ void copy_kernel(
        const std::byte* __restrict__ input,
        std::byte* __restrict__ output,
        const segments segs,
        const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t i = thread_index();
        if (i < segs.size<T>(s))
        {
            segs.data<T>(output, s)[i] = segs.data<T>(input, s)[i];
        }
    }

    /// \brief Copy every segment, for a filter that does not change them.
    inline void copy_segments(const abi::filter_batch& batch)
    {
        for_each_slice(
            batch.segments.count,
            blocks_for(batch.segments.max_length),
            [&](const dim3& grid, const size_t first)
            {
                copy_kernel<uint8_t>
                    <<<grid, s_threads, 0, batch.stream>>>(batch.input, batch.output, segments(batch.segments), first);
            });
    }
} // namespace plugin
