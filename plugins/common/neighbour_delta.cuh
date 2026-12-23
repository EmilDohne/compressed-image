/*
Filters that store the difference of every element to the one before it, starting over at every segment.

The backward pass is a prefix scan over the whole batch, keyed by the segment.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cub/cub.cuh>
#include <cuda/std/functional>
#include <cuda_runtime.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include "common/launch.cuh"
#include "common/segments.cuh"
#include "common/temporary_memory.cuh"


namespace plugin
{
    /// \brief An inclusive scan that starts over whenever the key changes.
    ///
    /// \param input  The elements to scan.
    /// \param output The scanned elements.
    /// \param count  The number of elements.
    /// \param key    Maps the index of an element to its key.
    /// \param op     The associative operation to combine two elements with.
    /// \param stream The stream to enqueue the work on.
    template<typename T, typename Key, typename Op>
    void inclusive_scan_by_key(
        const T* input,
        T* output,
        const size_t count,
        const Key& key,
        const Op& op,
        const cudaStream_t stream)
    {
        if (count == 0)
        {
            return;
        }

        const auto keys = thrust::make_transform_iterator(thrust::counting_iterator<size_t>(0), key);
        const auto scan = [&](void* temp, size_t& temp_bytes)
        {
            check(
                cub::DeviceScan::InclusiveScanByKey(
                    temp,
                    temp_bytes,
                    keys,
                    input,
                    output,
                    op,
                    count,
                    cuda::std::equal_to<>{},
                    stream));
        };

        // The first call only reports the size of the temporary memory.
        size_t temp_bytes = 0;
        scan(nullptr, temp_bytes);
        const temporary_memory temp(temp_bytes, stream);
        scan(temp.get(), temp_bytes);
    }

    /// \brief Maps the index of an element to the segment holding it.
    struct segment_key
    {
        segments segs;
        size_t typesize;

        __host__ __device__ size_t operator()(const size_t i) const
        {
            return segs.segment_of(i * typesize);
        }
    };


    template<typename T, typename Difference>
    __global__ void neighbour_delta_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const segments segs,
        const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t i = thread_index();
        if (i < segs.size<T>(s))
        {
            const T* input = segs.data<T>(d_input, s);
            T* output = segs.data<T>(d_output, s);
            if (i == 0)
            {
                output[i] = input[i];
            }
            else
            {
                output[i] = Difference{}(input[i], input[i - 1]);
            }
        }
    }

    template<typename T, typename Difference>
    void launch_neighbour_delta(const abi::filter_batch& batch)
    {
        for_each_slice(
            batch.segments.count,
            blocks_for(batch.segments.max_length / sizeof(T)),
            [&](const dim3& grid, const size_t first)
            {
                neighbour_delta_kernel<T, Difference>
                    <<<grid, s_threads, 0, batch.stream>>>(batch.input, batch.output, segments(batch.segments), first);
            });
    }

    /// \brief The forward pass of a filter that stores `Difference{}(element, previous element)`.
    template<typename Difference>
    [[nodiscard]] cudaError_t run_neighbour_delta(const abi::filter_batch& batch) noexcept
    {
        return guarded(
            [&]
            {
                dispatch<uint8_t, uint16_t, uint32_t, uint64_t>(
                    batch.typesize,
                    [&]<typename T>() { launch_neighbour_delta<T, Difference>(batch); });
            });
    }

    /// \brief The backward pass of run_neighbour_delta, where `Sum` undoes the difference.
    template<typename Sum>
    [[nodiscard]] cudaError_t run_neighbour_sum(const abi::filter_batch& batch) noexcept
    {
        return guarded(
            [&]
            {
                dispatch<uint8_t, uint16_t, uint32_t, uint64_t>(
                    batch.typesize,
                    [&]<typename T>()
                    {
                        inclusive_scan_by_key(
                            reinterpret_cast<const T*>(batch.input),
                            reinterpret_cast<T*>(batch.output),
                            batch.segments.span / sizeof(T),
                            segment_key{segments(batch.segments), sizeof(T)},
                            Sum{},
                            batch.stream);
                    });
            });
    }
} // namespace plugin
