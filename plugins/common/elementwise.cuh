/*
Filters that process every element independently of the others.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "common/launch.cuh"
#include "common/segments.cuh"


namespace plugin
{
    template<typename T, typename Op>
    __global__ void elementwise_kernel(
        const std::byte* __restrict__ input,
        std::byte* __restrict__ output,
        const segments segs,
        const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t i = thread_index();
        if (i < segs.size<T>(s))
        {
            segs.data<T>(output, s)[i] = Op{}(segs.data<T>(input, s)[i]);
        }
    }

    template<typename T, typename Op>
    void launch_elementwise(const abi::filter_batch& batch)
    {
        for_each_slice(
            batch.segments.count,
            blocks_for(batch.segments.max_length / sizeof(T)),
            [&](const dim3& grid, const size_t first)
            {
                elementwise_kernel<T, Op>
                    <<<grid, s_threads, 0, batch.stream>>>(batch.input, batch.output, segments(batch.segments), first);
            });
    }

    /// \brief The entry point of a filter that applies `Op` to every element.
    ///
    /// \tparam Op    A function object that maps an element of any of the `Types` to one of the same type.
    /// \tparam Types The unsigned integer types of the supported element sizes.
    template<typename Op, typename... Types>
    [[nodiscard]] cudaError_t run_elementwise(const abi::filter_batch& batch) noexcept
    {
        return guarded(
            [&] { dispatch<Types...>(batch.typesize, [&]<typename T>() { launch_elementwise<T, Op>(batch); }); });
    }
} // namespace plugin
