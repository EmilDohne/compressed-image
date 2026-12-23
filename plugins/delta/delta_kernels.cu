/*
The `delta` filter: the difference to the element on the left, wrapping around on overflow. The first element of a
segment is stored as it is and rows are not taken into account.
*/

#include <cuda_runtime.h>

#include "common/neighbour_delta.cuh"


namespace
{
    struct subtract
    {
        template<typename T>
        __device__ __forceinline__ T operator()(const T value, const T previous) const
        {
            return static_cast<T>(value - previous);
        }
    };

    struct add
    {
        template<typename T>
        __host__ __device__ __forceinline__ T operator()(const T a, const T b) const
        {
            return static_cast<T>(a + b);
        }
    };
} // namespace


extern "C"
{
    PLUGIN_EXPORT cudaError_t run_delta_forward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_neighbour_delta<subtract>(batch);
    }

    PLUGIN_EXPORT cudaError_t run_delta_backward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_neighbour_sum<add>(batch);
    }
}
