/*
The `xordelta` filter: the bits that differ from the element on the left. The first element of a segment is stored as it
is and rows are not taken into account.
*/

#include <cuda_runtime.h>

#include "common/neighbour_delta.cuh"


namespace
{
    /// The operation is its own inverse.
    struct bitwise_xor
    {
        template<typename T>
        __host__ __device__ __forceinline__ T operator()(const T a, const T b) const
        {
            return static_cast<T>(a ^ b);
        }
    };
} // namespace


extern "C"
{
    PLUGIN_EXPORT cudaError_t run_xordelta_forward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_neighbour_delta<bitwise_xor>(batch);
    }

    PLUGIN_EXPORT cudaError_t run_xordelta_backward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_neighbour_sum<bitwise_xor>(batch);
    }
}
