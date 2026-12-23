/*
The `fmap` filter: floating point values to integers of the same order (see common/fmap.cuh), for elements of 2, 4 and 8
bytes.
*/

#include <cstdint>
#include <cuda_runtime.h>

#include "common/elementwise.cuh"
#include "common/fmap.cuh"


extern "C"
{
    PLUGIN_EXPORT cudaError_t run_fmap_forward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_elementwise<plugin::fmap::to_ordered, uint16_t, uint32_t, uint64_t>(batch);
    }

    PLUGIN_EXPORT cudaError_t run_fmap_backward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_elementwise<plugin::fmap::from_ordered, uint16_t, uint32_t, uint64_t>(batch);
    }
}
