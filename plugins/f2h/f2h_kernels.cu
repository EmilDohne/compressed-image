/*
The `f2h` filter: 32-bit floats that hold 16-bit floats to small integers (see common/f2h.cuh). The map is its own
inverse.
*/

#include <cstdint>
#include <cuda_runtime.h>

#include "common/elementwise.cuh"
#include "common/f2h.cuh"


extern "C"
{
    PLUGIN_EXPORT cudaError_t run_f2h_forward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_elementwise<plugin::f2h::exchange, uint32_t>(batch);
    }

    PLUGIN_EXPORT cudaError_t run_f2h_backward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_elementwise<plugin::f2h::exchange, uint32_t>(batch);
    }
}
