/*
The `q255` and `q65535` filters: floating point values that hold integer levels to these integers (see
common/quant.cuh), for elements of 2 and 4 bytes. The maps are their own inverse.
*/

#include <cstdint>
#include <cuda_runtime.h>

#include "common/elementwise.cuh"
#include "common/quant.cuh"


extern "C"
{
    PLUGIN_EXPORT cudaError_t run_q255_forward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_elementwise<plugin::quant::exchange<255>, uint16_t, uint32_t>(batch);
    }

    PLUGIN_EXPORT cudaError_t run_q255_backward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_elementwise<plugin::quant::exchange<255>, uint16_t, uint32_t>(batch);
    }

    PLUGIN_EXPORT cudaError_t run_q65535_forward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_elementwise<plugin::quant::exchange<65535>, uint16_t, uint32_t>(batch);
    }

    PLUGIN_EXPORT cudaError_t run_q65535_backward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_elementwise<plugin::quant::exchange<65535>, uint16_t, uint32_t>(batch);
    }
}
