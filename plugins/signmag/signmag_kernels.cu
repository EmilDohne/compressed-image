/*
The `signmag` filter: signed differences to unsigned integers (see common/sign_fold.cuh).
*/

#include <cstdint>
#include <cuda_runtime.h>

#include "common/elementwise.cuh"
#include "common/sign_fold.cuh"


extern "C"
{
    PLUGIN_EXPORT cudaError_t run_signmag_forward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_elementwise<plugin::signmag::fold, uint8_t, uint16_t, uint32_t, uint64_t>(batch);
    }

    PLUGIN_EXPORT cudaError_t run_signmag_backward(const plugin::abi::filter_batch& batch)
    {
        return plugin::run_elementwise<plugin::signmag::unfold, uint8_t, uint16_t, uint32_t, uint64_t>(batch);
    }
}
