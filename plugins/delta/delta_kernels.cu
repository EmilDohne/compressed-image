#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cuda/std/functional>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cstdint>

#include "common/segments.cuh"

// ##########################################################################
// Regular Delta Kernels (Typed Subtraction / Addition)
// ##########################################################################
//
// Flat 1D horizontal delta (residual against the left neighbour), restarting at every segment (chunk). This is
// the proven default. `row_stride` is accepted only for ABI parity with the other filters and is ignored here.
//
// Residuals are plain two's complement; follow with the zigzag or signmag filter to fold the sign away.

namespace
{
    template <typename T>
    __global__ void delta_forward_kernel(const uint8_t* __restrict__ d_input,
                                         uint8_t* __restrict__ d_output,
                                         const plugin::segments segs,
                                         const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid < segs.bytes(s) / sizeof(T))
        {
            const T* input = reinterpret_cast<const T*>(d_input + segs.offset(s));
            T* output = reinterpret_cast<T*>(d_output + segs.offset(s));
            if (tid == 0)
            {
                output[tid] = input[tid];
            }
            else
            {
                output[tid] = static_cast<T>(input[tid] - input[tid - 1]);
            }
        }
    }

    // The backward pass is an inclusive prefix sum (mod 2^bits) per segment, done by cub's single-pass
    // decoupled-lookback device scan (keyed by segment when there are several); the former single-block loop
    // serialized the whole buffer on one SM.
    template <typename T>
    struct add_wrap
    {
        __host__ __device__ T operator()(T a, T b) const
        {
            return static_cast<T>(a + b);
        }
    };

    /// Scan key of element i: the segment holding it. Padding between segments joins the segment before it and is
    /// scanned (harmlessly) after that segment's last element.
    struct segment_key
    {
        plugin::segments segs;
        size_t type_size;

        __host__ __device__ size_t operator()(const size_t i) const
        {
            return segs.segment_of(i * type_size);
        }
    };

    template <typename T>
    cudaError_t launch_delta_forward(const uint8_t* d_input,
                                     uint8_t* d_output,
                                     const plugin::segments& segs,
                                     size_t max_length,
                                     cudaStream_t stream)
    {
        constexpr size_t threads = 256;
        const unsigned int blocks = plugin::blocks_for(max_length / sizeof(T), threads);
        return plugin::for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
        {
            delta_forward_kernel<T><<<dim3(blocks, n), threads, 0, stream>>>(d_input, d_output, segs, first);
        });
    }

    template <typename T>
    cudaError_t launch_delta_backward(const uint8_t* d_input,
                                      uint8_t* d_output,
                                      const plugin::segments& segs,
                                      size_t span,
                                      cudaStream_t stream)
    {
        const auto* in = reinterpret_cast<const T*>(d_input);
        auto* out = reinterpret_cast<T*>(d_output);
        const size_t num_elements = span / sizeof(T);
        if (num_elements == 0)
        {
            return cudaSuccess;
        }
        const auto keys = thrust::make_transform_iterator(
            thrust::counting_iterator<size_t>(0), segment_key{segs, sizeof(T)});
        const auto scan = [&](void* temp, size_t& temp_bytes)
        {
            if (segs.offsets == nullptr)
            {
                return cub::DeviceScan::InclusiveScan(temp, temp_bytes, in, out, add_wrap<T>{}, num_elements, stream);
            }
            return cub::DeviceScan::InclusiveScanByKey(
                temp, temp_bytes, keys, in, out, add_wrap<T>{}, num_elements, cuda::std::equal_to<>{}, stream);
        };

        size_t temp_bytes = 0;
        cudaError_t err = scan(nullptr, temp_bytes);
        if (err != cudaSuccess)
        {
            return err;
        }
        void* temp = nullptr;
        err = cudaMallocAsync(&temp, temp_bytes, stream);
        if (err != cudaSuccess)
        {
            return err;
        }
        err = scan(temp, temp_bytes);
        const cudaError_t free_err = cudaFreeAsync(temp, stream);
        if (err != cudaSuccess)
        {
            return err;
        }
        return free_err;
    }

    cudaError_t run_delta(const uint8_t* d_input,
                          uint8_t* d_output,
                          const plugin::segments& segs,
                          size_t max_length,
                          size_t span,
                          size_t type_size,
                          bool forward,
                          cudaStream_t stream)
    {
        if (forward)
        {
            switch (type_size)
            {
            case 1: return launch_delta_forward<uint8_t>(d_input, d_output, segs, max_length, stream);
            case 2: return launch_delta_forward<uint16_t>(d_input, d_output, segs, max_length, stream);
            case 4: return launch_delta_forward<uint32_t>(d_input, d_output, segs, max_length, stream);
            case 8: return launch_delta_forward<uint64_t>(d_input, d_output, segs, max_length, stream);
            default: return cudaErrorInvalidValue;
            }
        }
        switch (type_size)
        {
        case 1: return launch_delta_backward<uint8_t>(d_input, d_output, segs, span, stream);
        case 2: return launch_delta_backward<uint16_t>(d_input, d_output, segs, span, stream);
        case 4: return launch_delta_backward<uint32_t>(d_input, d_output, segs, span, stream);
        case 8: return launch_delta_backward<uint64_t>(d_input, d_output, segs, span, stream);
        default: return cudaErrorInvalidValue;
        }
    }

    cudaError_t run_delta_chunk(const uint8_t* d_input,
                                uint8_t* d_output,
                                size_t length_bytes,
                                size_t type_size,
                                bool forward,
                                cudaStream_t stream)
    {
        if (length_bytes == 0 || type_size == 0)
        {
            return cudaErrorInvalidValue;
        }
        return run_delta(d_input, d_output, plugin::segments{nullptr, nullptr, 1, length_bytes}, length_bytes,
                         length_bytes, type_size, forward, stream);
    }
}

// ##########################################################################
// C-/C++-API exports
// ##########################################################################

extern "C" {

PLUGIN_EXPORT cudaError_t run_delta_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    (void)row_stride; // accepted for ABI parity; this 1D filter does not use it.
    return run_delta_chunk(d_input, d_output, length_bytes, type_size, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_delta_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    (void)row_stride;
    return run_delta_chunk(d_input, d_output, length_bytes, type_size, /*forward=*/false, stream);
}

/// Every segment of a batch buffer in one launch (see plugin::segments); `span` = end of the last segment.
PLUGIN_EXPORT cudaError_t run_delta_forward_segments(
    const uint8_t* d_input,
    uint8_t* d_output,
    const size_t* d_offsets,
    const size_t* d_lengths,
    size_t count,
    size_t max_length,
    size_t span,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    (void)row_stride;
    return run_delta(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, span, type_size,
                     /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_delta_backward_segments(
    const uint8_t* d_input,
    uint8_t* d_output,
    const size_t* d_offsets,
    const size_t* d_lengths,
    size_t count,
    size_t max_length,
    size_t span,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    (void)row_stride;
    return run_delta(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, span, type_size,
                     /*forward=*/false, stream);
}

} // extern "C"
