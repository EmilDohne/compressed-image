#include <cuda_runtime.h>
#include <cuda/std/array>
#include <cstdint>

// ##########################################################################
// med Kernels (compressed_med_plugin)
//
// 2D median edge detector (MED / LOCO-I, the JPEG-LS predictor) over a chunk of scanlines, row_stride elements
// wide: with W = left, N = above, NW = above-left the prediction is
//
//     NW >= max(W, N)  ->  min(W, N)      (edge)
//     NW <= min(W, N)  ->  max(W, N)      (edge)
//     otherwise        ->  W + N - NW     (smooth: planar gradient)
//
// and the output is the wrapping residual value - prediction. Values are compared as unsigned integers, which
// is numeric order for integer data and for floats after fmap. Lossless for any bit pattern, typesize 1/2/4/8.
//
// Borders, chosen so the backward pass decodes in parallel: the chunk is cut into strips of s_strip columns. The
// first row predicts from W, the first column of every strip from N (row 0 of it is stored as is). Strips
// therefore only depend on themselves, and inside a strip the backward pass is a warp wavefront: lane l owns
// s_lane_columns adjacent columns and decodes row t - l at step t, taking W / NW from lane l - 1 by shuffle and
// N from its own registers.
//
// row_stride == 0 (unknown width) passes the data through unchanged.
// ##########################################################################

namespace
{
    constexpr uint32_t s_lane_columns = 4;
    constexpr uint32_t s_strip = 32 * s_lane_columns;
    constexpr uint32_t s_warps_per_block = 4;
    constexpr uint32_t s_prefetch = 8;

    template <typename T>
    __device__ __forceinline__ T med_predict(T w, T n, T nw)
    {
        const T lo = w < n ? w : n;
        const T hi = w < n ? n : w;
        if (nw >= hi)
        {
            return lo;
        }
        if (nw <= lo)
        {
            return hi;
        }
        return static_cast<T>(w + n - nw);
    }

    /// Prediction for (row, col) given its neighbours; the neighbours are only read where the rule uses them.
    template <typename T>
    __device__ __forceinline__ T predict(size_t row, size_t col, T w, T n, T nw)
    {
        const bool strip_first = col % s_strip == 0;
        if (row == 0)
        {
            return strip_first ? static_cast<T>(0) : w;
        }
        if (strip_first)
        {
            return n;
        }
        return med_predict(w, n, nw);
    }

    // ##########################################################################
    // Kernels
    // ##########################################################################

    template <typename T>
    __global__ void med_forward_kernel(const T* __restrict__ input,
                                       T* __restrict__ output,
                                       size_t num_elements,
                                       size_t width)
    {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < num_elements)
        {
            const size_t row = i / width;
            const size_t col = i % width;
            const T w = col > 0 ? input[i - 1] : static_cast<T>(0);
            const T n = row > 0 ? input[i - width] : static_cast<T>(0);
            const T nw = (row > 0 && col > 0) ? input[i - width - 1] : static_cast<T>(0);
            output[i] = static_cast<T>(input[i] - predict(row, col, w, n, nw));
        }
    }

    template <typename T>
    __global__ void med_backward_kernel(const T* __restrict__ input,
                                        T* __restrict__ output,
                                        size_t num_elements,
                                        size_t width,
                                        size_t strips)
    {
        const size_t strip = static_cast<size_t>(blockIdx.x) * s_warps_per_block + threadIdx.x / 32;
        if (strip >= strips)
        {
            return; // whole warps leave together, the shuffles below stay converged
        }

        const uint32_t lane = threadIdx.x % 32;
        const size_t first_col = strip * s_strip + lane * s_lane_columns;
        const size_t rows = (num_elements + width - 1) / width;

        const size_t steps = rows + 31;

        // Residuals are loaded s_prefetch steps ahead: the wavefront is a chain of dependent steps, so a load
        // issued in its own step would put a full memory latency on every one of them.
        using lane_values = cuda::std::array<T, s_lane_columns>;
        const auto load_row = [&](size_t step, lane_values& dst)
        {
            if (step < lane || step - lane >= rows)
            {
                return;
            }
            const size_t row = step - lane;
            for (uint32_t j = 0; j < s_lane_columns; ++j)
            {
                const size_t index = row * width + first_col + j;
                if (first_col + j < width && index < num_elements)
                {
                    dst[j] = input[index];
                }
            }
        };

        cuda::std::array<lane_values, s_prefetch> ring{};
#pragma unroll
        for (uint32_t d = 0; d < s_prefetch; ++d)
        {
            load_row(d, ring[d]);
        }

        lane_values up{};
        T up_left = 0;   // (row - 1, first_col - 1)
        T published = 0; // last column of the row this lane decoded in the previous step

        for (size_t base = 0; base < steps; base += s_prefetch)
        {
#pragma unroll
            for (uint32_t d = 0; d < s_prefetch; ++d)
            {
                const size_t step = base + d;
                if (step >= steps)
                {
                    break; // uniform across the warp
                }

                // lane - 1 decoded row (step - 1) - (lane - 1) = this lane's row in the previous step
                const T from_left = __shfl_up_sync(0xffffffffu, published, 1);
                if (step >= lane && step - lane < rows)
                {
                    const size_t row = step - lane;
                    T w = from_left;
                    T nw = up_left;
                    for (uint32_t j = 0; j < s_lane_columns; ++j)
                    {
                        const size_t col = first_col + j;
                        const size_t index = row * width + col;
                        if (col >= width || index >= num_elements)
                        {
                            break;
                        }
                        const T value = static_cast<T>(ring[d][j] + predict(row, col, w, up[j], nw));
                        output[index] = value;
                        nw = up[j];
                        up[j] = value;
                        w = value;
                    }
                    published = w;
                    up_left = from_left;
                }
                load_row(step + s_prefetch, ring[d]);
            }
        }
    }

    // ##########################################################################
    // Launch
    // ##########################################################################

    template <typename T>
    cudaError_t launch_med(const uint8_t* d_input,
                           uint8_t* d_output,
                           size_t num_elements,
                           size_t width,
                           bool forward,
                           cudaStream_t stream)
    {
        const auto* input = reinterpret_cast<const T*>(d_input);
        auto* output = reinterpret_cast<T*>(d_output);

        if (forward)
        {
            constexpr int threads = 256;
            const size_t blocks = (num_elements + threads - 1) / threads;
            med_forward_kernel<T><<<blocks, threads, 0, stream>>>(input, output, num_elements, width);
        }
        else
        {
            const size_t strips = (width + s_strip - 1) / s_strip;
            const size_t blocks = (strips + s_warps_per_block - 1) / s_warps_per_block;
            med_backward_kernel<T><<<blocks, s_warps_per_block * 32, 0, stream>>>(
                input, output, num_elements, width, strips);
        }
        return cudaGetLastError();
    }

    cudaError_t run_med(const uint8_t* d_input,
                        uint8_t* d_output,
                        size_t length_bytes,
                        size_t type_size,
                        size_t row_stride,
                        bool forward,
                        cudaStream_t stream)
    {
        if (length_bytes == 0 || type_size == 0 || length_bytes % type_size != 0)
        {
            return cudaErrorInvalidValue;
        }
        if (row_stride == 0)
        {
            return cudaMemcpyAsync(d_output, d_input, length_bytes, cudaMemcpyDeviceToDevice, stream);
        }

        const size_t num_elements = length_bytes / type_size;
        switch (type_size)
        {
        case 1: return launch_med<uint8_t>(d_input, d_output, num_elements, row_stride, forward, stream);
        case 2: return launch_med<uint16_t>(d_input, d_output, num_elements, row_stride, forward, stream);
        case 4: return launch_med<uint32_t>(d_input, d_output, num_elements, row_stride, forward, stream);
        case 8: return launch_med<uint64_t>(d_input, d_output, num_elements, row_stride, forward, stream);
        default: return cudaErrorInvalidValue;
        }
    }
}

// ##########################################################################
// C-/C++-API exports
// ##########################################################################

#if defined(_WIN32)
#define PLUGIN_EXPORT __declspec(dllexport)
#else
#define PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

PLUGIN_EXPORT cudaError_t run_med_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    return run_med(d_input, d_output, length_bytes, type_size, row_stride, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_med_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    return run_med(d_input, d_output, length_bytes, type_size, row_stride, /*forward=*/false, stream);
}

} // extern "C"
