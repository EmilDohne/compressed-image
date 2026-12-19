#include <cuda_runtime.h>
#include <cuda/std/array>
#include <cuda/std/type_traits>
#include <cstdint>

#include "common/segments.cuh"

// ##########################################################################
// med Kernels (compressed_med_plugin)
//
// 2D median edge detector (MED / LOCO-I, the JPEG-LS predictor) over each segment (chunk) of scanlines,
// row_stride elements wide: with W = left, N = above, NW = above-left the prediction is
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
    __global__ void med_forward_kernel(const uint8_t* __restrict__ d_input,
                                       uint8_t* __restrict__ d_output,
                                       const plugin::segments segs,
                                       const size_t width,
                                       const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t num_elements = segs.bytes(s) / sizeof(T);
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < num_elements)
        {
            const T* input = reinterpret_cast<const T*>(d_input + segs.offset(s));
            T* output = reinterpret_cast<T*>(d_output + segs.offset(s));
            const size_t row = i / width;
            const size_t col = i % width;
            const T w = col > 0 ? input[i - 1] : static_cast<T>(0);
            const T n = row > 0 ? input[i - width] : static_cast<T>(0);
            const T nw = (row > 0 && col > 0) ? input[i - width - 1] : static_cast<T>(0);
            output[i] = static_cast<T>(input[i] - predict(row, col, w, n, nw));
        }
    }

    /// Four adjacent elements of a lane in one aligned load / store (s_lane_columns == 4); none for 8-byte elements.
    template <typename T>
    struct lane_vector
    {
        using type = void;
    };

    template <>
    struct lane_vector<uint8_t>
    {
        using type = uint32_t;
    };

    template <>
    struct lane_vector<uint16_t>
    {
        using type = uint2;
    };

    template <>
    struct lane_vector<uint32_t>
    {
        using type = uint4;
    };

    template <typename T>
    __global__ void med_backward_kernel(const uint8_t* __restrict__ d_input,
                                        uint8_t* __restrict__ d_output,
                                        const plugin::segments segs,
                                        const size_t width,
                                        const size_t strips,
                                        const size_t first)
    {
        using lane_values = cuda::std::array<T, s_lane_columns>;
        using vector = typename lane_vector<T>::type;
        static_assert(s_lane_columns == 4, "lane_vector holds four elements");

        const size_t s = first + blockIdx.y;
        const size_t num_elements = segs.bytes(s) / sizeof(T);
        const size_t strip = static_cast<size_t>(blockIdx.x) * s_warps_per_block + threadIdx.x / 32;
        if (strip >= strips || num_elements == 0)
        {
            return; // whole warps leave together, the shuffles below stay converged
        }
        const T* input = reinterpret_cast<const T*>(d_input + segs.offset(s));
        T* output = reinterpret_cast<T*>(d_output + segs.offset(s));

        const uint32_t lane = threadIdx.x % 32;
        const size_t first_col = strip * s_strip + lane * s_lane_columns;
        const size_t rows = (num_elements + width - 1) / width;
        const size_t last_row = num_elements - (rows - 1) * width;
        // This lane's columns inside a full row and inside the last (possibly partial) row.
        const uint32_t cols = first_col < width ? static_cast<uint32_t>(width - first_col < s_lane_columns ? width - first_col : s_lane_columns) : 0;
        const uint32_t last_cols = first_col < last_row ? static_cast<uint32_t>(last_row - first_col < cols ? last_row - first_col : cols) : 0;
        // Column first_col starts a strip (predicts from N) only for lane 0; the row start is aligned for vectors when
        // the width is a multiple of the lane's four columns (segments are 256-byte aligned).
        const bool strip_first = lane == 0;
        const bool aligned = !cuda::std::is_void_v<vector> && width % s_lane_columns == 0;

        const size_t steps = rows + 31;

        // Residuals are loaded s_prefetch steps ahead: the wavefront is a chain of dependent steps, so a load
        // issued in its own step would put a full memory latency on every one of them.
        const auto load_row = [&](size_t step, lane_values& dst)
        {
            if (step < lane || step - lane >= rows)
            {
                return;
            }
            const size_t row = step - lane;
            const uint32_t n = row + 1 == rows ? last_cols : cols;
            const T* src = input + row * width + first_col;
            if constexpr (!cuda::std::is_void_v<vector>)
            {
                if (aligned && n == s_lane_columns)
                {
                    const vector v = *reinterpret_cast<const vector*>(src);
                    memcpy(dst.data(), &v, sizeof(v));
                    return;
                }
            }
            for (uint32_t j = 0; j < s_lane_columns; ++j)
            {
                if (j < n)
                {
                    dst[j] = src[j];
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
                    const uint32_t n = row + 1 == rows ? last_cols : cols;
                    T w = from_left;
                    T nw = up_left;
                    lane_values values{};
#pragma unroll
                    for (uint32_t j = 0; j < s_lane_columns; ++j)
                    {
                        if (j < n)
                        {
                            // predict(): row 0 from W (0 at a strip start), a strip start from N, else MED.
                            T prediction;
                            if (j == 0 && strip_first)
                            {
                                prediction = row == 0 ? static_cast<T>(0) : up[j];
                            }
                            else
                            {
                                prediction = row == 0 ? w : med_predict(w, up[j], nw);
                            }
                            const T value = static_cast<T>(ring[d][j] + prediction);
                            values[j] = value;
                            nw = up[j];
                            up[j] = value;
                            w = value;
                        }
                    }
                    T* dst = output + row * width + first_col;
                    bool stored = false;
                    if constexpr (!cuda::std::is_void_v<vector>)
                    {
                        if (aligned && n == s_lane_columns)
                        {
                            vector v;
                            memcpy(&v, values.data(), sizeof(v));
                            *reinterpret_cast<vector*>(dst) = v;
                            stored = true;
                        }
                    }
                    if (!stored)
                    {
                        for (uint32_t j = 0; j < s_lane_columns; ++j)
                        {
                            if (j < n)
                            {
                                dst[j] = values[j];
                            }
                        }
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
                           const plugin::segments& segs,
                           size_t max_length,
                           size_t width,
                           bool forward,
                           cudaStream_t stream)
    {
        if (forward)
        {
            constexpr size_t threads = 256;
            const unsigned int blocks = plugin::blocks_for(max_length / sizeof(T), threads);
            return plugin::for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
            {
                med_forward_kernel<T><<<dim3(blocks, n), threads, 0, stream>>>(d_input, d_output, segs, width, first);
            });
        }
        // Every segment has the same width, so the same strips; a row count per segment is derived in the kernel.
        const size_t strips = (width + s_strip - 1) / s_strip;
        const unsigned int blocks = plugin::blocks_for(strips, s_warps_per_block);
        return plugin::for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
        {
            med_backward_kernel<T><<<dim3(blocks, n), s_warps_per_block * 32, 0, stream>>>(
                d_input, d_output, segs, width, strips, first);
        });
    }

    cudaError_t run_med(const uint8_t* d_input,
                        uint8_t* d_output,
                        const plugin::segments& segs,
                        size_t max_length,
                        size_t type_size,
                        size_t row_stride,
                        bool forward,
                        cudaStream_t stream)
    {
        if (row_stride == 0)
        {
            return plugin::copy_segments(d_input, d_output, segs, max_length, stream);
        }
        switch (type_size)
        {
        case 1: return launch_med<uint8_t>(d_input, d_output, segs, max_length, row_stride, forward, stream);
        case 2: return launch_med<uint16_t>(d_input, d_output, segs, max_length, row_stride, forward, stream);
        case 4: return launch_med<uint32_t>(d_input, d_output, segs, max_length, row_stride, forward, stream);
        case 8: return launch_med<uint64_t>(d_input, d_output, segs, max_length, row_stride, forward, stream);
        default: return cudaErrorInvalidValue;
        }
    }

    cudaError_t run_med_chunk(const uint8_t* d_input,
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
        return run_med(d_input, d_output, plugin::segments{nullptr, nullptr, 1, length_bytes}, length_bytes, type_size,
                       row_stride, forward, stream);
    }
}

// ##########################################################################
// C-/C++-API exports
// ##########################################################################

extern "C" {

PLUGIN_EXPORT cudaError_t run_med_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    return run_med_chunk(d_input, d_output, length_bytes, type_size, row_stride, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_med_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    return run_med_chunk(d_input, d_output, length_bytes, type_size, row_stride, /*forward=*/false, stream);
}

/// Every segment of a batch buffer in one launch (see plugin::segments); all segments share `row_stride`.
PLUGIN_EXPORT cudaError_t run_med_forward_segments(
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
    (void)span;
    return run_med(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                   row_stride, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_med_backward_segments(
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
    (void)span;
    return run_med(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                   row_stride, /*forward=*/false, stream);
}

} // extern "C"
