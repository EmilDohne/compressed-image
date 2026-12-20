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
//
// med2 (run_med2_*) is the same predictor over the four phases of a 2x2 pattern (a camera's Bayer mosaic): W = x-2,
// N = y-2, NW = (y-2, x-2), i.e. each phase is a plane of its own with the borders above, decoded by the same
// wavefront (one warp per strip of a plane, the element loads strided by 2).
//
// run_med_select_forward_segments picks, per segment, between med, no prediction and med2 and runs it (see
// choose_kernel).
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

    /// Prediction for element i at (row, col) of a buffer `width` wide, over the Stride x Stride phase planes.
    template <typename T, uint32_t Stride>
    __device__ __forceinline__ T predict_at(const T* input, size_t i, size_t row, size_t col, size_t width)
    {
        const size_t plane_row = row / Stride;
        const size_t plane_col = col / Stride;
        const T w = plane_col > 0 ? input[i - Stride] : static_cast<T>(0);
        const T n = plane_row > 0 ? input[i - Stride * width] : static_cast<T>(0);
        const T nw = (plane_row > 0 && plane_col > 0) ? input[i - Stride * width - Stride] : static_cast<T>(0);
        return predict(plane_row, plane_col, w, n, nw);
    }

    template <typename T, uint32_t Stride>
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
            output[i] = static_cast<T>(input[i] - predict_at<T, Stride>(input, i, i / width, i % width, width));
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

    /// One warp per strip of a phase plane: `strips` per plane, Stride * Stride planes.
    template <typename T, uint32_t Stride>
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
        const size_t warp = static_cast<size_t>(blockIdx.x) * s_warps_per_block + threadIdx.x / 32;
        if (warp >= strips * Stride * Stride || num_elements == 0)
        {
            return; // whole warps leave together, the shuffles below stay converged
        }
        const size_t strip = warp % strips;
        const size_t plane = warp / strips;
        const size_t plane_y = plane / Stride;
        const size_t plane_x = plane % Stride;
        const T* input = reinterpret_cast<const T*>(d_input + segs.offset(s));
        T* output = reinterpret_cast<T*>(d_output + segs.offset(s));

        // The plane: element (row, col) sits at (row * Stride + plane_y, col * Stride + plane_x) of the segment.
        const size_t full_rows = (num_elements + width - 1) / width;
        const size_t full_last_row = num_elements - (full_rows - 1) * width;
        const size_t plane_width = width > plane_x ? (width - plane_x + Stride - 1) / Stride : 0;
        const size_t rows = full_rows > plane_y ? (full_rows - plane_y + Stride - 1) / Stride : 0;
        if (rows == 0)
        {
            return;
        }
        // The plane's last row is the segment's (possibly partial) last row, or a full one.
        const size_t last_row = (rows - 1) * Stride + plane_y + 1 == full_rows
                                    ? (full_last_row > plane_x ? (full_last_row - plane_x + Stride - 1) / Stride : 0)
                                    : plane_width;
        const T* plane_input = input + plane_y * width + plane_x;
        T* plane_output = output + plane_y * width + plane_x;

        const uint32_t lane = threadIdx.x % 32;
        const size_t first_col = strip * s_strip + lane * s_lane_columns;
        // This lane's columns inside a full row and inside the last (possibly partial) row.
        const uint32_t cols = first_col < plane_width ? static_cast<uint32_t>(plane_width - first_col < s_lane_columns ? plane_width - first_col : s_lane_columns) : 0;
        const uint32_t last_cols = first_col < last_row ? static_cast<uint32_t>(last_row - first_col < cols ? last_row - first_col : cols) : 0;
        // Column first_col starts a strip (predicts from N) only for lane 0; the row start is aligned for vectors when
        // the width is a multiple of the lane's four columns (segments are 256-byte aligned). med2 loads strided.
        const bool strip_first = lane == 0;
        const bool aligned = Stride == 1 && !cuda::std::is_void_v<vector> && width % s_lane_columns == 0;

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
            const T* src = plane_input + row * Stride * width + first_col * Stride;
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
                    dst[j] = src[j * Stride];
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
                    T* dst = plane_output + row * Stride * width + first_col * Stride;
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
                                dst[j * Stride] = values[j];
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

    template <typename T, uint32_t Stride>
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
                med_forward_kernel<T, Stride><<<dim3(blocks, n), threads, 0, stream>>>(d_input, d_output, segs, width, first);
            });
        }
        // Every segment has the same width, so the same strips; a row count per segment is derived in the kernel.
        const size_t strips = ((width + Stride - 1) / Stride + s_strip - 1) / s_strip;
        const unsigned int blocks = plugin::blocks_for(strips * Stride * Stride, s_warps_per_block);
        return plugin::for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
        {
            med_backward_kernel<T, Stride><<<dim3(blocks, n), s_warps_per_block * 32, 0, stream>>>(
                d_input, d_output, segs, width, strips, first);
        });
    }

    template <uint32_t Stride>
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
        case 1: return launch_med<uint8_t, Stride>(d_input, d_output, segs, max_length, row_stride, forward, stream);
        case 2: return launch_med<uint16_t, Stride>(d_input, d_output, segs, max_length, row_stride, forward, stream);
        case 4: return launch_med<uint32_t, Stride>(d_input, d_output, segs, max_length, row_stride, forward, stream);
        case 8: return launch_med<uint64_t, Stride>(d_input, d_output, segs, max_length, row_stride, forward, stream);
        default: return cudaErrorInvalidValue;
        }
    }

    template <uint32_t Stride>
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
        return run_med<Stride>(d_input, d_output, plugin::segments{nullptr, nullptr, 1, length_bytes}, length_bytes, type_size,
                       row_stride, forward, stream);
    }
    // ##########################################################################
    // Per-segment predictor choice
    //
    // Every 16th row from row 2 on is sampled (whole rows, groups of 8 adjacent elements). For each candidate the cost
    // of a group is the bit length of the OR of its 8 folded residuals - the bit planes planepack stores for it - and
    // a segment's cost is the sum over its sampled groups:
    //
    //   med   residual of med (zigzag-folded)
    //   none  the value itself (the pipeline drops med and the sign fold)
    //   med2  residual of med over the 2x2 phases (zigzag-folded)
    //
    // An alternative replaces med only if it is estimated at least 1/32 cheaper (ties, segments of fewer than 3 rows
    // and segments without samples keep med). The chosen mode goes to `modes`, and the segment's length (or 0 for no
    // prediction) to `fold_lengths`, so the host runs the sign fold over the predicted segments without knowing the
    // choice. The forward pass of the chosen predictor then runs in the same call (one launch for med and med2;
    // segments without prediction are left alone).
    // ##########################################################################

    constexpr size_t s_select_row_step = 16;
    constexpr size_t s_select_first_row = 2;
    constexpr size_t s_select_group = 8;

    template <typename T>
    __device__ __forceinline__ T fold(const T r)
    {
        using S = cuda::std::make_signed_t<T>;
        const S v = static_cast<S>(r);
        return static_cast<T>(static_cast<T>(static_cast<T>(r) << 1) ^ static_cast<T>(v >> (sizeof(T) * 8 - 1)));
    }

    template <typename T>
    __device__ __forceinline__ unsigned int bit_length(const T v)
    {
        if constexpr (sizeof(T) == 8)
        {
            return 64u - static_cast<unsigned int>(__clzll(static_cast<long long>(v)));
        }
        else
        {
            return 32u - static_cast<unsigned int>(__clz(static_cast<int>(static_cast<uint32_t>(v))));
        }
    }

    __device__ __forceinline__ size_t select_samples(const size_t rows)
    {
        return rows > s_select_first_row ? (rows - s_select_first_row + s_select_row_step - 1) / s_select_row_step : 0;
    }

    template <typename T>
    __global__ void estimate_kernel(const uint8_t* __restrict__ d_input,
                                    const plugin::segments segs,
                                    const size_t width,
                                    unsigned long long* __restrict__ sums,
                                    const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t num_elements = segs.bytes(s) / sizeof(T);
        const size_t groups_per_row = (width + s_select_group - 1) / s_select_group;
        const size_t items = select_samples(num_elements / width) * groups_per_row;
        const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        cuda::std::array<unsigned long long, 3> local{};
        if (t < items)
        {
            const T* input = reinterpret_cast<const T*>(d_input + segs.offset(s));
            const size_t row = s_select_first_row + (t / groups_per_row) * s_select_row_step;
            const size_t col0 = (t % groups_per_row) * s_select_group;
            const size_t cols = width - col0 < s_select_group ? width - col0 : s_select_group;
            cuda::std::array<T, 3> ors{};
            for (size_t c = col0; c < col0 + cols; ++c)
            {
                const size_t i = row * width + c;
                const T value = input[i];
                ors[0] |= fold(static_cast<T>(value - predict_at<T, 1>(input, i, row, c, width)));
                ors[1] |= value;
                ors[2] |= fold(static_cast<T>(value - predict_at<T, 2>(input, i, row, c, width)));
            }
            for (int k = 0; k < 3; ++k)
            {
                local[k] = bit_length(ors[k]);
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            unsigned long long v = local[k];
            for (int offset = 16; offset > 0; offset /= 2)
            {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if ((threadIdx.x & 31) == 0 && v != 0)
            {
                atomicAdd(&sums[s * 3 + static_cast<size_t>(k)], v);
            }
        }
    }

    __global__ void choose_kernel(const unsigned long long* __restrict__ sums,
                                  const plugin::segments segs,
                                  int8_t* __restrict__ modes,
                                  size_t* __restrict__ fold_lengths)
    {
        const size_t s = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (s >= segs.count)
        {
            return;
        }
        const unsigned long long med = sums[s * 3];
        const unsigned long long none = sums[s * 3 + 1];
        const unsigned long long med2 = sums[s * 3 + 2];
        int8_t mode = 0;
        unsigned long long best = med;
        if (none + none / 32 < best)
        {
            mode = 1;
            best = none + none / 32;
        }
        if (med2 + med2 / 32 < best)
        {
            mode = 2;
        }
        const size_t length = segs.bytes(s);
        modes[s] = mode;
        fold_lengths[s] = mode != 1 ? length : 0;
    }

    /// med_forward_kernel with each segment's chosen stride (med: 1, med2: 2); segments without prediction return.
    template <typename T>
    __global__ void chosen_forward_kernel(const uint8_t* __restrict__ d_input,
                                          uint8_t* __restrict__ d_output,
                                          const plugin::segments segs,
                                          const int8_t* __restrict__ modes,
                                          const size_t width,
                                          const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const int8_t mode = modes[s];
        const size_t num_elements = segs.bytes(s) / sizeof(T);
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (mode == 1 || i >= num_elements)
        {
            return;
        }
        const T* input = reinterpret_cast<const T*>(d_input + segs.offset(s));
        T* output = reinterpret_cast<T*>(d_output + segs.offset(s));
        const size_t row = i / width;
        const size_t col = i % width;
        const T prediction = mode == 2 ? predict_at<T, 2>(input, i, row, col, width)
                                       : predict_at<T, 1>(input, i, row, col, width);
        output[i] = static_cast<T>(input[i] - prediction);
    }

    template <typename T>
    cudaError_t launch_select(const uint8_t* d_input,
                              uint8_t* d_output,
                              const plugin::segments& segs,
                              const size_t max_length,
                              const size_t width,
                              unsigned long long* sums,
                              int8_t* modes,
                              size_t* fold_lengths,
                              cudaStream_t stream)
    {
        if (const cudaError_t err = cudaMemsetAsync(sums, 0, segs.count * 3 * sizeof(unsigned long long), stream);
            err != cudaSuccess)
        {
            return err;
        }
        constexpr size_t threads = 256;
        const size_t max_rows = max_length / sizeof(T) / width;
        const size_t max_samples = max_rows > s_select_first_row
                                       ? (max_rows - s_select_first_row + s_select_row_step - 1) / s_select_row_step
                                       : 0;
        const unsigned int blocks = plugin::blocks_for(max_samples * ((width + s_select_group - 1) / s_select_group),
                                                       threads);
        if (const cudaError_t err = plugin::for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
            {
                estimate_kernel<T><<<dim3(blocks, n), threads, 0, stream>>>(d_input, segs, width, sums, first);
            });
            err != cudaSuccess)
        {
            return err;
        }
        choose_kernel<<<plugin::blocks_for(segs.count, threads), threads, 0, stream>>>(sums, segs, modes, fold_lengths);
        if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess)
        {
            return err;
        }
        const unsigned int forward_blocks = plugin::blocks_for(max_length / sizeof(T), threads);
        return plugin::for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
        {
            chosen_forward_kernel<T><<<dim3(forward_blocks, n), threads, 0, stream>>>(d_input, d_output, segs, modes,
                                                                                       width, first);
        });
    }

    cudaError_t run_select(const uint8_t* d_input,
                           uint8_t* d_output,
                           const plugin::segments& segs,
                           const size_t max_length,
                           const size_t type_size,
                           const size_t width,
                           unsigned long long* sums,
                           int8_t* modes,
                           size_t* fold_lengths,
                           cudaStream_t stream)
    {
        if (width == 0 || segs.count == 0)
        {
            return cudaErrorInvalidValue;
        }
        switch (type_size)
        {
        case 1: return launch_select<uint8_t>(d_input, d_output, segs, max_length, width, sums, modes, fold_lengths, stream);
        case 2: return launch_select<uint16_t>(d_input, d_output, segs, max_length, width, sums, modes, fold_lengths, stream);
        case 4: return launch_select<uint32_t>(d_input, d_output, segs, max_length, width, sums, modes, fold_lengths, stream);
        case 8: return launch_select<uint64_t>(d_input, d_output, segs, max_length, width, sums, modes, fold_lengths, stream);
        default: return cudaErrorInvalidValue;
        }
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
    return run_med_chunk<1>(d_input, d_output, length_bytes, type_size, row_stride, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_med_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    return run_med_chunk<1>(d_input, d_output, length_bytes, type_size, row_stride, /*forward=*/false, stream);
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
    return run_med<1>(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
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
    return run_med<1>(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                       row_stride, /*forward=*/false, stream);
}

PLUGIN_EXPORT cudaError_t run_med2_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    return run_med_chunk<2>(d_input, d_output, length_bytes, type_size, row_stride, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_med2_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    return run_med_chunk<2>(d_input, d_output, length_bytes, type_size, row_stride, /*forward=*/false, stream);
}

/// Every segment of a batch buffer in one launch (see plugin::segments); all segments share `row_stride`.
PLUGIN_EXPORT cudaError_t run_med2_forward_segments(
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
    return run_med<2>(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                       row_stride, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_med2_backward_segments(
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
    return run_med<2>(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                       row_stride, /*forward=*/false, stream);
}

/// The predictor of every segment and its forward pass (see choose_kernel): `sums` is scratch of 3 * count, `modes`
/// gets count entries (0 med, 1 none, 2 med2), `fold_lengths` count (the length of a predicted segment, else 0).
/// Segments without prediction are not written to `d_output`.
PLUGIN_EXPORT cudaError_t run_med_select_forward_segments(
    const uint8_t* d_input,
    uint8_t* d_output,
    const size_t* d_offsets,
    const size_t* d_lengths,
    size_t count,
    size_t max_length,
    size_t type_size,
    size_t row_stride,
    unsigned long long* d_sums,
    int8_t* d_modes,
    size_t* d_fold_lengths,
    cudaStream_t stream)
{
    return run_select(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                      row_stride, d_sums, d_modes, d_fold_lengths, stream);
}

} // extern "C"
