/*
The `med` and `med2` filters: the difference to a prediction from the elements on the left (W), above (N) and above on
the left (NW).

The prediction is that of the median edge detector of JPEG-LS:

    NW >= max(W, N)  ->  min(W, N)
    NW <= min(W, N)  ->  max(W, N)
    otherwise        ->  W + N - NW

The elements are compared as unsigned integers and the difference wraps around on overflow. `row_stride` is the width of
a row. The data is copied if it is 0.

A segment is cut into strips of s_strip columns which do not depend on each other. The first row is predicted from W and
the first column of every strip from N, where the first element of a strip is stored as it is. A strip is decoded by one
warp as a wavefront: lane l owns s_lane_columns columns and decodes the row t - l in step t. It gets W and NW from the
lane to its left and keeps N in its registers.

`med2` treats each of the four phases of a 2x2 pattern as a plane of its own, so W is two elements to the left and N two
rows above. This is the layout of the colour filter of a camera.

run_med_select_forward chooses between the two and no prediction for every segment. Every 16th row is sampled in groups
of 8 elements. The cost of a group is the bit length of the OR of its elements after the sign fold, which is the number
of bit planes that planepack stores for it. An alternative has to be at least 1/32 cheaper than `med`.
*/

#include <cstddef>
#include <cstdint>
#include <cuda/std/array>
#include <cuda/std/type_traits>
#include <cuda_runtime.h>

#include "common/launch.cuh"
#include "common/prediction.cuh"
#include "common/segments.cuh"
#include "common/sign_fold.cuh"


namespace
{
    using plugin::abi::predictor;

    /// The columns decoded by one lane of a warp.
    constexpr uint32_t s_lane_columns = 4;
    /// The columns of a strip, decoded by one warp.
    constexpr uint32_t s_strip = 32 * s_lane_columns;
    constexpr uint32_t s_warps_per_block = 4;
    /// How many steps ahead the backward pass loads the differences.
    constexpr uint32_t s_prefetch = 8;

    // ##########################################################################
    // Prediction
    // ##########################################################################

    template<typename T>
    __device__ __forceinline__ T med_predict(const T w, const T n, const T nw)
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

    /// \brief The prediction of the element (row, col) of a plane. Neighbours that do not exist are ignored.
    template<typename T>
    __device__ __forceinline__ T predict(const size_t row, const size_t col, const T w, const T n, const T nw)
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

    /// \brief The prediction of the element `i` at (row, col) of a segment with Stride * Stride planes.
    template<typename T, uint32_t Stride>
    __device__ __forceinline__ T
    predict_at(const T* input, const size_t i, const size_t row, const size_t col, const size_t width)
    {
        const size_t plane_row = row / Stride;
        const size_t plane_col = col / Stride;
        const T w = plane_col > 0 ? input[i - Stride] : static_cast<T>(0);
        const T n = plane_row > 0 ? input[i - Stride * width] : static_cast<T>(0);
        const T nw = (plane_row > 0 && plane_col > 0) ? input[i - Stride * width - Stride] : static_cast<T>(0);
        return predict(plane_row, plane_col, w, n, nw);
    }

    // ##########################################################################
    // Kernels
    // ##########################################################################

    template<typename T, uint32_t Stride>
    __global__ void med_forward_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const size_t width,
        const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t i = plugin::thread_index();
        if (i < segs.size<T>(s))
        {
            const T* input = segs.data<T>(d_input, s);
            T* output = segs.data<T>(d_output, s);
            output[i] = static_cast<T>(input[i] - predict_at<T, Stride>(input, i, i / width, i % width, width));
        }
    }

    /// \brief The type to load and store the four elements of a lane with. There is none for elements of 8 bytes.
    template<typename T>
    struct lane_vector
    {
        using type = void;
    };

    template<>
    struct lane_vector<uint8_t>
    {
        using type = uint32_t;
    };

    template<>
    struct lane_vector<uint16_t>
    {
        using type = uint2;
    };

    template<>
    struct lane_vector<uint32_t>
    {
        using type = uint4;
    };

    /// \brief The backward pass. Every warp decodes one strip of one plane, of which there are Stride * Stride.
    template<typename T, uint32_t Stride>
    __global__ void med_backward_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const size_t width,
        const size_t strips,
        const size_t first)
    {
        using lane_values = cuda::std::array<T, s_lane_columns>;
        using vector = typename lane_vector<T>::type;
        static_assert(s_lane_columns == 4, "lane_vector holds four elements");

        const size_t s = first + blockIdx.y;
        const size_t num_elements = segs.size<T>(s);
        const size_t warp = static_cast<size_t>(blockIdx.x) * s_warps_per_block + threadIdx.x / 32;
        if (warp >= strips * Stride * Stride || num_elements == 0)
        {
            // Whole warps return here, so no thread is missing in the shuffles below.
            return;
        }
        const size_t strip = warp % strips;
        const size_t plane = warp / strips;
        const size_t plane_y = plane / Stride;
        const size_t plane_x = plane % Stride;
        const T* input = segs.data<T>(d_input, s);
        T* output = segs.data<T>(d_output, s);

        // Element (row, col) of the plane is at (row * Stride + plane_y, col * Stride + plane_x) in the segment.
        const size_t full_rows = (num_elements + width - 1) / width;
        const size_t full_last_row = num_elements - (full_rows - 1) * width;
        const size_t plane_width = width > plane_x ? (width - plane_x + Stride - 1) / Stride : 0;
        const size_t rows = full_rows > plane_y ? (full_rows - plane_y + Stride - 1) / Stride : 0;
        if (rows == 0)
        {
            return;
        }

        // The last row is only shorter if it lies in the last row of the segment.
        const size_t last_row = (rows - 1) * Stride + plane_y + 1 == full_rows
                                    ? (full_last_row > plane_x ? (full_last_row - plane_x + Stride - 1) / Stride : 0)
                                    : plane_width;
        const T* plane_input = input + plane_y * width + plane_x;
        T* plane_output = output + plane_y * width + plane_x;

        const uint32_t lane = threadIdx.x % 32;
        const size_t first_col = strip * s_strip + lane * s_lane_columns;
        // The columns this lane has in a full row and in the last one.
        const uint32_t cols =
            first_col < plane_width
                ? static_cast<uint32_t>(
                      plane_width - first_col < s_lane_columns ? plane_width - first_col : s_lane_columns)
                : 0;
        const uint32_t last_cols =
            first_col < last_row ? static_cast<uint32_t>(last_row - first_col < cols ? last_row - first_col : cols) : 0;
        // The segments are aligned to 256 bytes, so all rows are aligned to the vector if the width is a multiple of
        // it.
        const bool strip_first = lane == 0;
        const bool aligned = Stride == 1 && !cuda::std::is_void_v<vector> && width % s_lane_columns == 0;

        const size_t steps = rows + 31;

        // The differences are loaded s_prefetch steps ahead as every step waits for the one before it.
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
        // The element at (row - 1, first_col - 1).
        T up_left = 0;
        // The last element this lane decoded in the previous step.
        T published = 0;

        for (size_t base = 0; base < steps; base += s_prefetch)
        {
#pragma unroll
            for (uint32_t d = 0; d < s_prefetch; ++d)
            {
                const size_t step = base + d;
                if (step >= steps)
                {
                    // All threads of the warp leave the loop in the same step.
                    break;
                }

                // The lane to the left decoded this row in the previous step.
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
                            // The same rule as in `predict`.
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

    template<typename T, uint32_t Stride>
    void launch_forward(const plugin::abi::filter_batch& batch)
    {
        plugin::for_each_slice(
            batch.segments.count,
            plugin::blocks_for(batch.segments.max_length / sizeof(T)),
            [&](const dim3& grid, const size_t first)
            {
                med_forward_kernel<T, Stride><<<grid, plugin::s_threads, 0, batch.stream>>>(
                    batch.input,
                    batch.output,
                    plugin::segments(batch.segments),
                    batch.row_stride,
                    first);
            });
    }

    template<typename T, uint32_t Stride>
    void launch_backward(const plugin::abi::filter_batch& batch)
    {
        // All segments have the same width and therefore the same number of strips.
        const size_t plane_width = (batch.row_stride + Stride - 1) / Stride;
        const size_t strips = (plane_width + s_strip - 1) / s_strip;
        plugin::for_each_slice(
            batch.segments.count,
            plugin::blocks_for(strips * Stride * Stride, s_warps_per_block),
            [&](const dim3& grid, const size_t first)
            {
                med_backward_kernel<T, Stride><<<grid, s_warps_per_block * 32, 0, batch.stream>>>(
                    batch.input,
                    batch.output,
                    plugin::segments(batch.segments),
                    batch.row_stride,
                    strips,
                    first);
            });
    }

    template<uint32_t Stride>
    [[nodiscard]] cudaError_t run_forward(const plugin::abi::filter_batch& batch) noexcept
    {
        return plugin::guarded(
            [&]
            {
                if (batch.row_stride == 0)
                {
                    plugin::copy_segments(batch);
                    return;
                }
                plugin::dispatch<uint8_t, uint16_t, uint32_t, uint64_t>(
                    batch.typesize,
                    [&]<typename T>() { launch_forward<T, Stride>(batch); });
            });
    }

    template<uint32_t Stride>
    [[nodiscard]] cudaError_t run_backward(const plugin::abi::filter_batch& batch) noexcept
    {
        return plugin::guarded(
            [&]
            {
                if (batch.row_stride == 0)
                {
                    plugin::copy_segments(batch);
                    return;
                }
                plugin::dispatch<uint8_t, uint16_t, uint32_t, uint64_t>(
                    batch.typesize,
                    [&]<typename T>() { launch_backward<T, Stride>(batch); });
            });
    }

    // ##########################################################################
    // Choice of the predictor
    // ##########################################################################

    /// The first sampled row, which is the first one with both neighbours above in all planes.
    constexpr size_t s_first_sample = 2;
    /// The elements of a group, which is that of planepack.
    constexpr size_t s_group = 8;
    /// The number of predictors to choose from.
    constexpr size_t s_predictors = 3;

    /// \brief The number of rows sampled out of `rows`.
    __host__ __device__ __forceinline__ size_t sample_rows(const size_t rows)
    {
        return rows > s_first_sample ? (rows - s_first_sample + plugin::s_sample_rows - 1) / plugin::s_sample_rows : 0;
    }

    /// \brief Sum up the cost of each predictor for every segment, indexed by the predictor.
    template<typename T>
    __global__ void estimate_kernel(
        const std::byte* __restrict__ d_input,
        const plugin::segments segs,
        const size_t width,
        unsigned long long* __restrict__ sums,
        const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t groups_per_row = (width + s_group - 1) / s_group;
        const size_t samples = sample_rows(segs.size<T>(s) / width) * groups_per_row;
        const size_t t = plugin::thread_index();
        cuda::std::array<unsigned long long, s_predictors> costs{};
        if (t < samples)
        {
            const T* input = segs.data<T>(d_input, s);
            const size_t row = s_first_sample + (t / groups_per_row) * plugin::s_sample_rows;
            const size_t first_col = (t % groups_per_row) * s_group;
            const size_t cols = width - first_col < s_group ? width - first_col : s_group;
            cuda::std::array<T, s_predictors> used_bits{};
            for (size_t col = first_col; col < first_col + cols; ++col)
            {
                constexpr plugin::zigzag::fold fold;
                const size_t i = row * width + col;
                const T value = input[i];
                used_bits[0] |= fold(static_cast<T>(value - predict_at<T, 1>(input, i, row, col, width)));
                used_bits[1] |= value;
                used_bits[2] |= fold(static_cast<T>(value - predict_at<T, 2>(input, i, row, col, width)));
            }
            for (size_t k = 0; k < s_predictors; ++k)
            {
                costs[k] = static_cast<unsigned int>(plugin::bit_length(used_bits[k]));
            }
        }
        plugin::add_costs(costs, sums + s * s_predictors);
    }

    /// \brief Choose the cheapest predictor of every segment, one per thread.
    __global__ void choose_kernel(
        const unsigned long long* __restrict__ sums,
        const plugin::segments segs,
        predictor* __restrict__ modes,
        size_t* __restrict__ fold_lengths)
    {
        const size_t s = plugin::thread_index();
        if (s >= segs.count)
        {
            return;
        }

        const unsigned long long med = sums[s * s_predictors];
        const unsigned long long none = sums[s * s_predictors + 1];
        const unsigned long long med2 = sums[s * s_predictors + 2];
        predictor mode = predictor::med;
        unsigned long long best = med;
        if (none + none / 32 < best)
        {
            mode = predictor::none;
            best = none + none / 32;
        }
        if (med2 + med2 / 32 < best)
        {
            mode = predictor::med2;
        }

        const size_t length = segs.lengths[s];
        modes[s] = mode;
        fold_lengths[s] = mode != predictor::none ? length : 0;
    }

    /// \brief The forward pass of the chosen predictor. Segments without one are not written.
    template<typename T>
    __global__ void chosen_forward_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const predictor* __restrict__ modes,
        const size_t width,
        const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const predictor mode = modes[s];
        const size_t num_elements = segs.size<T>(s);
        const size_t i = plugin::thread_index();
        if (mode == predictor::none || i >= num_elements)
        {
            return;
        }

        const T* input = segs.data<T>(d_input, s);
        T* output = segs.data<T>(d_output, s);
        const size_t row = i / width;
        const size_t col = i % width;
        const T prediction = mode == predictor::med2 ? predict_at<T, 2>(input, i, row, col, width)
                                                     : predict_at<T, 1>(input, i, row, col, width);
        output[i] = static_cast<T>(input[i] - prediction);
    }

    template<typename T>
    void launch_select(const plugin::abi::filter_batch& batch, const plugin::abi::predictor_choice& choice)
    {
        const plugin::segments segs(batch.segments);
        const size_t width = batch.row_stride;
        const size_t max_elements = batch.segments.max_length / sizeof(T);
        plugin::check(
            cudaMemsetAsync(choice.sums, 0, segs.count * s_predictors * sizeof(unsigned long long), batch.stream));

        plugin::for_each_slice(
            segs.count,
            plugin::blocks_for(sample_rows(max_elements / width) * ((width + s_group - 1) / s_group)),
            [&](const dim3& grid, const size_t first)
            {
                estimate_kernel<T>
                    <<<grid, plugin::s_threads, 0, batch.stream>>>(batch.input, segs, width, choice.sums, first);
            });

        choose_kernel<<<plugin::blocks_for(segs.count), plugin::s_threads, 0, batch.stream>>>(
            choice.sums,
            segs,
            choice.modes,
            choice.fold_lengths);
        plugin::check(cudaGetLastError());

        plugin::for_each_slice(
            segs.count,
            plugin::blocks_for(max_elements),
            [&](const dim3& grid, const size_t first)
            {
                chosen_forward_kernel<T><<<grid, plugin::s_threads, 0, batch.stream>>>(
                    batch.input,
                    batch.output,
                    segs,
                    choice.modes,
                    width,
                    first);
            });
    }
} // namespace


extern "C"
{
    PLUGIN_EXPORT cudaError_t run_med_forward(const plugin::abi::filter_batch& batch)
    {
        return run_forward<1>(batch);
    }

    PLUGIN_EXPORT cudaError_t run_med_backward(const plugin::abi::filter_batch& batch)
    {
        return run_backward<1>(batch);
    }

    PLUGIN_EXPORT cudaError_t run_med2_forward(const plugin::abi::filter_batch& batch)
    {
        return run_forward<2>(batch);
    }

    PLUGIN_EXPORT cudaError_t run_med2_backward(const plugin::abi::filter_batch& batch)
    {
        return run_backward<2>(batch);
    }

    PLUGIN_EXPORT cudaError_t
    run_med_select_forward(const plugin::abi::filter_batch& batch, const plugin::abi::predictor_choice& choice)
    {
        return plugin::guarded(
            [&]
            {
                if (batch.row_stride == 0 || batch.segments.count == 0)
                {
                    throw plugin::error(cudaErrorInvalidValue);
                }
                plugin::dispatch<uint8_t, uint16_t, uint32_t, uint64_t>(
                    batch.typesize,
                    [&]<typename T>() { launch_select<T>(batch, choice); });
            });
    }
}
