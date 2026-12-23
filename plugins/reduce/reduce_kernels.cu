/*
Downsamples many rectangles by a factor of 4 in one launch.

Every output pixel is the result of applying `compressed::detail::reduce2x` (compressed/reduce.h) twice, with the same
bits. The pixels beyond the last column and row of either step repeat that column and row, and the intermediate level is
rounded to the element type. The additions and multiplications of floats are never fused, all NaN results are the same
NaN and halves are computed as floats and rounded to the nearest even half.
*/

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "common/launch.cuh"


namespace
{
    using plugin::abi::reduce_kind;
    using plugin::abi::reduce_segment;

    /// The most blocks a rectangle is spread over.
    constexpr size_t s_max_blocks = 1024;

    // ##########################################################################
    // The mean of 2x2 pixels, with the same bits as compressed::detail::box4
    // ##########################################################################

    template<typename T>
    __device__ __forceinline__ T box4_uint(const T a, const T b, const T c, const T d)
    {
        if constexpr (sizeof(T) < 4)
        {
            return static_cast<T>((uint32_t{a} + uint32_t{b} + uint32_t{c} + uint32_t{d} + 2u) >> 2);
        }
        else
        {
            return static_cast<T>((uint64_t{a} + uint64_t{b} + uint64_t{c} + uint64_t{d} + 2u) >> 2);
        }
    }

    /// \brief (a / 4 + b / 4) + (c / 4 + d / 4)
    __device__ __forceinline__ float quarter_sum(const float a, const float b, const float c, const float d)
    {
        const float quarter = 0.25f;
        return __fadd_rn(
            __fadd_rn(__fmul_rn(a, quarter), __fmul_rn(b, quarter)),
            __fadd_rn(__fmul_rn(c, quarter), __fmul_rn(d, quarter)));
    }

    __device__ __forceinline__ uint32_t box4_f32(const uint32_t a, const uint32_t b, const uint32_t c, const uint32_t d)
    {
        const float mean = quarter_sum(__uint_as_float(a), __uint_as_float(b), __uint_as_float(c), __uint_as_float(d));
        if (isnan(mean))
        {
            return 0x7FC00000u;
        }
        return __float_as_uint(mean);
    }

    __device__ __forceinline__ uint16_t box4_f16(const uint16_t a, const uint16_t b, const uint16_t c, const uint16_t d)
    {
        const float mean = quarter_sum(
            __half2float(__ushort_as_half(a)),
            __half2float(__ushort_as_half(b)),
            __half2float(__ushort_as_half(c)),
            __half2float(__ushort_as_half(d)));
        if (isnan(mean))
        {
            return 0x7E00u;
        }
        return __half_as_ushort(__float2half_rn(mean));
    }

    /// \brief The mean of four pixels. T is an unsigned integer, or the bits of a half or float for box_float.
    template<typename T, reduce_kind Kind>
    __device__ __forceinline__ T box4(const T a, const T b, const T c, const T d)
    {
        if constexpr (Kind == reduce_kind::box_uint)
        {
            return box4_uint<T>(a, b, c, d);
        }
        else if constexpr (sizeof(T) == 4)
        {
            return box4_f32(a, b, c, d);
        }
        else
        {
            return box4_f16(a, b, c, d);
        }
    }

    // ##########################################################################
    // Kernel
    // ##########################################################################

    /// \brief The pixel (x, y) of the source level.
    template<typename T>
    __device__ __forceinline__ T source_at(const reduce_segment& seg, const uint32_t x, const uint32_t y)
    {
        return static_cast<const T*>(seg.src)[static_cast<size_t>(y - seg.src_y0) * seg.src_pitch + (x - seg.src_x0)];
    }

    /// \brief The pixel (x, y) of the intermediate level, which is half as large as the source.
    template<typename T, reduce_kind Kind>
    __device__ __forceinline__ T middle_at(const reduce_segment& seg, const uint32_t x, const uint32_t y)
    {
        const uint32_t x0 = 2 * x;
        const uint32_t y0 = 2 * y;
        const uint32_t x1 = min(x0 + 1, seg.src_width - 1);
        const uint32_t y1 = min(y0 + 1, seg.src_height - 1);
        return box4<T, Kind>(
            source_at<T>(seg, x0, y0),
            source_at<T>(seg, x1, y0),
            source_at<T>(seg, x0, y1),
            source_at<T>(seg, x1, y1));
    }

    /// \brief A row of blocks processes every gridDim.y-th segment, its threads every n-th pixel of them.
    template<typename T, reduce_kind Kind>
    __global__ void reduce4_kernel(const reduce_segment* segments, const size_t count)
    {
        for (size_t s = blockIdx.y; s < count; s += gridDim.y)
        {
            const reduce_segment seg = segments[s];
            const size_t pixels = static_cast<size_t>(seg.width) * seg.height;
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t i = plugin::thread_index(); i < pixels; i += stride)
            {
                const uint32_t x = seg.x0 + static_cast<uint32_t>(i % seg.width);
                const uint32_t y = seg.y0 + static_cast<uint32_t>(i / seg.width);
                T out;
                if (seg.src == nullptr)
                {
                    out = static_cast<T>(seg.src_pitch);
                }
                else if constexpr (Kind == reduce_kind::nearest)
                {
                    out = source_at<T>(seg, 4 * x, 4 * y);
                }
                else
                {
                    const uint32_t middle_width = (seg.src_width + 1) / 2;
                    const uint32_t middle_height = (seg.src_height + 1) / 2;
                    const uint32_t x0 = 2 * x;
                    const uint32_t y0 = 2 * y;
                    const uint32_t x1 = min(x0 + 1, middle_width - 1);
                    const uint32_t y1 = min(y0 + 1, middle_height - 1);
                    out = box4<T, Kind>(
                        middle_at<T, Kind>(seg, x0, y0),
                        middle_at<T, Kind>(seg, x1, y0),
                        middle_at<T, Kind>(seg, x0, y1),
                        middle_at<T, Kind>(seg, x1, y1));
                }
                static_cast<T*>(seg.dst)[static_cast<size_t>(y) * seg.dst_pitch + x] = out;
            }
        }
    }

    template<typename T, reduce_kind Kind>
    void launch(
        const reduce_segment* segments,
        const size_t count,
        const uint32_t max_pixels,
        const cudaStream_t stream)
    {
        const size_t blocks = plugin::blocks_for(max_pixels);
        const dim3 grid(
            static_cast<unsigned int>(blocks < s_max_blocks ? blocks : s_max_blocks),
            static_cast<unsigned int>(count < plugin::s_max_slice ? count : plugin::s_max_slice));
        reduce4_kernel<T, Kind><<<grid, plugin::s_threads, 0, stream>>>(segments, count);
        plugin::check(cudaGetLastError());
    }
} // namespace


extern "C"
{
    /// Compute `count` rectangles, the largest of which holds `max_pixels`. The element size is 1, 2 or 4 bytes for
    /// box_uint, 2 or 4 for box_float and 1, 2, 4 or 8 for nearest.
    PLUGIN_EXPORT cudaError_t run_reduce4(
        const plugin::abi::reduce_segment* segments,
        const size_t count,
        const uint32_t max_pixels,
        const plugin::abi::reduce_kind kind,
        const size_t typesize,
        const cudaStream_t stream)
    {
        return plugin::guarded(
            [&]
            {
                if (count == 0 || max_pixels == 0)
                {
                    return;
                }

                switch (kind)
                {
                case reduce_kind::nearest:
                    plugin::dispatch<uint8_t, uint16_t, uint32_t, uint64_t>(
                        typesize,
                        [&]<typename T>() { launch<T, reduce_kind::nearest>(segments, count, max_pixels, stream); });
                    break;
                case reduce_kind::box_uint:
                    plugin::dispatch<uint8_t, uint16_t, uint32_t>(
                        typesize,
                        [&]<typename T>() { launch<T, reduce_kind::box_uint>(segments, count, max_pixels, stream); });
                    break;
                case reduce_kind::box_float:
                    plugin::dispatch<uint16_t, uint32_t>(
                        typesize,
                        [&]<typename T>() { launch<T, reduce_kind::box_float>(segments, count, max_pixels, stream); });
                    break;
                default:
                    throw plugin::error(cudaErrorInvalidValue);
                }
            });
    }
}
