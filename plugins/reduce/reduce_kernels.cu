#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// ##########################################################################
// reduce: 4x level downsampling of many rectangles in one launch
// ##########################################################################
//
// Every output pixel is two 2x2 steps of `compressed::detail::reduce2x` (compressed/reduce.h), bit for bit: the box
// mean of four means (or the top-left pixel), the odd last row / column of each step clamped to that level's full
// extent, the intermediate level rounded to T like the host stores it. Floats never contract into an FMA
// (__fmul_rn / __fadd_rn), NaN means become one canonical NaN, half goes through float with round-to-nearest-even.
// A segment without a source fills its rectangle with the value in its src_pitch (a constant chunk's level pixels).

#if defined(_WIN32)
#define PLUGIN_EXPORT __declspec(dllexport)
#else
#define PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

namespace
{
    // ##########################################################################
    // The segment table (byte for byte compressed::cuda::reduce_segment)
    // ##########################################################################

    struct reduce_segment
    {
        const void* src;
        uint64_t src_pitch;
        uint32_t src_x0;
        uint32_t src_y0;
        uint32_t src_width;
        uint32_t src_height;
        void* dst;
        uint64_t dst_pitch;
        uint32_t x0;
        uint32_t y0;
        uint32_t width;
        uint32_t height;
    };
    static_assert(sizeof(reduce_segment) == 64, "must match compressed::cuda::reduce_segment");

    constexpr int s_box_uint = 0;
    constexpr int s_box_float = 1;
    constexpr int s_nearest = 2;

    // ##########################################################################
    // One 2x2 mean, the same bits as detail::box4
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

    /// (a/4 + b/4) + (c/4 + d/4), never fused.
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

    /// The mean of four pixels for `kind` on storage type T (uint8/16/32, or the bits of a half / float).
    template<typename T, int kind>
    __device__ __forceinline__ T box4(const T a, const T b, const T c, const T d)
    {
        if constexpr (kind == s_box_uint)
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
    // Kernel: blockIdx.y = segment, a grid-stride loop over its pixels
    // ##########################################################################

    template<typename T>
    __device__ __forceinline__ T source_at(const reduce_segment& seg, const uint32_t x, const uint32_t y)
    {
        return static_cast<const T*>(seg.src)[static_cast<size_t>(y - seg.src_y0) * seg.src_pitch + (x - seg.src_x0)];
    }

    /// The intermediate (2x) level's pixel (mx, my): one 2x2 step over the source, clamped to its extent.
    template<typename T, int kind>
    __device__ __forceinline__ T middle_at(const reduce_segment& seg, const uint32_t mx, const uint32_t my)
    {
        const uint32_t x0 = 2 * mx;
        const uint32_t y0 = 2 * my;
        const uint32_t x1 = min(x0 + 1, seg.src_width - 1);
        const uint32_t y1 = min(y0 + 1, seg.src_height - 1);
        return box4<T, kind>(
            source_at<T>(seg, x0, y0),
            source_at<T>(seg, x1, y0),
            source_at<T>(seg, x0, y1),
            source_at<T>(seg, x1, y1));
    }

    template<typename T, int kind>
    __global__ void reduce4_kernel(const reduce_segment* segments, const size_t count)
    {
        for (size_t s = blockIdx.y; s < count; s += gridDim.y)
        {
            const reduce_segment seg = segments[s];
            const size_t pixels = static_cast<size_t>(seg.width) * seg.height;
            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < pixels;
                 i += static_cast<size_t>(gridDim.x) * blockDim.x)
            {
                const uint32_t x = seg.x0 + static_cast<uint32_t>(i % seg.width);
                const uint32_t y = seg.y0 + static_cast<uint32_t>(i / seg.width);
                T out;
                if (seg.src == nullptr)
                {
                    out = static_cast<T>(seg.src_pitch);
                }
                else if constexpr (kind == s_nearest)
                {
                    out = source_at<T>(seg, 4 * x, 4 * y);
                }
                else
                {
                    const uint32_t middle_width = (seg.src_width + 1) / 2;
                    const uint32_t middle_height = (seg.src_height + 1) / 2;
                    const uint32_t mx0 = 2 * x;
                    const uint32_t my0 = 2 * y;
                    const uint32_t mx1 = min(mx0 + 1, middle_width - 1);
                    const uint32_t my1 = min(my0 + 1, middle_height - 1);
                    out = box4<T, kind>(
                        middle_at<T, kind>(seg, mx0, my0),
                        middle_at<T, kind>(seg, mx1, my0),
                        middle_at<T, kind>(seg, mx0, my1),
                        middle_at<T, kind>(seg, mx1, my1));
                }
                static_cast<T*>(seg.dst)[static_cast<size_t>(y) * seg.dst_pitch + x] = out;
            }
        }
    }

    template<typename T, int kind>
    cudaError_t launch(
        const reduce_segment* segments,
        const size_t count,
        const uint32_t max_pixels,
        cudaStream_t stream)
    {
        constexpr unsigned threads = 256;
        const size_t blocks_x = (static_cast<size_t>(max_pixels) + threads - 1) / threads;
        const dim3 grid(
            static_cast<unsigned>(blocks_x < 1024 ? (blocks_x == 0 ? 1 : blocks_x) : 1024),
            static_cast<unsigned>(count < 65535 ? count : 65535));
        reduce4_kernel<T, kind><<<grid, threads, 0, stream>>>(segments, count);
        return cudaGetLastError();
    }
} // namespace

extern "C"
{
    /// Reduce every segment of the device table `segments` (count entries) 4x: kind 0 box mean of unsigned integers
    /// (typesize 1/2/4), 1 box mean of half / float (typesize 2/4), 2 top-left pixel (typesize 1/2/4/8).
    PLUGIN_EXPORT cudaError_t run_reduce4(
        const reduce_segment* segments,
        const size_t count,
        const uint32_t max_pixels,
        const int kind,
        const size_t typesize,
        cudaStream_t stream)
    {
        if (count == 0 || max_pixels == 0)
        {
            return cudaSuccess;
        }
        if (kind == s_nearest)
        {
            switch (typesize)
            {
            case 1:
                return launch<uint8_t, s_nearest>(segments, count, max_pixels, stream);
            case 2:
                return launch<uint16_t, s_nearest>(segments, count, max_pixels, stream);
            case 4:
                return launch<uint32_t, s_nearest>(segments, count, max_pixels, stream);
            case 8:
                return launch<uint64_t, s_nearest>(segments, count, max_pixels, stream);
            default:
                return cudaErrorInvalidValue;
            }
        }
        if (kind == s_box_uint)
        {
            switch (typesize)
            {
            case 1:
                return launch<uint8_t, s_box_uint>(segments, count, max_pixels, stream);
            case 2:
                return launch<uint16_t, s_box_uint>(segments, count, max_pixels, stream);
            case 4:
                return launch<uint32_t, s_box_uint>(segments, count, max_pixels, stream);
            default:
                return cudaErrorInvalidValue;
            }
        }
        if (kind == s_box_float)
        {
            switch (typesize)
            {
            case 2:
                return launch<uint16_t, s_box_float>(segments, count, max_pixels, stream);
            case 4:
                return launch<uint32_t, s_box_float>(segments, count, max_pixels, stream);
            default:
                return cudaErrorInvalidValue;
            }
        }
        return cudaErrorInvalidValue;
    }
}
