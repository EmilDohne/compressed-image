#include <cuda_runtime.h>
#include <cstdint>

// ##########################################################################
// hilbert Kernels (compressed_hilbert_plugin)
//
// Reorders a chunk of scanlines (row_stride elements wide) so that pixels that are close in 2D are close in
// the output: the chunk is cut into bands of s_tile rows, each band into s_tile x s_tile tiles that are walked
// left to right, and the pixels of a tile follow a Hilbert curve. Columns right of the last full tile and rows
// below the last full band keep raster order. A pure permutation: lossless for any data, typesize 1/2/4/8.
//
// Runs after the predictor and sign fold, before bitshuffle: the residuals of a 2D region then sit together,
// which the codec's matcher and the bit planes exploit (flat regions become long zero runs).
// row_stride == 0 (unknown width) passes the data through unchanged.
// ##########################################################################

namespace
{
    constexpr uint32_t s_tile = 64;
    constexpr uint32_t s_tile_elements = s_tile * s_tile;

    /// Hilbert curve index -> (x, y) inside an s_tile x s_tile tile.
    __device__ __forceinline__ void hilbert_d2xy(uint32_t d, uint32_t& x, uint32_t& y)
    {
        x = 0;
        y = 0;
        for (uint32_t s = 1; s < s_tile; s *= 2)
        {
            const uint32_t rx = 1u & (d / 2);
            const uint32_t ry = 1u & (d ^ rx);
            if (ry == 0)
            {
                if (rx == 1)
                {
                    x = s - 1 - x;
                    y = s - 1 - y;
                }
                const uint32_t t = x;
                x = y;
                y = t;
            }
            x += s * rx;
            y += s * ry;
            d /= 4;
        }
    }

    /// Source (raster) index of output position k.
    __device__ __forceinline__ size_t hilbert_position(size_t k, size_t width, size_t full_bands)
    {
        const size_t band_elements = static_cast<size_t>(s_tile) * width;
        if (k >= full_bands * band_elements)
        {
            return k; // rows below the last full band keep raster order
        }

        const size_t band = k / band_elements;
        const size_t offset = k % band_elements;
        const size_t tiles_x = width / s_tile;
        const size_t band_row0 = band * s_tile;

        if (offset < tiles_x * s_tile_elements)
        {
            const size_t tile = offset / s_tile_elements;
            uint32_t x = 0;
            uint32_t y = 0;
            hilbert_d2xy(static_cast<uint32_t>(offset % s_tile_elements), x, y);
            return (band_row0 + y) * width + tile * s_tile + x;
        }

        // the columns right of the last full tile, raster order inside the band
        const size_t rest_width = width % s_tile;
        const size_t rest = offset - tiles_x * s_tile_elements;
        return (band_row0 + rest / rest_width) * width + tiles_x * s_tile + rest % rest_width;
    }

    template <typename T>
    __global__ void hilbert_forward_kernel(const T* __restrict__ input,
                                           T* __restrict__ output,
                                           size_t num_elements,
                                           size_t width,
                                           size_t full_bands)
    {
        const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (k < num_elements)
        {
            output[k] = input[hilbert_position(k, width, full_bands)];
        }
    }

    template <typename T>
    __global__ void hilbert_backward_kernel(const T* __restrict__ input,
                                            T* __restrict__ output,
                                            size_t num_elements,
                                            size_t width,
                                            size_t full_bands)
    {
        const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (k < num_elements)
        {
            output[hilbert_position(k, width, full_bands)] = input[k];
        }
    }

    template <typename T>
    cudaError_t launch_hilbert(const uint8_t* d_input,
                               uint8_t* d_output,
                               size_t num_elements,
                               size_t width,
                               bool forward,
                               cudaStream_t stream)
    {
        constexpr int threads = 256;
        const size_t blocks = (num_elements + threads - 1) / threads;
        const size_t full_bands = num_elements / width / s_tile;
        const auto* input = reinterpret_cast<const T*>(d_input);
        auto* output = reinterpret_cast<T*>(d_output);

        if (forward)
        {
            hilbert_forward_kernel<T><<<blocks, threads, 0, stream>>>(input, output, num_elements, width, full_bands);
        }
        else
        {
            hilbert_backward_kernel<T><<<blocks, threads, 0, stream>>>(input, output, num_elements, width, full_bands);
        }
        return cudaGetLastError();
    }

    cudaError_t run_hilbert(const uint8_t* d_input,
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

        const size_t num_elements = length_bytes / type_size;
        if (row_stride == 0 || num_elements / row_stride < s_tile || row_stride < s_tile)
        {
            // no full tile: the permutation is the identity
            return cudaMemcpyAsync(d_output, d_input, length_bytes, cudaMemcpyDeviceToDevice, stream);
        }

        switch (type_size)
        {
        case 1: return launch_hilbert<uint8_t>(d_input, d_output, num_elements, row_stride, forward, stream);
        case 2: return launch_hilbert<uint16_t>(d_input, d_output, num_elements, row_stride, forward, stream);
        case 4: return launch_hilbert<uint32_t>(d_input, d_output, num_elements, row_stride, forward, stream);
        case 8: return launch_hilbert<uint64_t>(d_input, d_output, num_elements, row_stride, forward, stream);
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

PLUGIN_EXPORT cudaError_t run_hilbert_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    return run_hilbert(d_input, d_output, length_bytes, type_size, row_stride, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_hilbert_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    return run_hilbert(d_input, d_output, length_bytes, type_size, row_stride, /*forward=*/false, stream);
}

} // extern "C"
