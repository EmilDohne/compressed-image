#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <map>
#include <mutex>

#include "common/segments.cuh"

// ##########################################################################
// hilbert Kernels (compressed_hilbert_plugin)
//
// Reorders each segment (chunk) of scanlines (row_stride elements wide) so that pixels that are close in 2D are
// close in the output. The chunk's R rows are cut into bands of s_tile rows (fewer than s_tile rows: one band; the
// last band absorbs the remainder, s_tile .. 2 s_tile - 1 rows), each band into tiles of s_tile columns the same way,
// walked left to right. The pixels of a w x h tile follow Cerveny's generalized Hilbert curve ("gilbert"), which for
// 64 x 64 is exactly the classic Hilbert curve. A trailing partial row keeps its place. A pure permutation: lossless
// for any data, typesize 1/2/4/8.
//
// Runs after the predictor and sign fold, before bitshuffle: the residuals of a 2D region then sit together,
// which the codec's matcher and the bit planes exploit (flat regions become long zero runs).
// row_stride == 0 (unknown width) passes the data through unchanged.
//
// The curve positions come from per-shape device tables (one uint16 per pixel, x | y << 7), built on the device the
// first time a tile width is used (every height 1..127 at once, at most 2 MB) and kept for the process: a lookup is
// ~3x faster than evaluating gilbert_d2xy per element.
// ##########################################################################

namespace
{
    constexpr uint32_t s_tile = 64;
    /// Tiles and bands have at most 2 s_tile - 1 = 127 columns / rows.
    constexpr uint32_t s_max_side = 2 * s_tile - 1;
    /// The table directory: entry w * s_dir_side + h is the w x h table.
    constexpr uint32_t s_dir_side = 128;

    __host__ __device__ __forceinline__ int sgn(const int v)
    {
        return (v > 0) - (v < 0);
    }

    __host__ __device__ __forceinline__ int iabs(const int v)
    {
        return v < 0 ? -v : v;
    }

    /// \brief Position d of the gilbert curve over a w x h rectangle -> (x, y).
    ///
    /// The recursive gilbert2d (github.com/jakubcerveny/gilbert) as a loop: every step descends into the one
    /// sub-rectangle holding d (abetusk's gilbert_d2xy). `>> 1` is the floor division of the reference (C++20 defines
    /// it on negative values), which the negative axes rely on.
    __device__ void gilbert_d2xy(const uint32_t d, const int w, const int h, uint32_t& out_x, uint32_t& out_y)
    {
        int x = 0;
        int y = 0;
        int ax = w >= h ? w : 0;
        int ay = w >= h ? 0 : h;
        int bx = w >= h ? 0 : w;
        int by = w >= h ? h : 0;
        int di = static_cast<int>(d);
        while (true)
        {
            const int width = iabs(ax + ay);
            const int height = iabs(bx + by);
            const int dax = sgn(ax);
            const int day = sgn(ay);
            const int dbx = sgn(bx);
            const int dby = sgn(by);
            if (height == 1)
            {
                out_x = static_cast<uint32_t>(x + dax * di);
                out_y = static_cast<uint32_t>(y + day * di);
                return;
            }
            if (width == 1)
            {
                out_x = static_cast<uint32_t>(x + dbx * di);
                out_y = static_cast<uint32_t>(y + dby * di);
                return;
            }
            int ax2 = ax >> 1;
            int ay2 = ay >> 1;
            int bx2 = bx >> 1;
            int by2 = by >> 1;
            if (2 * width > 3 * height)
            {
                // long case: two halves along the major axis, preferring even steps
                if ((iabs(ax2 + ay2) & 1) != 0 && width > 2)
                {
                    ax2 += dax;
                    ay2 += day;
                }
                const int first = iabs((ax2 + ay2) * (bx + by));
                if (di < first)
                {
                    ax = ax2;
                    ay = ay2;
                    continue;
                }
                di -= first;
                x += ax2;
                y += ay2;
                ax -= ax2;
                ay -= ay2;
                continue;
            }
            // standard case: one step up, one long horizontal, one step down
            if ((iabs(bx2 + by2) & 1) != 0 && height > 2)
            {
                bx2 += dbx;
                by2 += dby;
            }
            const int first = iabs((bx2 + by2) * (ax2 + ay2));
            if (di < first)
            {
                ax = bx2;
                ay = by2;
                bx = ax2;
                by = ay2;
                continue;
            }
            di -= first;
            const int second = iabs((ax + ay) * ((bx - bx2) + (by - by2)));
            if (di < second)
            {
                x += bx2;
                y += by2;
                bx -= bx2;
                by -= by2;
                continue;
            }
            di -= second;
            x += (ax - dax) + (bx2 - dbx);
            y += (ay - day) + (by2 - dby);
            const int next_bx = -(ax - ax2);
            const int next_by = -(ay - ay2);
            ax = -bx2;
            ay = -by2;
            bx = next_bx;
            by = next_by;
        }
    }

    /// Element offset of the w x h table inside the pool of one tile width (the heights 1..127 back to back).
    __host__ __device__ __forceinline__ size_t table_offset(const uint32_t w, const uint32_t h)
    {
        return static_cast<size_t>(w) * h * (h - 1) / 2;
    }

    /// Fills the tables of tile width w for every height (blockIdx.y + 1) and their directory entries.
    static __global__ void build_tables_kernel(uint16_t* pool, const uint16_t** directory, const uint32_t w)
    {
        const uint32_t h = blockIdx.y + 1;
        const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
        uint16_t* table = pool + table_offset(w, h);
        if (d == 0)
        {
            directory[w * s_dir_side + h] = table;
        }
        if (d < w * h)
        {
            uint32_t x = 0;
            uint32_t y = 0;
            gilbert_d2xy(d, static_cast<int>(w), static_cast<int>(h), x, y);
            table[d] = static_cast<uint16_t>(x | (y << 7));
        }
    }

    /// The tables of one device: the directory and the tile widths built so far.
    struct device_tables
    {
        const uint16_t** directory = nullptr;
        std::array<bool, s_dir_side> built{};
    };

    /// \brief The table directory of the current device with the tables of every tile width of `width` built.
    ///
    /// Built once per device and tile width, then shared by every launch on any stream: the build is synchronized
    /// before the tables are published. Intentionally never freed (no device calls at plugin unload, where they can
    /// hang the process).
    cudaError_t tables_for(const size_t width, const cudaStream_t stream, const uint16_t* const*& directory)
    {
        static std::mutex mutex;
        static auto* cache = new std::map<int, device_tables>();
        int device = 0;
        if (const cudaError_t err = cudaGetDevice(&device); err != cudaSuccess)
        {
            return err;
        }
        const std::lock_guard lock(mutex);
        device_tables& tables = (*cache)[device];
        if (tables.directory == nullptr)
        {
            void* memory = nullptr;
            const size_t bytes = s_dir_side * s_dir_side * sizeof(const uint16_t*);
            if (const cudaError_t err = cudaMalloc(&memory, bytes); err != cudaSuccess)
            {
                return err;
            }
            // On `stream`, not the legacy stream: the build below runs on `stream`, which may be non-blocking.
            if (const cudaError_t err = cudaMemsetAsync(memory, 0, bytes, stream); err != cudaSuccess)
            {
                cudaFree(memory);
                return err;
            }
            tables.directory = static_cast<const uint16_t**>(memory);
        }
        // Tile widths: the whole width if narrower than a tile, else s_tile and the last tile's.
        const std::array<uint32_t, 2> widths = {
            static_cast<uint32_t>(width < s_tile ? width : s_tile),
            static_cast<uint32_t>(width < s_tile ? width : s_tile + width % s_tile)
        };
        for (const uint32_t w : widths)
        {
            if (tables.built[w])
            {
                continue;
            }
            void* pool = nullptr;
            if (const cudaError_t err = cudaMalloc(&pool, table_offset(w, s_max_side + 1) * sizeof(uint16_t));
                err != cudaSuccess)
            {
                return err;
            }
            constexpr uint32_t threads = 256;
            const dim3 grid((w * s_max_side + threads - 1) / threads, s_max_side);
            build_tables_kernel<<<grid, threads, 0, stream>>>(static_cast<uint16_t*>(pool), tables.directory, w);
            cudaError_t err = cudaGetLastError();
            if (err == cudaSuccess)
            {
                err = cudaStreamSynchronize(stream);
            }
            if (err != cudaSuccess)
            {
                cudaFree(pool);
                return err;
            }
            tables.built[w] = true;
        }
        directory = tables.directory;
        return cudaSuccess;
    }

    /// Pieces of s_tile when cutting n rows or columns, the last absorbing the remainder; n < s_tile is one piece.
    __device__ __forceinline__ size_t pieces(const size_t n)
    {
        return n < s_tile ? 1 : n / s_tile;
    }

    /// Source (raster) index of output position k in a segment of `rows` full rows of `width`.
    __device__ __forceinline__ size_t hilbert_position(const size_t k,
                                                       const size_t width,
                                                       const size_t rows,
                                                       const uint16_t* const* directory)
    {
        if (rows < 2 || k >= rows * width)
        {
            return k; // one row, or the trailing partial row
        }
        const size_t bands = pieces(rows);
        const size_t band_guess = k / (s_tile * width);
        const size_t band = band_guess < bands - 1 ? band_guess : bands - 1;
        const size_t row0 = band * s_tile;
        const size_t band_rows = band + 1 < bands ? s_tile : rows - row0;
        const size_t offset = k - row0 * width;

        const size_t tiles = pieces(width);
        const size_t tile_guess = offset / (s_tile * band_rows);
        const size_t tile = tile_guess < tiles - 1 ? tile_guess : tiles - 1;
        const size_t col0 = tile * s_tile;
        const size_t tile_cols = tile + 1 < tiles ? s_tile : width - col0;

        const uint16_t xy = directory[tile_cols * s_dir_side + band_rows][offset - col0 * band_rows];
        return (row0 + (xy >> 7)) * width + col0 + (xy & 127u);
    }

    template <typename T>
    __global__ void hilbert_forward_kernel(const uint8_t* __restrict__ d_input,
                                           uint8_t* __restrict__ d_output,
                                           const plugin::segments segs,
                                           const size_t width,
                                           const uint16_t* const* directory,
                                           const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t num_elements = segs.bytes(s) / sizeof(T);
        const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (k < num_elements)
        {
            const T* input = reinterpret_cast<const T*>(d_input + segs.offset(s));
            T* output = reinterpret_cast<T*>(d_output + segs.offset(s));
            output[k] = input[hilbert_position(k, width, num_elements / width, directory)];
        }
    }

    template <typename T>
    __global__ void hilbert_backward_kernel(const uint8_t* __restrict__ d_input,
                                            uint8_t* __restrict__ d_output,
                                            const plugin::segments segs,
                                            const size_t width,
                                            const uint16_t* const* directory,
                                            const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t num_elements = segs.bytes(s) / sizeof(T);
        const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (k < num_elements)
        {
            const T* input = reinterpret_cast<const T*>(d_input + segs.offset(s));
            T* output = reinterpret_cast<T*>(d_output + segs.offset(s));
            output[hilbert_position(k, width, num_elements / width, directory)] = input[k];
        }
    }

    template <typename T>
    cudaError_t launch_hilbert(const uint8_t* d_input,
                               uint8_t* d_output,
                               const plugin::segments& segs,
                               size_t max_length,
                               size_t width,
                               bool forward,
                               cudaStream_t stream)
    {
        const uint16_t* const* directory = nullptr;
        if (const cudaError_t err = tables_for(width, stream, directory); err != cudaSuccess)
        {
            return err;
        }
        constexpr size_t threads = 256;
        const unsigned int blocks = plugin::blocks_for(max_length / sizeof(T), threads);
        return plugin::for_each_slice(segs.count, [&](const size_t first, const unsigned int n)
        {
            if (forward)
            {
                hilbert_forward_kernel<T><<<dim3(blocks, n), threads, 0, stream>>>(
                    d_input, d_output, segs, width, directory, first);
            }
            else
            {
                hilbert_backward_kernel<T><<<dim3(blocks, n), threads, 0, stream>>>(
                    d_input, d_output, segs, width, directory, first);
            }
        });
    }

    cudaError_t run_hilbert(const uint8_t* d_input,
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
            // unknown width: the permutation is the identity
            return plugin::copy_segments(d_input, d_output, segs, max_length, stream);
        }
        switch (type_size)
        {
        case 1: return launch_hilbert<uint8_t>(d_input, d_output, segs, max_length, row_stride, forward, stream);
        case 2: return launch_hilbert<uint16_t>(d_input, d_output, segs, max_length, row_stride, forward, stream);
        case 4: return launch_hilbert<uint32_t>(d_input, d_output, segs, max_length, row_stride, forward, stream);
        case 8: return launch_hilbert<uint64_t>(d_input, d_output, segs, max_length, row_stride, forward, stream);
        default: return cudaErrorInvalidValue;
        }
    }

    cudaError_t run_hilbert_chunk(const uint8_t* d_input,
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
        if (row_stride == 0 || length_bytes / type_size / row_stride < 2)
        {
            // fewer than two rows: the permutation is the identity
            return cudaMemcpyAsync(d_output, d_input, length_bytes, cudaMemcpyDeviceToDevice, stream);
        }
        return run_hilbert(d_input, d_output, plugin::segments{nullptr, nullptr, 1, length_bytes}, length_bytes,
                           type_size, row_stride, forward, stream);
    }
}

// ##########################################################################
// C-/C++-API exports
// ##########################################################################

extern "C" {

PLUGIN_EXPORT cudaError_t run_hilbert_forward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    return run_hilbert_chunk(d_input, d_output, length_bytes, type_size, row_stride, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_hilbert_backward(
    const uint8_t* d_input,
    uint8_t* d_output,
    size_t length_bytes,
    size_t type_size,
    size_t row_stride,
    cudaStream_t stream)
{
    return run_hilbert_chunk(d_input, d_output, length_bytes, type_size, row_stride, /*forward=*/false, stream);
}

/// Every segment of a batch buffer in one launch (see plugin::segments); all segments share `row_stride`.
PLUGIN_EXPORT cudaError_t run_hilbert_forward_segments(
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
    return run_hilbert(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                   row_stride, /*forward=*/true, stream);
}

PLUGIN_EXPORT cudaError_t run_hilbert_backward_segments(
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
    return run_hilbert(d_input, d_output, plugin::segments{d_offsets, d_lengths, count, 0}, max_length, type_size,
                   row_stride, /*forward=*/false, stream);
}

} // extern "C"
