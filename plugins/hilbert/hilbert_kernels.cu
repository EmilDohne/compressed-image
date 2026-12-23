/*
The `hilbert` filter: reorders the elements of a segment so that those close to each other in 2D are close in the
output.

`row_stride` is the width of a row. The data is copied if it is 0.

The rows of a segment are cut into bands of s_tile rows and these into tiles of s_tile columns, which are stored from
left to right. The last band and the last tile also hold the remaining rows and columns, so they are up to
2 * s_tile - 1 large. A segment with fewer rows or columns has a single band or tile. The elements of a tile follow the
generalized Hilbert curve of Jakub Cerveny (github.com/jakubcerveny/gilbert), which is the classic Hilbert curve for a
tile of 64x64. An incomplete last row stays at the end.

The positions along the curve are looked up in tables that are built on the device when a tile width is first used and
kept until the process exits.
*/

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <map>
#include <memory>
#include <mutex>

#include "common/launch.cuh"
#include "common/segments.cuh"


namespace hilbert
{
    constexpr uint32_t s_tile = 64;
    /// The most columns and rows of a tile.
    constexpr uint32_t s_max_side = 2 * s_tile - 1;
    /// The table of a tile of w columns and h rows is the entry `w * s_directory_side + h` of the directory.
    constexpr uint32_t s_directory_side = 128;

    // ##########################################################################
    // The curve
    // ##########################################################################

    __device__ __forceinline__ int sign(const int v)
    {
        return (v > 0) - (v < 0);
    }

    __device__ __forceinline__ int magnitude(const int v)
    {
        return v < 0 ? -v : v;
    }

    /// \brief The position (out_x, out_y) of the element `d` along the curve through a tile of w columns and h rows.
    ///
    /// This is the recursive definition of the curve as a loop that descends into the part holding `d`. The shifts
    /// round towards negative infinity, which the axes with a negative direction rely on.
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
            const int width = magnitude(ax + ay);
            const int height = magnitude(bx + by);
            const int dax = sign(ax);
            const int day = sign(ay);
            const int dbx = sign(bx);
            const int dby = sign(by);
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
                // A long rectangle is split into two halves along its major axis, preferring an even length.
                if ((magnitude(ax2 + ay2) & 1) != 0 && width > 2)
                {
                    ax2 += dax;
                    ay2 += day;
                }
                const int first = magnitude((ax2 + ay2) * (bx + by));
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
            // Any other one is split into one part up, a long horizontal one and one down.
            if ((magnitude(bx2 + by2) & 1) != 0 && height > 2)
            {
                bx2 += dbx;
                by2 += dby;
            }
            const int first = magnitude((bx2 + by2) * (ax2 + ay2));
            if (di < first)
            {
                ax = bx2;
                ay = by2;
                bx = ax2;
                by = ay2;
                continue;
            }
            di -= first;
            const int second = magnitude((ax + ay) * ((bx - bx2) + (by - by2)));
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

    // ##########################################################################
    // The tables
    // ##########################################################################

    /// \brief The offset of the table for a height of `h` among the tables of the tile width `w`.
    __host__ __device__ __forceinline__ size_t table_offset(const uint32_t w, const uint32_t h)
    {
        return static_cast<size_t>(w) * h * (h - 1) / 2;
    }

    /// \brief Fill the tables of the tile width `w` for all heights and add them to the directory.
    ///
    /// An entry holds the column in its lowest 7 bits and the row in the ones above.
    __global__ void build_tables_kernel(uint16_t* tables, const uint16_t** directory, const uint32_t w)
    {
        const uint32_t h = blockIdx.y + 1;
        const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
        uint16_t* table = tables + table_offset(w, h);
        if (d == 0)
        {
            directory[w * s_directory_side + h] = table;
        }
        if (d < w * h)
        {
            uint32_t x = 0;
            uint32_t y = 0;
            gilbert_d2xy(d, static_cast<int>(w), static_cast<int>(h), x, y);
            table[d] = static_cast<uint16_t>(x | (y << 7));
        }
    }

    struct device_free
    {
        void operator()(void* memory) const noexcept
        {
            (void)cudaFree(memory);
        }
    };

    template<typename T>
    [[nodiscard]] std::unique_ptr<T, device_free> allocate(const size_t count)
    {
        void* memory = nullptr;
        plugin::check(cudaMalloc(&memory, count * sizeof(T)));
        return std::unique_ptr<T, device_free>(static_cast<T*>(memory));
    }

    /// \brief The tables of one device.
    class device_tables
    {
    public:
        /// \brief The directory with the tables for all tiles of a segment that is `width` elements wide.
        ///
        /// Waits for `stream` if tables have to be built, so they can be used on any stream afterwards.
        [[nodiscard]] const uint16_t* const* directory_for(const size_t width, const cudaStream_t stream)
        {
            if (!m_directory)
            {
                constexpr size_t entries = s_directory_side * s_directory_side;
                auto directory = allocate<const uint16_t*>(entries);
                plugin::check(cudaMemsetAsync(directory.get(), 0, entries * sizeof(const uint16_t*), stream));
                m_directory = directory.release();
            }

            if (width < s_tile)
            {
                this->build(static_cast<uint32_t>(width), stream);
            }
            else
            {
                this->build(s_tile, stream);
                this->build(static_cast<uint32_t>(s_tile + width % s_tile), stream);
            }
            return m_directory;
        }

    private:
        /// The memory is never freed as calls to the runtime can hang while the process exits.
        const uint16_t** m_directory = nullptr;
        /// The tile widths whose tables are built.
        std::array<bool, s_directory_side> m_built{};

        void build(const uint32_t w, const cudaStream_t stream)
        {
            if (m_built[w])
            {
                return;
            }

            auto tables = allocate<uint16_t>(table_offset(w, s_max_side + 1));
            const dim3 grid(plugin::blocks_for(w * s_max_side), s_max_side);
            build_tables_kernel<<<grid, plugin::s_threads, 0, stream>>>(tables.get(), m_directory, w);
            plugin::check(cudaGetLastError());
            plugin::check(cudaStreamSynchronize(stream));

            (void)tables.release();
            m_built[w] = true;
        }
    };

    /// \brief The directory of the current device, see device_tables::directory_for.
    [[nodiscard]] const uint16_t* const* directory_for(const size_t width, const cudaStream_t stream)
    {
        static std::mutex s_mutex;
        static auto* s_devices = new std::map<int, device_tables>();

        int device = 0;
        plugin::check(cudaGetDevice(&device));
        const std::lock_guard lock(s_mutex);
        return (*s_devices)[device].directory_for(width, stream);
    }

    // ##########################################################################
    // Kernels
    // ##########################################################################

    /// \brief The number of bands or tiles that `n` rows or columns are cut into.
    __device__ __forceinline__ size_t pieces(const size_t n)
    {
        return n < s_tile ? 1 : n / s_tile;
    }

    /// \brief The index in the input of the element `k` of the output, for a segment of `rows` complete rows.
    __device__ __forceinline__ size_t
    source_index(const size_t k, const size_t width, const size_t rows, const uint16_t* const* directory)
    {
        if (rows < 2 || k >= rows * width)
        {
            return k;
        }

        const size_t bands = pieces(rows);
        const size_t band_guess = k / (s_tile * width);
        const size_t band = band_guess < bands - 1 ? band_guess : bands - 1;
        const size_t first_row = band * s_tile;
        const size_t band_rows = band + 1 < bands ? s_tile : rows - first_row;
        const size_t offset = k - first_row * width;

        const size_t tiles = pieces(width);
        const size_t tile_guess = offset / (s_tile * band_rows);
        const size_t tile = tile_guess < tiles - 1 ? tile_guess : tiles - 1;
        const size_t first_col = tile * s_tile;
        const size_t tile_cols = tile + 1 < tiles ? s_tile : width - first_col;

        const uint16_t position = directory[tile_cols * s_directory_side + band_rows][offset - first_col * band_rows];
        return (first_row + (position >> 7)) * width + first_col + (position & 127u);
    }

    template<typename T>
    __global__ void forward_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const size_t width,
        const uint16_t* const* directory,
        const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t num_elements = segs.size<T>(s);
        const size_t k = plugin::thread_index();
        if (k < num_elements)
        {
            const T* input = segs.data<T>(d_input, s);
            T* output = segs.data<T>(d_output, s);
            output[k] = input[source_index(k, width, num_elements / width, directory)];
        }
    }

    template<typename T>
    __global__ void backward_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const size_t width,
        const uint16_t* const* directory,
        const size_t first)
    {
        const size_t s = first + blockIdx.y;
        const size_t num_elements = segs.size<T>(s);
        const size_t k = plugin::thread_index();
        if (k < num_elements)
        {
            const T* input = segs.data<T>(d_input, s);
            T* output = segs.data<T>(d_output, s);
            output[source_index(k, width, num_elements / width, directory)] = input[k];
        }
    }

    template<typename T>
    void launch_forward(const plugin::abi::filter_batch& batch)
    {
        const auto* directory = directory_for(batch.row_stride, batch.stream);
        plugin::for_each_slice(
            batch.segments.count,
            plugin::blocks_for(batch.segments.max_length / sizeof(T)),
            [&](const dim3& grid, const size_t first)
            {
                forward_kernel<T><<<grid, plugin::s_threads, 0, batch.stream>>>(
                    batch.input,
                    batch.output,
                    plugin::segments(batch.segments),
                    batch.row_stride,
                    directory,
                    first);
            });
    }

    template<typename T>
    void launch_backward(const plugin::abi::filter_batch& batch)
    {
        const auto* directory = directory_for(batch.row_stride, batch.stream);
        plugin::for_each_slice(
            batch.segments.count,
            plugin::blocks_for(batch.segments.max_length / sizeof(T)),
            [&](const dim3& grid, const size_t first)
            {
                backward_kernel<T><<<grid, plugin::s_threads, 0, batch.stream>>>(
                    batch.input,
                    batch.output,
                    plugin::segments(batch.segments),
                    batch.row_stride,
                    directory,
                    first);
            });
    }
} // namespace hilbert


extern "C"
{
    PLUGIN_EXPORT cudaError_t run_hilbert_forward(const plugin::abi::filter_batch& batch)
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
                    [&]<typename T>() { hilbert::launch_forward<T>(batch); });
            });
    }

    PLUGIN_EXPORT cudaError_t run_hilbert_backward(const plugin::abi::filter_batch& batch)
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
                    [&]<typename T>() { hilbert::launch_backward<T>(batch); });
            });
    }
}
