/*
The `planepack` filter: a bitshuffle that leaves out the bit planes that a group of 8 elements does not use.

A packed segment of g groups consists of:

    classes    one byte per group, the bit length of the OR of its elements
    planes     for each bit k from the lowest to the highest, one byte per group with a class above k, which holds the
bit k of its elements with the first one in the lowest bit tail       the elements after the last full group padding
zeros up to a multiple of the element size

The position of a byte within its plane is the number of groups before it that use the plane, so no group has to be
decoded before another one.

The length of a packed segment depends on the data. A segment that would not get shorter is copied, which is recognised
by the packed length being that of the segment. The output is therefore never longer than the input.

The forward pass also lays out the blocks for the codec. A segment keeps the number of blocks of its unpacked length,
which are equal parts of the packed data, rounded up to the alignment nvcomp requires. The last blocks can be shorter or
empty. A copied segment is split into blocks of the full size.

A block of threads processes 256 groups, one per thread. The kernels run in three steps: count_kernel counts the groups
using each plane, a prefix scan turns the counts into the offsets of the blocks within each plane, and pack_kernel or
unpack_kernel moves the bytes.
*/

#include <cstddef>
#include <cstdint>
#include <cub/cub.cuh>
#include <cuda/std/array>
#include <cuda_runtime.h>

#include "common/launch.cuh"
#include "common/segments.cuh"
#include "common/sign_fold.cuh"
#include "common/temporary_memory.cuh"


namespace
{
    constexpr int s_group = 8;
    constexpr int s_threads = 256;
    constexpr int s_warps = s_threads / 32;
    /// The strictest alignment nvcomp has for a block to compress.
    constexpr size_t s_block_alignment = 8;

    /// \brief The part of a segment that consists of full groups.
    template<typename T>
    struct segment_body
    {
        size_t groups;
        size_t bytes;

        __device__ explicit segment_body(const size_t length)
            : groups(length / sizeof(T) / s_group)
            , bytes(groups * s_group * sizeof(T))
        {
        }
    };

    /// \brief The number of groups using a plane, for each plane and block of all segments, or the exclusive scan of
    /// it.
    template<int Bits>
    struct plane_table
    {
        /// The most blocks of a segment.
        size_t max_blocks;

        /// \brief The entry of the block `b` and the plane `k` of the segment `s`.
        __device__ __forceinline__ size_t index(const size_t s, const int k, const size_t b) const
        {
            return (s * Bits + k) * max_blocks + b;
        }
    };

    /// \brief Copy the part of a segment that belongs to the calling block, for a segment that is not packed.
    template<typename T>
    __device__ void copy_block(const uint8_t* in, uint8_t* out, const size_t length, const segment_body<T>& body)
    {
        constexpr size_t span = static_cast<size_t>(s_threads) * s_group * sizeof(T);
        const size_t begin = static_cast<size_t>(blockIdx.x) * span;
        const size_t end = begin + span < body.bytes ? begin + span : body.bytes;
        for (size_t i = begin + threadIdx.x; i < end; i += s_threads)
        {
            out[i] = in[i];
        }
        if (blockIdx.x == 0)
        {
            for (size_t i = body.bytes + threadIdx.x; i < length; i += s_threads)
            {
                out[i] = in[i];
            }
        }
    }

    // ##########################################################################
    // Counting
    // ##########################################################################

    /// \brief Count the groups of every block that use each plane.
    ///
    /// The forward pass computes the classes and writes them to the output, the backward pass reads them from the
    /// input.
    template<typename T, bool Forward>
    __global__ void count_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const size_t first,
        const size_t* __restrict__ packed_lengths,
        unsigned long long* __restrict__ counts,
        const size_t max_blocks)
    {
        constexpr int bits = sizeof(T) * 8;
        __shared__ cuda::std::array<unsigned int, bits + 1> histogram;

        const size_t s = first + blockIdx.y;
        const size_t length = segs.lengths[s];
        const segment_body<T> body(length);
        const size_t first_group = static_cast<size_t>(blockIdx.x) * s_threads;
        if (first_group >= body.groups)
        {
            // All threads of the block return here and the counts are already zero.
            return;
        }
        if (!Forward && packed_lengths[s] == length)
        {
            return;
        }
        for (int c = static_cast<int>(threadIdx.x); c <= bits; c += s_threads)
        {
            histogram[c] = 0;
        }
        __syncthreads();

        const size_t group = first_group + threadIdx.x;
        if (group < body.groups)
        {
            int group_class = 0;
            if constexpr (Forward)
            {
                const T* values = segs.data<T>(d_input, s) + group * s_group;
                T used_bits = 0;
#pragma unroll
                for (int e = 0; e < s_group; ++e)
                {
                    used_bits |= values[e];
                }
                group_class = plugin::bit_length(used_bits);
                segs.data<uint8_t>(d_output, s)[group] = static_cast<uint8_t>(group_class);
            }
            else
            {
                group_class = segs.data<uint8_t>(d_input, s)[group];
                group_class = group_class < bits ? group_class : bits;
            }
            atomicAdd(&histogram[group_class], 1u);
        }
        __syncthreads();

        if (threadIdx.x < bits)
        {
            const int k = static_cast<int>(threadIdx.x);
            unsigned int above = 0;
            for (int c = k + 1; c <= bits; ++c)
            {
                above += histogram[c];
            }
            counts[plane_table<bits>{max_blocks}.index(s, k, blockIdx.x)] = above;
        }
    }

    // ##########################################################################
    // The position of a byte within its plane
    // ##########################################################################

    /// \brief The offsets of the planes of a segment, from the scan over all counts.
    template<int Bits>
    struct plane_offsets
    {
        const unsigned long long* scan;
        size_t s;
        size_t max_blocks;

        __device__ unsigned long long segment_start() const
        {
            return scan[plane_table<Bits>{max_blocks}.index(s, 0, 0)];
        }

        /// \brief The length of all planes in bytes.
        __device__ unsigned long long plane_bytes() const
        {
            return scan[plane_table<Bits>{max_blocks}.index(s + 1, 0, 0)] - this->segment_start();
        }

        /// \brief The offset of the bytes of block `b` in plane `k`, from the start of the planes.
        __device__ unsigned long long block_start(const int k, const size_t b) const
        {
            return scan[plane_table<Bits>{max_blocks}.index(s, k, b)] - this->segment_start();
        }
    };

    /// The number of groups using each plane, for each warp of the block.
    template<int Bits>
    using warp_counts = cuda::std::array<cuda::std::array<unsigned int, s_warps>, Bits>;

    template<int Bits>
    __device__ void count_warps(warp_counts<Bits>& counts, const int group_class)
    {
        const int warp = static_cast<int>(threadIdx.x) / 32;
        const int lane = static_cast<int>(threadIdx.x) % 32;
#pragma unroll
        for (int k = 0; k < Bits; ++k)
        {
            const unsigned int mask = __ballot_sync(0xffffffffu, group_class > k);
            if (lane == 0)
            {
                counts[k][warp] = static_cast<unsigned int>(__popc(mask));
            }
        }
        __syncthreads();
    }

    /// \brief Replace the counts of the warps by the number of groups in the warps before them.
    ///
    /// \param counts     The result of count_warps.
    /// \param plane_base Set to the offset of the block's bytes in each plane, from the start of the packed segment.
    /// \param planes     The offsets of the planes.
    /// \param groups     The number of groups of the segment.
    template<int Bits>
    __device__ void prepare_planes(
        warp_counts<Bits>& counts,
        cuda::std::array<unsigned long long, Bits>& plane_base,
        const plane_offsets<Bits>& planes,
        const size_t groups)
    {
        if (threadIdx.x < Bits)
        {
            const int k = static_cast<int>(threadIdx.x);
            unsigned int running = 0;
            for (int w = 0; w < s_warps; ++w)
            {
                const unsigned int c = counts[k][w];
                counts[k][w] = running;
                running += c;
            }
            plane_base[k] = groups + planes.block_start(k, blockIdx.x);
        }
        __syncthreads();
    }

    /// \brief The number of groups in the block that use plane `k` and come before that of the calling thread.
    ///
    /// \param preceding The result of prepare_planes.
    template<int Bits>
    __device__ __forceinline__ unsigned int block_rank(
        const warp_counts<Bits>& preceding,
        const int k,
        const int group_class)
    {
        const int warp = static_cast<int>(threadIdx.x) / 32;
        const int lane = static_cast<int>(threadIdx.x) % 32;
        const unsigned int mask = __ballot_sync(0xffffffffu, group_class > k);
        return static_cast<unsigned int>(__popc(mask & ((1u << lane) - 1u))) + preceding[k][warp];
    }

    // ##########################################################################
    // Forward
    // ##########################################################################

    /// \brief Write the planes, tail and padding of every segment and its packed length.
    template<typename T>
    __global__ void pack_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const size_t first,
        const unsigned long long* __restrict__ scan,
        const size_t max_blocks,
        size_t* __restrict__ packed_lengths)
    {
        constexpr int bits = sizeof(T) * 8;
        __shared__ warp_counts<bits> counts;
        __shared__ cuda::std::array<unsigned long long, bits> plane_base;

        const size_t s = first + blockIdx.y;
        const size_t length = segs.lengths[s];
        const segment_body<T> body(length);
        const uint8_t* in = segs.data<uint8_t>(d_input, s);
        uint8_t* out = segs.data<uint8_t>(d_output, s);
        const plane_offsets<bits> planes{scan, s, max_blocks};
        const size_t plane_bytes = planes.plane_bytes();
        const size_t packed = body.groups + plane_bytes + (length - body.bytes);
        const size_t padded = (packed + sizeof(T) - 1) / sizeof(T) * sizeof(T);
        const bool copied = padded >= length;
        if (blockIdx.x == 0 && threadIdx.x == 0)
        {
            packed_lengths[s] = copied ? length : padded;
        }
        if (copied)
        {
            copy_block(in, out, length, body);
            return;
        }

        if (blockIdx.x == 0)
        {
            uint8_t* tail = out + body.groups + plane_bytes;
            for (size_t i = threadIdx.x; i < padded - body.groups - plane_bytes; i += s_threads)
            {
                tail[i] = body.bytes + i < length ? in[body.bytes + i] : uint8_t{0};
            }
        }
        const size_t first_group = static_cast<size_t>(blockIdx.x) * s_threads;
        if (first_group >= body.groups)
        {
            // All threads of the block return here, so none is missing at the barriers below.
            return;
        }

        const size_t group = first_group + threadIdx.x;
        cuda::std::array<T, s_group> values{};
        int group_class = 0;
        if (group < body.groups)
        {
            const T* source = reinterpret_cast<const T*>(in) + group * s_group;
            T used_bits = 0;
#pragma unroll
            for (int e = 0; e < s_group; ++e)
            {
                values[e] = source[e];
                used_bits |= values[e];
            }
            group_class = plugin::bit_length(used_bits);
        }
        count_warps<bits>(counts, group_class);
        prepare_planes<bits>(counts, plane_base, planes, body.groups);

#pragma unroll
        for (int k = 0; k < bits; ++k)
        {
            const unsigned int rank = block_rank<bits>(counts, k, group_class);
            if (group_class > k)
            {
                unsigned int byte = 0;
#pragma unroll
                for (int e = 0; e < s_group; ++e)
                {
                    byte |= static_cast<unsigned int>((values[e] >> k) & 1u) << e;
                }
                out[plane_base[k] + rank] = static_cast<uint8_t>(byte);
            }
        }
    }

    /// \brief Lay out the blocks for the codec, one segment per thread.
    __global__ void split_kernel(
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const size_t* __restrict__ packed_lengths,
        const size_t block_size,
        const size_t* __restrict__ first_block,
        void** __restrict__ block_ptrs,
        size_t* __restrict__ block_bytes)
    {
        const size_t s = plugin::thread_index();
        if (s >= segs.count)
        {
            return;
        }

        const size_t length = segs.lengths[s];
        const size_t packed = packed_lengths[s];
        const size_t blocks = (length + block_size - 1) / block_size;
        size_t step = block_size;
        if (packed != length)
        {
            step = ((packed + blocks - 1) / blocks + s_block_alignment - 1) / s_block_alignment * s_block_alignment;
            step = step < block_size ? step : block_size;
        }

        uint8_t* out = segs.data<uint8_t>(d_output, s);
        for (size_t j = 0; j < blocks; ++j)
        {
            const size_t begin = j * step < packed ? j * step : packed;
            const size_t end = begin + step < packed ? begin + step : packed;
            block_ptrs[first_block[s] + j] = out + begin;
            block_bytes[first_block[s] + j] = end - begin;
        }
    }

    // ##########################################################################
    // Backward
    // ##########################################################################

    template<typename T>
    __global__ void unpack_kernel(
        const std::byte* __restrict__ d_input,
        std::byte* __restrict__ d_output,
        const plugin::segments segs,
        const size_t first,
        const unsigned long long* __restrict__ scan,
        const size_t max_blocks,
        const size_t* __restrict__ packed_lengths)
    {
        constexpr int bits = sizeof(T) * 8;
        __shared__ warp_counts<bits> counts;
        __shared__ cuda::std::array<unsigned long long, bits> plane_base;

        const size_t s = first + blockIdx.y;
        const size_t length = segs.lengths[s];
        const segment_body<T> body(length);
        const uint8_t* in = segs.data<uint8_t>(d_input, s);
        uint8_t* out = segs.data<uint8_t>(d_output, s);
        if (packed_lengths[s] == length)
        {
            copy_block(in, out, length, body);
            return;
        }

        const plane_offsets<bits> planes{scan, s, max_blocks};
        const size_t plane_bytes = planes.plane_bytes();
        if (blockIdx.x == 0)
        {
            const uint8_t* tail = in + body.groups + plane_bytes;
            for (size_t i = body.bytes + threadIdx.x; i < length; i += s_threads)
            {
                out[i] = tail[i - body.bytes];
            }
        }
        const size_t first_group = static_cast<size_t>(blockIdx.x) * s_threads;
        if (first_group >= body.groups)
        {
            // All threads of the block return here, so none is missing at the barriers below.
            return;
        }

        const size_t group = first_group + threadIdx.x;
        const bool valid = group < body.groups;
        int group_class = 0;
        if (valid)
        {
            group_class = in[group];
            group_class = group_class < bits ? group_class : bits;
        }
        count_warps<bits>(counts, group_class);
        prepare_planes<bits>(counts, plane_base, planes, body.groups);

        // All bytes are loaded before the first one is used, so the loads do not wait for each other.
        cuda::std::array<uint8_t, bits> bytes{};
#pragma unroll
        for (int k = 0; k < bits; ++k)
        {
            const unsigned int rank = block_rank<bits>(counts, k, group_class);
            if (group_class > k)
            {
                bytes[k] = in[plane_base[k] + rank];
            }
        }
        cuda::std::array<T, s_group> values{};
#pragma unroll
        for (int k = 0; k < bits; ++k)
        {
#pragma unroll
            for (int e = 0; e < s_group; ++e)
            {
                values[e] |= static_cast<T>(static_cast<T>((bytes[k] >> e) & 1u) << k);
            }
        }
        if (valid)
        {
            T* target = reinterpret_cast<T*>(out) + group * s_group;
#pragma unroll
            for (int e = 0; e < s_group; ++e)
            {
                target[e] = values[e];
            }
        }
    }

    // ##########################################################################
    // Launch
    // ##########################################################################

    /// \brief The offsets of all planes of a batch.
    template<typename T, bool Forward>
    class plane_scan
    {
    public:
        /// \brief Enqueue counting the groups and the scan over the counts.
        plane_scan(const plugin::abi::filter_batch& batch, const size_t* packed_lengths)
            : m_blocks(plugin::blocks_for(batch.segments.max_length / sizeof(T) / s_group, s_threads))
            // The entry after the last one is zero, so the scan ends with the total.
            , m_entries(batch.segments.count * sizeof(T) * 8 * m_blocks + 1)
            , m_scan_bytes(scan_bytes(m_entries, batch.stream))
            , m_memory(2 * m_entries * sizeof(unsigned long long) + m_scan_bytes, batch.stream)
        {
            auto* counts = static_cast<unsigned long long*>(m_memory.get());
            plugin::check(cudaMemsetAsync(counts, 0, m_entries * sizeof(unsigned long long), batch.stream));
            plugin::for_each_slice(
                batch.segments.count,
                m_blocks,
                [&](const dim3& grid, const size_t first)
                {
                    count_kernel<T, Forward><<<grid, s_threads, 0, batch.stream>>>(
                        batch.input,
                        batch.output,
                        plugin::segments(batch.segments),
                        first,
                        packed_lengths,
                        counts,
                        m_blocks);
                });

            plugin::check(
                cub::DeviceScan::ExclusiveSum(
                    this->offsets() + m_entries,
                    m_scan_bytes,
                    counts,
                    this->offsets(),
                    m_entries,
                    batch.stream));
        }

        /// \brief The most blocks of threads needed for a segment.
        [[nodiscard]] unsigned int blocks() const noexcept
        {
            return m_blocks;
        }

        /// \brief The scan, indexed like a plane_table.
        [[nodiscard]] unsigned long long* offsets() const noexcept
        {
            return static_cast<unsigned long long*>(m_memory.get()) + m_entries;
        }

    private:
        unsigned int m_blocks;
        size_t m_entries;
        size_t m_scan_bytes;
        /// The counts, their scan and the temporary memory of the scan.
        plugin::temporary_memory m_memory;

        [[nodiscard]] static size_t scan_bytes(const size_t entries, const cudaStream_t stream)
        {
            size_t bytes = 0;
            plugin::check(
                cub::DeviceScan::ExclusiveSum(
                    nullptr,
                    bytes,
                    static_cast<unsigned long long*>(nullptr),
                    static_cast<unsigned long long*>(nullptr),
                    entries,
                    stream));
            return bytes;
        }
    };

    template<typename T>
    void launch_forward(const plugin::abi::filter_batch& batch, const plugin::abi::packed_blocks& layout)
    {
        const plugin::segments segs(batch.segments);
        const plane_scan<T, true> scan(batch, layout.packed_lengths);
        plugin::for_each_slice(
            segs.count,
            scan.blocks(),
            [&](const dim3& grid, const size_t first)
            {
                pack_kernel<T><<<grid, s_threads, 0, batch.stream>>>(
                    batch.input,
                    batch.output,
                    segs,
                    first,
                    scan.offsets(),
                    scan.blocks(),
                    layout.packed_lengths);
            });

        split_kernel<<<plugin::blocks_for(segs.count, s_threads), s_threads, 0, batch.stream>>>(
            batch.output,
            segs,
            layout.packed_lengths,
            layout.block_size,
            layout.first_block,
            layout.block_ptrs,
            layout.block_bytes);
        plugin::check(cudaGetLastError());
    }

    template<typename T>
    void launch_backward(const plugin::abi::filter_batch& batch, const size_t* packed_lengths)
    {
        const plane_scan<T, false> scan(batch, packed_lengths);
        plugin::for_each_slice(
            batch.segments.count,
            scan.blocks(),
            [&](const dim3& grid, const size_t first)
            {
                unpack_kernel<T><<<grid, s_threads, 0, batch.stream>>>(
                    batch.input,
                    batch.output,
                    plugin::segments(batch.segments),
                    first,
                    scan.offsets(),
                    scan.blocks(),
                    packed_lengths);
            });
    }
} // namespace


extern "C"
{
    PLUGIN_EXPORT cudaError_t
    run_planepack_forward(const plugin::abi::filter_batch& batch, const plugin::abi::packed_blocks& layout)
    {
        return plugin::guarded(
            [&]
            {
                if (batch.segments.count == 0)
                {
                    return;
                }
                if (layout.block_size == 0)
                {
                    throw plugin::error(cudaErrorInvalidValue);
                }
                plugin::dispatch<uint8_t, uint16_t, uint32_t, uint64_t>(
                    batch.typesize,
                    [&]<typename T>() { launch_forward<T>(batch, layout); });
            });
    }

    PLUGIN_EXPORT cudaError_t
    run_planepack_backward(const plugin::abi::filter_batch& batch, const size_t* packed_lengths)
    {
        return plugin::guarded(
            [&]
            {
                if (batch.segments.count == 0)
                {
                    return;
                }
                plugin::dispatch<uint8_t, uint16_t, uint32_t, uint64_t>(
                    batch.typesize,
                    [&]<typename T>() { launch_backward<T>(batch, packed_lengths); });
            });
    }
}
