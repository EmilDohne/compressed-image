#include <cstdint>
#include <cub/cub.cuh>
#include <cuda/std/array>
#include <cuda_runtime.h>

#include "common/segments.cuh"

// ##########################################################################
// planepack Kernels (compressed_planepack_plugin)
//
// Sparse bit planes: a bitshuffle that leaves out the planes a group of 8 elements does not use. Per segment of
// n elements (g = n / 8 groups):
//
//   cls[g]                 one byte per group: the bit length of the OR of its 8 elements (0..bits)
//   plane 0 .. bits-1      for plane k, one byte (bit k of the group's 8 elements, LSB = first element) per group
//                          whose cls > k, in group order
//   tail                   the bytes past the last full group, raw
//   padding                zeros up to a multiple of the element size
//
// The class byte is forward-adaptive side information, so decode has no dependency chain: per plane, a group's byte
// position is a prefix count of the groups above it, i.e. one scan plus a gather.
//
// Forward also lays out the codec blocks of each segment on the device (split_kernel), so the host never reads the
// packed lengths back before the nvcomp call: a segment keeps its block count ceil(length / block_size), and its packed
// stream is cut into that many blocks of equal size (rounded up to 8 bytes, nvcomp's strictest input alignment; the
// last ones shorter, possibly empty). The blocks are shorter than block_size, which also cuts nvcomp's per-block
// latency, and they hold the chunk-wide planes, which keep each plane's statistics apart (packing every block on its
// own instead lost zstd 2%, deflate 4..7%). A segment stored unpacked keeps the plain block_size layout.
//
// The packed length is data dependent and returned per segment. A segment whose packed form would not be shorter
// than the input (incompressible data) is copied unchanged instead and reports its own length; backward tells the
// two apart by packed length == segment length. So the output never exceeds the input.
//
// Layout of the work: blocks of 256 groups (one thread per group). count_kernel histograms each block's classes into
// counts[s][k][b] (groups of block b with cls > k); one exclusive scan over the whole plane-major array gives each
// block's byte offset inside each plane; the scatter / gather kernels rank a group inside its block per plane with
// warp ballots.
// ##########################################################################

namespace
{
    constexpr int s_group = 8;
    constexpr int s_threads = 256;
    constexpr int s_warps = s_threads / 32;

    /// Bytes / groups of one segment of `length` bytes.
    template<typename T>
    struct shape
    {
        size_t groups;
        size_t body; // bytes in full groups

        __device__ explicit shape(const size_t length)
            : groups(length / sizeof(T) / s_group)
            , body(groups * s_group * sizeof(T))
        {
        }
    };

    template<typename T>
    __device__ __forceinline__ int bit_length(const T v)
    {
        if constexpr (sizeof(T) == 8)
        {
            return 64 - __clzll(static_cast<long long>(v));
        }
        else
        {
            return 32 - __clz(static_cast<int>(static_cast<uint32_t>(v)));
        }
    }

    /// Index of counts[s][k][b] in the plane-major count array.
    __device__ __forceinline__ size_t
    count_index(const size_t s, const int k, const size_t b, const int bits, const size_t max_blocks)
    {
        return (s * bits + k) * max_blocks + b;
    }

    /// Copy bytes [b * span, (b + 1) * span) of the body plus, from block 0, everything past the body.
    template<typename T>
    __device__ void copy_block(const uint8_t* in, uint8_t* out, const size_t length, const shape<T>& sh)
    {
        constexpr size_t span = static_cast<size_t>(s_threads) * s_group * sizeof(T);
        const size_t begin = static_cast<size_t>(blockIdx.x) * span;
        const size_t end = begin + span < sh.body ? begin + span : sh.body;
        for (size_t i = begin + threadIdx.x; i < end; i += s_threads)
        {
            out[i] = in[i];
        }
        if (blockIdx.x == 0)
        {
            for (size_t i = sh.body + threadIdx.x; i < length; i += s_threads)
            {
                out[i] = in[i];
            }
        }
    }

    // ##########################################################################
    // Kernels
    // ##########################################################################

    /// Class histogram of block b of segment s -> counts[s][k][b]. Forward computes the classes from the elements and
    /// writes them to the head of the output; backward reads them from the head of the packed input.
    template<typename T, bool Forward>
    __global__ void count_kernel(
        const uint8_t* __restrict__ d_input,
        uint8_t* __restrict__ d_output,
        const plugin::segments segs,
        const size_t first,
        const size_t* __restrict__ packed_lengths,
        unsigned long long* __restrict__ counts,
        const size_t max_blocks)
    {
        constexpr int bits = sizeof(T) * 8;
        __shared__ cuda::std::array<unsigned int, bits + 1> histogram;

        const size_t s = first + blockIdx.y;
        const size_t length = segs.bytes(s);
        const shape<T> sh(length);
        const size_t first_group = static_cast<size_t>(blockIdx.x) * s_threads;
        if (first_group >= sh.groups)
        {
            return; // uniform across the block; counts were zeroed
        }
        if (!Forward && packed_lengths[s] == length)
        {
            return; // stored unpacked
        }
        for (int c = static_cast<int>(threadIdx.x); c <= bits; c += s_threads)
        {
            histogram[c] = 0;
        }
        __syncthreads();

        const size_t group = first_group + threadIdx.x;
        if (group < sh.groups)
        {
            int cls = 0;
            if constexpr (Forward)
            {
                const T* values = reinterpret_cast<const T*>(d_input + segs.offset(s)) + group * s_group;
                T any = 0;
#pragma unroll
                for (int e = 0; e < s_group; ++e)
                {
                    any |= values[e];
                }
                cls = bit_length(any);
                d_output[segs.offset(s) + group] = static_cast<uint8_t>(cls);
            }
            else
            {
                cls = d_input[segs.offset(s) + group];
                cls = cls < bits ? cls : bits;
            }
            atomicAdd(&histogram[cls], 1u);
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
            counts[count_index(s, k, blockIdx.x, bits, max_blocks)] = above;
        }
    }

    /// Bytes of plane data of segment s, and where block b's bytes of plane k start inside the planes.
    template<int Bits>
    struct plane_offsets
    {
        const unsigned long long* scan;
        size_t s;
        size_t max_blocks;

        __device__ unsigned long long segment_start() const
        {
            return scan[count_index(s, 0, 0, Bits, max_blocks)];
        }

        __device__ unsigned long long plane_bytes() const
        {
            return scan[count_index(s + 1, 0, 0, Bits, max_blocks)] - segment_start();
        }

        __device__ unsigned long long block_start(const int k, const size_t b) const
        {
            return scan[count_index(s, k, b, Bits, max_blocks)] - segment_start();
        }
    };

    /// Per-warp counts of the groups with cls > k, for every plane: the block-local rank of a group is the counts of
    /// the warps before it plus its rank inside its warp ballot.
    template<int Bits>
    using warp_counts = cuda::std::array<cuda::std::array<unsigned int, s_warps>, Bits>;

    template<int Bits>
    __device__ void count_warps(warp_counts<Bits>& counts, const int cls)
    {
        const int warp = static_cast<int>(threadIdx.x) / 32;
        const int lane = static_cast<int>(threadIdx.x) % 32;
#pragma unroll
        for (int k = 0; k < Bits; ++k)
        {
            const unsigned int mask = __ballot_sync(0xffffffffu, cls > k);
            if (lane == 0)
            {
                counts[k][warp] = static_cast<unsigned int>(__popc(mask));
            }
        }
        __syncthreads();
    }

    /// After count_warps: turn the per-warp counts into exclusive prefixes over the warps and store where each plane's
    /// bytes of this block start (`plane_base[k]`, from the start of the segment's packed data), so the per-plane loop
    /// below is one ballot and shared memory reads instead of a loop over the warps and two global loads.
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

    /// The rank of this thread's group among the block's groups with cls > k (needs prepare_planes).
    template<int Bits>
    __device__ __forceinline__ unsigned int block_rank(const warp_counts<Bits>& prefix, const int k, const int cls)
    {
        const int warp = static_cast<int>(threadIdx.x) / 32;
        const int lane = static_cast<int>(threadIdx.x) % 32;
        const unsigned int mask = __ballot_sync(0xffffffffu, cls > k);
        return static_cast<unsigned int>(__popc(mask & ((1u << lane) - 1u))) + prefix[k][warp];
    }

    template<typename T>
    __global__ void scatter_kernel(
        const uint8_t* __restrict__ d_input,
        uint8_t* __restrict__ d_output,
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
        const size_t length = segs.bytes(s);
        const shape<T> sh(length);
        const uint8_t* in = d_input + segs.offset(s);
        uint8_t* out = d_output + segs.offset(s);
        const plane_offsets<bits> planes{scan, s, max_blocks};
        const size_t plane_bytes = planes.plane_bytes();
        const size_t packed = sh.groups + plane_bytes + (length - sh.body);
        const size_t padded = (packed + sizeof(T) - 1) / sizeof(T) * sizeof(T);
        const bool stored = padded >= length;
        if (blockIdx.x == 0 && threadIdx.x == 0)
        {
            packed_lengths[s] = stored ? length : padded;
        }
        if (stored)
        {
            copy_block(in, out, length, sh);
            return;
        }
        if (blockIdx.x == 0)
        {
            uint8_t* tail = out + sh.groups + plane_bytes;
            for (size_t i = threadIdx.x; i < padded - sh.groups - plane_bytes; i += s_threads)
            {
                tail[i] = sh.body + i < length ? in[sh.body + i] : uint8_t{0};
            }
        }
        const size_t first_group = static_cast<size_t>(blockIdx.x) * s_threads;
        if (first_group >= sh.groups)
        {
            return; // uniform across the block, before any barrier
        }

        const size_t group = first_group + threadIdx.x;
        const bool valid = group < sh.groups;
        cuda::std::array<T, s_group> values{};
        int cls = 0;
        if (valid)
        {
            const T* source = reinterpret_cast<const T*>(in) + group * s_group;
            T any = 0;
#pragma unroll
            for (int e = 0; e < s_group; ++e)
            {
                values[e] = source[e];
                any |= values[e];
            }
            cls = bit_length(any);
        }
        count_warps<bits>(counts, cls);
        prepare_planes<bits>(counts, plane_base, planes, sh.groups);

#pragma unroll
        for (int k = 0; k < bits; ++k)
        {
            const unsigned int rank = block_rank<bits>(counts, k, cls);
            if (cls > k)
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

    /// The codec blocks of segment s (one thread per segment): block j of the segment is entry first_block[s] + j.
    __global__ void split_kernel(
        uint8_t* __restrict__ d_output,
        const plugin::segments segs,
        const size_t* __restrict__ packed_lengths,
        const size_t block_size,
        const size_t* __restrict__ first_block,
        void** __restrict__ block_ptrs,
        size_t* __restrict__ block_bytes)
    {
        const size_t s = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (s >= segs.count)
        {
            return;
        }
        const size_t length = segs.bytes(s);
        const size_t packed = packed_lengths[s];
        const size_t blocks = (length + block_size - 1) / block_size;
        size_t step = block_size;
        if (packed != length)
        {
            step = ((packed + blocks - 1) / blocks + 7) / 8 * 8;
            step = step < block_size ? step : block_size;
        }
        uint8_t* out = d_output + segs.offset(s);
        for (size_t j = 0; j < blocks; ++j)
        {
            const size_t begin = j * step < packed ? j * step : packed;
            const size_t end = begin + step < packed ? begin + step : packed;
            block_ptrs[first_block[s] + j] = out + begin;
            block_bytes[first_block[s] + j] = end - begin;
        }
    }

    template<typename T>
    __global__ void gather_kernel(
        const uint8_t* __restrict__ d_input,
        uint8_t* __restrict__ d_output,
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
        const size_t length = segs.bytes(s);
        const shape<T> sh(length);
        const uint8_t* in = d_input + segs.offset(s);
        uint8_t* out = d_output + segs.offset(s);
        if (packed_lengths[s] == length)
        {
            copy_block(in, out, length, sh);
            return;
        }
        const plane_offsets<bits> planes{scan, s, max_blocks};
        const size_t plane_bytes = planes.plane_bytes();
        if (blockIdx.x == 0)
        {
            const uint8_t* tail = in + sh.groups + plane_bytes;
            for (size_t i = sh.body + threadIdx.x; i < length; i += s_threads)
            {
                out[i] = tail[i - sh.body];
            }
        }
        const size_t first_group = static_cast<size_t>(blockIdx.x) * s_threads;
        if (first_group >= sh.groups)
        {
            return; // uniform across the block, before any barrier
        }

        const size_t group = first_group + threadIdx.x;
        const bool valid = group < sh.groups;
        int cls = 0;
        if (valid)
        {
            cls = in[group];
            cls = cls < bits ? cls : bits;
        }
        count_warps<bits>(counts, cls);
        prepare_planes<bits>(counts, plane_base, planes, sh.groups);

        // Every plane byte is loaded before any is used, so the loads are in flight together rather than one memory
        // latency per plane.
        cuda::std::array<uint8_t, bits> bytes{};
#pragma unroll
        for (int k = 0; k < bits; ++k)
        {
            const unsigned int rank = block_rank<bits>(counts, k, cls);
            if (cls > k)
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

    /// Where forward writes the codec block layout (all null: not wanted).
    struct block_layout
    {
        size_t block_size = 0;
        const size_t* first_block = nullptr;
        void** ptrs = nullptr;
        size_t* bytes = nullptr;
    };

    template<typename T>
    cudaError_t launch_planepack(
        const uint8_t* d_input,
        uint8_t* d_output,
        const plugin::segments& segs,
        const size_t max_length,
        const bool forward,
        size_t* packed_lengths,
        const block_layout& layout,
        cudaStream_t stream)
    {
        constexpr int bits = sizeof(T) * 8;
        const size_t max_blocks = plugin::blocks_for(max_length / sizeof(T) / s_group, s_threads);
        // counts[count][bits][max_blocks] plus one trailing zero, so the exclusive scan's last entry is the total.
        const size_t entries = segs.count * bits * max_blocks + 1;

        size_t scan_bytes = 0;
        cudaError_t err = cub::DeviceScan::ExclusiveSum(
            nullptr,
            scan_bytes,
            static_cast<unsigned long long*>(nullptr),
            static_cast<unsigned long long*>(nullptr),
            entries,
            stream);
        if (err != cudaSuccess)
        {
            return err;
        }
        const size_t array_bytes = entries * sizeof(unsigned long long);
        void* temp = nullptr;
        err = cudaMallocAsync(&temp, 2 * array_bytes + scan_bytes, stream);
        if (err != cudaSuccess)
        {
            return err;
        }
        auto* counts = static_cast<unsigned long long*>(temp);
        auto* scan = counts + entries;
        void* scan_temp = scan + entries;

        const unsigned int blocks = static_cast<unsigned int>(max_blocks);
        err = cudaMemsetAsync(counts, 0, array_bytes, stream);
        if (err == cudaSuccess)
        {
            err = plugin::for_each_slice(
                segs.count,
                [&](const size_t first, const unsigned int n)
                {
                    if (forward)
                    {
                        count_kernel<T, true><<<dim3(blocks, n), s_threads, 0, stream>>>(
                            d_input,
                            d_output,
                            segs,
                            first,
                            packed_lengths,
                            counts,
                            max_blocks);
                    }
                    else
                    {
                        count_kernel<T, false><<<dim3(blocks, n), s_threads, 0, stream>>>(
                            d_input,
                            d_output,
                            segs,
                            first,
                            packed_lengths,
                            counts,
                            max_blocks);
                    }
                });
        }
        if (err == cudaSuccess)
        {
            err = cub::DeviceScan::ExclusiveSum(scan_temp, scan_bytes, counts, scan, entries, stream);
        }
        if (err == cudaSuccess)
        {
            err = plugin::for_each_slice(
                segs.count,
                [&](const size_t first, const unsigned int n)
                {
                    if (forward)
                    {
                        scatter_kernel<T><<<dim3(blocks, n), s_threads, 0, stream>>>(
                            d_input,
                            d_output,
                            segs,
                            first,
                            scan,
                            max_blocks,
                            packed_lengths);
                    }
                    else
                    {
                        gather_kernel<T><<<dim3(blocks, n), s_threads, 0, stream>>>(
                            d_input,
                            d_output,
                            segs,
                            first,
                            scan,
                            max_blocks,
                            packed_lengths);
                    }
                });
        }
        if (err == cudaSuccess && forward && layout.ptrs != nullptr)
        {
            const auto grid = static_cast<unsigned int>(plugin::blocks_for(segs.count, s_threads));
            split_kernel<<<grid, s_threads, 0, stream>>>(
                d_output,
                segs,
                packed_lengths,
                layout.block_size,
                layout.first_block,
                layout.ptrs,
                layout.bytes);
            err = cudaGetLastError();
        }
        const cudaError_t free_err = cudaFreeAsync(temp, stream);
        if (err != cudaSuccess)
        {
            return err;
        }
        return free_err;
    }

    cudaError_t run_planepack(
        const uint8_t* d_input,
        uint8_t* d_output,
        const size_t* d_offsets,
        const size_t* d_lengths,
        const size_t count,
        const size_t max_length,
        const size_t type_size,
        const bool forward,
        size_t* packed_lengths,
        const block_layout& layout,
        cudaStream_t stream)
    {
        if (count == 0)
        {
            return cudaSuccess;
        }
        if (d_offsets == nullptr || d_lengths == nullptr || packed_lengths == nullptr)
        {
            return cudaErrorInvalidValue;
        }
        if (layout.ptrs != nullptr &&
            (layout.block_size == 0 || layout.first_block == nullptr || layout.bytes == nullptr))
        {
            return cudaErrorInvalidValue;
        }
        const plugin::segments segs{d_offsets, d_lengths, count};
        switch (type_size)
        {
        case 1:
            return launch_planepack<uint8_t>(
                d_input,
                d_output,
                segs,
                max_length,
                forward,
                packed_lengths,
                layout,
                stream);
        case 2:
            return launch_planepack<uint16_t>(
                d_input,
                d_output,
                segs,
                max_length,
                forward,
                packed_lengths,
                layout,
                stream);
        case 4:
            return launch_planepack<uint32_t>(
                d_input,
                d_output,
                segs,
                max_length,
                forward,
                packed_lengths,
                layout,
                stream);
        case 8:
            return launch_planepack<uint64_t>(
                d_input,
                d_output,
                segs,
                max_length,
                forward,
                packed_lengths,
                layout,
                stream);
        default:
            return cudaErrorInvalidValue;
        }
    }
} // namespace

// ##########################################################################
// C-/C++-API exports
//
// planepack changes the length of the data, so it has its own entry points instead of the shared filter signature:
// segment s is d_lengths[s] bytes (unpacked) at d_offsets[s] of both buffers; d_packed_lengths[s] is the packed
// length, written by forward and read by backward. Segments must be 256-byte aligned (the batch buffers are).
// Forward with d_block_ptrs != nullptr also writes the codec block layout (see split_kernel): segment s owns the
// ceil(d_lengths[s] / block_size) entries from d_first_block[s] of d_block_ptrs (into d_output) / d_block_bytes.
// ##########################################################################

extern "C"
{
    PLUGIN_EXPORT cudaError_t run_planepack_forward_segments(
        const uint8_t* d_input,
        uint8_t* d_output,
        const size_t* d_offsets,
        const size_t* d_lengths,
        size_t count,
        size_t max_length,
        size_t type_size,
        size_t* d_packed_lengths,
        size_t block_size,
        const size_t* d_first_block,
        void** d_block_ptrs,
        size_t* d_block_bytes,
        cudaStream_t stream)
    {
        return run_planepack(
            d_input,
            d_output,
            d_offsets,
            d_lengths,
            count,
            max_length,
            type_size,
            /*forward=*/true,
            d_packed_lengths,
            block_layout{block_size, d_first_block, d_block_ptrs, d_block_bytes},
            stream);
    }

    PLUGIN_EXPORT cudaError_t run_planepack_backward_segments(
        const uint8_t* d_input,
        uint8_t* d_output,
        const size_t* d_offsets,
        const size_t* d_lengths,
        size_t count,
        size_t max_length,
        size_t type_size,
        const size_t* d_packed_lengths,
        cudaStream_t stream)
    {
        return run_planepack(
            d_input,
            d_output,
            d_offsets,
            d_lengths,
            count,
            max_length,
            type_size,
            /*forward=*/false,
            const_cast<size_t*>(d_packed_lengths),
            block_layout{},
            stream);
    }

} // extern "C"
