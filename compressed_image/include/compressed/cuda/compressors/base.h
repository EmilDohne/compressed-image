/*
Entry point for the various compressors of nvcomp
*/

#pragma once

#include <array>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <variant>
#include <cstddef>
#include <vector>
#include <cstring>
#include <numeric>
#include <algorithm>
#include <execution>
#include <future>

#include <nvcomp.h>
#include <nvcomp/lz4.h>
#include <nvcomp/cascaded.h>
#include <nvcomp/deflate.h>
#include <nvcomp/gdeflate.h>
#include <nvcomp/gzip.h>
#include <nvcomp/snappy.h>
#include <nvcomp/zstd.h>

#include "compressed/macros.h"
#include "compressed/constants.h"
#include "compressed/enums.h"

#include "compressed/cuda/memory.h"
#include "compressed/cuda/compressors/util.h"
#include "compressed/cuda/cuda_hook.h"
#include "compressed/cuda/gather.h"
#include "compressed/cuda/gpu.h"
#include "compressed/cuda/filters/filter.h"


namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        struct gpu_filter;
        /// \brief compression options for the various nvcomp compressors.
        using compression_options = std::variant<
            nvcompBatchedLZ4CompressOpts_t,
            nvcompBatchedCascadedCompressOpts_t,
            nvcompBatchedDeflateCompressOpts_t,
            nvcompBatchedGdeflateCompressOpts_t,
            nvcompBatchedGzipCompressOpts_t,
            nvcompBatchedSnappyCompressOpts_t,
            nvcompBatchedZstdCompressOpts_t
        >;

        /// \brief decompression options for the various nvcomp compressors.
        using decompression_options = std::variant<
            nvcompBatchedLZ4DecompressOpts_t,
            nvcompBatchedCascadedDecompressOpts_t,
            nvcompBatchedDeflateDecompressOpts_t,
            nvcompBatchedGdeflateDecompressOpts_t,
            nvcompBatchedGzipDecompressOpts_t,
            nvcompBatchedSnappyDecompressOpts_t,
            nvcompBatchedZstdDecompressOpts_t
        >;

        /// \brief Compression context for nvcomp/cuda based compression and decompression.
        ///
        /// Similar in scope to a `blosc2_context` struct but instead holds gpu-specific information.
        struct nvcomp_context
        {
            /// The options to use for compression
            compression_options comp_options{};

            /// The options to use for decompression
            decompression_options decomp_options{};

            /// The block size used for compression. All blocks will have this size except for the last one which may
            /// be smaller. The input is split into this many blocks. If the requested block size exceeds what the
            /// compressor allows, it is internally reduced. A typical recommended value is 65536 (2^16).
            size_t block_size = s_default_block_bytes;

            /// The compression codec to be used. Must be one of the GPU codecs to be valid.
            NAMESPACE_COMPRESSED_IMAGE::enums::codec codec{};

            /// The GPU device to use for compression/decompression.
            int gpu_device = 0;

            /// The scanline width (row stride) of the data in elements. Forwarded to 2D-aware
            /// filters (e.g. delta / bytedelta row reset) so they can restart prediction at row
            /// boundaries. A value of 0 disables row-aware behaviour (filters treat the whole
            /// chunk as a single 1D stream, matching the legacy behaviour). Stored alongside the
            /// chunk so the backward pipeline reconstructs with the exact same segmentation.
            size_t row_stride = 0;
        };


        /// A single compressed chunk holding a collection of blocks inside it. Similar to a blosc2 chunk but instead
        /// of being stored as a single chunk
        ///
        /// .. note::
        ///		The block sizes of the chunk will always be equal to `max_block_size` except for the last block which
        ///		may be smaller.
        template <typename T>
        struct compressed_chunk
        {
            /// \brief The compressed data, stored on device as a std::vector.
            cuda_device_buffer_async<std::byte> compressed_data;

            /// \brief The compressed size of each block in bytes.
            std::vector<size_t> compressed_block_sizes{};

            /// \brief The uncompressed block sizes of all the blocks inside. Expressed as bytes.
            std::vector<size_t> uncompressed_block_sizes{};

            /// \brief The compression context used for compression/decompression. Once set this may not be modified.
            nvcomp_context context{};

            std::vector<gpu_filter> filters{};

            /// \brief Flag indicating if the entire chunk was filled with constant values
            std::optional<T> constant_value = std::nullopt;

            compressed_chunk() = default;

            compressed_chunk(
                cuda_device_buffer_async<std::byte> _compressed_data,
                std::vector<size_t> _comp_sizes,
                std::vector<size_t> _uncomp_sizes,
                nvcomp_context ctx,
                std::vector<gpu_filter> _filters,
                std::optional<T> _chunk_constant)
                :
                compressed_data(std::move(_compressed_data)),
                compressed_block_sizes(std::move(_comp_sizes)),
                uncompressed_block_sizes(std::move(_uncomp_sizes)),
                context(std::move(ctx)),
                filters(std::move(_filters)),
                constant_value(_chunk_constant)
            {
            }

            compressed_chunk(const compressed_chunk&) = delete;
            compressed_chunk& operator=(const compressed_chunk&) = delete;
            compressed_chunk(compressed_chunk&&) noexcept = default;
            compressed_chunk& operator=(compressed_chunk&&) noexcept = default;

            /// \brief Create an independent copy of this chunk.
            ///
            /// Copy construction is deleted because the chunk owns a device allocation; this named
            /// method makes the cost explicit. The compressed bytes are duplicated with a
            /// device-to-device memcpy, everything else is plain host data.
            [[nodiscard]] compressed_chunk clone() const
            {
                return compressed_chunk(
                    this->compressed_data.clone(),
                    this->compressed_block_sizes,
                    this->uncompressed_block_sizes,
                    this->context,
                    this->filters,
                    this->constant_value
                );
            }

            [[nodiscard]] size_t csize() const
            {
                return this->compressed_data.bytes();
            }

            [[nodiscard]] size_t size() const
            {
                return this->byte_size() / sizeof(T);
            }

            [[nodiscard]] size_t byte_size() const
            {
                return std::accumulate(uncompressed_block_sizes.begin(), uncompressed_block_sizes.end(), size_t{0});
            }

            [[nodiscard]] inline size_t max_block_size() const
            {
                if (uncompressed_block_sizes.empty())
                    return 0;

                return uncompressed_block_sizes.at(0);
            }
        };


        namespace detail
        {
            /// \brief base cuda-based compressor base that provides utility functions for the various compressor implementations
            ///
            /// Note: we use blosc2 terminology for a lot of these calls i.e. what nvcomp may call 'chunks' we call blocks
            ///		  as each unit we are compressing is already a chunk. This gives us the same 3D data structure where
            ///		  we cascade from channel -> chunks -> blocks. Unlike with blosc2 the blocks here are transparent to us
            ///		  but we hide them from the call site
            ///
            /// When re-implementing this for different compression procedures, one needs to implement:
            ///
            /// - codec							<-- The codec associated with this compressor
            /// - default_compression_opts		<-- Default compression options
            /// - default_decompression_opts	<-- Default decompression options
            /// - get_temp_bytes				<-- The number of scratch bytes required for compression/decompression
            /// - block_max_compressed_size		<-- The max block size of a compressed block, given the compression opts
            /// - max_block_size				<-- The overall max (uncompressed) size a block may have.
            /// - compression_impl				<-- The implementation of the compression procedure
            /// - decompression_impl			<-- The implementation of the decompression procedure
            template <typename T>
            struct compressor
            {
                virtual std::vector<gpu_filter> get_default_filters() const
                {
                    // predictor -> fold the sign (zigzag / signmag) -> [2D reorder] -> bit planes. signmag keeps the
                    // trailing zero bits of residuals zero (data converted from a narrower type); zigzag is better where
                    // there are none. The 2D stages (med predictor, hilbert reorder) only pay off with codecs whose match
                    // finder and entropy stage exploit them: zstd and snappy gain 6-10%, nvcomp's lz4 / deflate /
                    // gdeflate (in their default high-throughput modes) lose, so those keep the 1D pipeline.
                    using enum cuda::enums::filter;
                    const bool two_d = this->codec() == NAMESPACE_COMPRESSED_IMAGE::enums::codec::zstd_gpu
                                       || this->codec() == NAMESPACE_COMPRESSED_IMAGE::enums::codec::snappy_gpu;
                    std::vector<gpu_filter> filters;
                    if constexpr (!std::is_integral_v<T>)
                    {
                        filters.push_back(gpu_filter{fmap});
                    }
                    filters.push_back(gpu_filter{two_d ? med : delta});
                    if constexpr (sizeof(T) == 1 || (!std::is_integral_v<T> && sizeof(T) == 2))
                    {
                        filters.push_back(gpu_filter{zigzag});
                    }
                    else
                    {
                        filters.push_back(gpu_filter{signmag});
                    }
                    if (two_d)
                    {
                        filters.push_back(gpu_filter{hilbert});
                    }
                    filters.push_back(gpu_filter{bitshuffle});
                    return filters;
                }

                virtual ~compressor() = default;

                /// \brief Compress a CPU buffer into a compressed chunk using CUDA.
                ///
                /// This function transfers the input data to the specified CUDA device, splits it
                /// into fixed-size blocks, compresses each block asynchronously, and copies the
                /// compressed results back to host memory. The compression is performed using
                /// the algorithm configured by \p context.
                ///
                /// \param data        The input data buffer to compress (host memory).
                /// \param context	   The compression/decompression context used for the generated blocks.
                /// \param _filters     The filters to apply to the data before compression.
                ///
                /// \return A \c compressed_chunk containing the compressed blocks, their sizes,
                ///         and codec metadata describing the compression algorithm used.
                ///
                /// \throws std::bad_variant_access  If the provided \p options are not valid for
                ///                                  the current compression algorithm.
                /// \throws std::runtime_error       If any CUDA memory allocation, copy, or kernel
                ///                                  execution fails.
                ///
                /// \note Compression uses asynchronous CUDA operations with per-thread streams and
                ///       memory pooling. Data is synchronized before returning, but overlapping
                ///       work on other streams may proceed concurrently.
                compressed_chunk<T> compress(std::span<const T> data,
                                             nvcomp_context context,
                                             std::optional<std::vector<gpu_filter>> _filters = std::nullopt) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();

                    std::vector<gpu_filter> filters = _filters.value_or(this->get_default_filters());
                    context.block_size = this->fit_block_size(context.block_size);
                    const size_t num_blocks = (data.size() * sizeof(T) + context.block_size - 1) / context.block_size;

                    // ##################################################################################
                    // empty chunk optimizations
                    // ##################################################################################
                    std::optional<T> chunk_constant = std::nullopt;

                    if (!data.empty())
                    {
                        _COMPRESSED_PROFILE_SCOPE("chunk_constant");
                        if (is_constant(data))
                        {
                            chunk_constant = data[0];
                        }
                    }

                    if (chunk_constant.has_value())
                    {
                        auto block_sizes = this->generate_block_sizes(
                            data.size() * sizeof(T),
                            context.block_size,
                            num_blocks
                        );

                        return compressed_chunk<T>(
                            cuda_device_buffer_async<std::byte>{},
                            // Empty device buffer
                            std::vector<size_t>(num_blocks, 0),
                            // 0 bytes compressed per block
                            std::move(block_sizes),
                            std::move(context),
                            std::move(filters),
                            chunk_constant // Pass the constant value
                        );
                    }

                    // ##################################################################################
                    // Set up device uncompressed memory
                    // ##################################################################################
                    device_guard guard(context.gpu_device);
                    cuda_api::instance().set_mem_pool_size(context.gpu_device);

                    auto block_sizes = this->generate_block_sizes(
                        data.size() * sizeof(T),
                        context.block_size,
                        num_blocks
                    );

                    auto device_uncompressed_data = make_device_buffer_async<T>(data.size());
                    cuda_api::instance().memcpy_async(
                        device_uncompressed_data.get_raw(),
                        static_cast<const void*>(data.data()),
                        device_uncompressed_data.bytes(),
                        cudaMemcpyHostToDevice
                    );

                    // ##################################################################################
                    // Apply Forward Filter Pipeline (if any)
                    // ##################################################################################

                    // The pipeline ping-pongs between the upload buffer and this one, so the result lands in either.
                    cuda_device_buffer_async<T> device_filtered_data;
                    const void* active_uncompressed_buffer = device_uncompressed_data.get_raw();

                    if (!filters.empty())
                    {
                        device_filtered_data = make_device_buffer_async<T>(data.size());

                        active_uncompressed_buffer = cuda::apply_forward_pipeline<T>(
                            filters,
                            device_uncompressed_data.get_raw(),
                            device_filtered_data.get_raw(),
                            device_uncompressed_data.bytes(),
                            context.row_stride
                        );
                    }

                    auto device_block_pointers = compressor::generate_device_block_pointers(
                        active_uncompressed_buffer,
                        context.block_size,
                        num_blocks
                    );

                    auto device_block_sizes = cuda_device_buffer_async<size_t>::from_host(block_sizes);

                    // ##################################################################################
                    // Set up device temporary compressed memory
                    // ##################################################################################

                    auto max_block_compressed_size = this->block_max_compressed_size(
                        context.block_size,
                        context.comp_options
                    );

                    auto temp_compressed_buffer = make_device_buffer_async<std::byte>(
                        num_blocks * max_block_compressed_size
                    );
                    std::byte* base_device_ptr = temp_compressed_buffer.get();

                    std::vector<void*> host_compressed_ptrs(num_blocks);
                    for (size_t i = 0; i < num_blocks; ++i)
                    {
                        host_compressed_ptrs[i] = static_cast<void*>(base_device_ptr + (i * max_block_compressed_size));
                    }

                    auto device_compressed_ptrs = cuda_device_buffer_async<void*>::from_host(host_compressed_ptrs);

                    // ##################################################################################
                    // Set up scratch buffer
                    // ##################################################################################
                    auto device_temp_compression_buffer = this->generate_temp_buffer(
                        context.block_size,
                        num_blocks,
                        context.comp_options
                    );

                    // ##################################################################################
                    // Call the compression routine
                    // ##################################################################################
                    auto device_compressed_bytes = make_device_buffer_async<size_t>(num_blocks);
                    auto device_statuses = make_device_buffer_async<nvcompStatus_t>(num_blocks);

                    this->compression_impl(
                        context.block_size,
                        num_blocks,
                        device_block_pointers,
                        device_block_sizes,
                        device_temp_compression_buffer,
                        device_compressed_ptrs,
                        device_compressed_bytes,
                        device_statuses,
                        context.comp_options
                    );

                    // ##################################################################################
                    // Copy sizes back to host & allocate flat fitted GPU buffer
                    // ##################################################################################
                    // Plain host vectors: these are a few hundred bytes, and a page-locked allocation/free per call
                    // costs far more than a pageable copy (and implicitly synchronizes other streams).
                    std::vector<size_t> host_compressed_sizes(num_blocks);
                    std::vector<nvcompStatus_t> host_statuses(num_blocks);
                    device_compressed_bytes.to_host(std::span<size_t>(host_compressed_sizes));
                    device_statuses.to_host(std::span<nvcompStatus_t>(host_statuses));

                    cuda_api::instance().stream_synchronize(cudaStreamPerThread);

                    this->validate_per_block_statuses(host_statuses);

                    // Compute tracking offsets and total required memory size (Prefix Sum)
                    size_t total_fitted_bytes = 0;
                    std::vector<size_t> host_block_offsets(num_blocks);

                    for (size_t i = 0; i < num_blocks; ++i)
                    {
                        host_block_offsets[i] = total_fitted_bytes;
                        total_fitted_bytes += host_compressed_sizes[i];
                    }

                    // Allocate ONE single, tightly fitted GPU buffer for output
                    auto fitted_device_buffer = make_device_buffer_async<std::byte>(total_fitted_bytes);
                    std::byte* dest_base_ptr = fitted_device_buffer.get();

                    // Parallel device-to-device streaming memcpys
                    for (size_t i = 0; i < num_blocks; ++i)
                    {
                        const size_t actual_size = host_compressed_sizes[i];
                        if (actual_size == 0) continue;

                        const auto* src_ptr = static_cast<void*>(base_device_ptr + (i * max_block_compressed_size));
                        auto* dst_ptr = static_cast<void*>(dest_base_ptr + host_block_offsets[i]);

                        cuda_api::instance().memcpy_async(
                            dst_ptr,
                            src_ptr,
                            actual_size,
                            cudaMemcpyDeviceToDevice
                        );
                    }

                    // ##################################################################################
                    // Finalize async work
                    // ##################################################################################
                    cuda_api::instance().stream_synchronize(cudaStreamPerThread);

                    return compressed_chunk<T>(
                        std::move(fitted_device_buffer),
                        std::move(host_compressed_sizes),
                        std::move(block_sizes),
                        std::move(context),
                        filters,
                        std::nullopt

                    );
                };


                /// \brief Compress several inputs (e.g. every channel of an image band) with batched nvcomp calls.
                ///
                /// Produces exactly the chunks `compress` would produce for each input - nvcomp compresses every
                /// block independently, so the bytes are identical - but launches one nvcomp call per sub-batch
                /// over all of its blocks, with one scratch buffer and one synchronization, instead of one call,
                /// one ~420 MB (zstd) scratch buffer and several synchronizations per input. A single input only
                /// has a few dozen blocks, far too few to fill a GPU.
                ///
                /// \param inputs          The buffers to compress (host memory).
                /// \param context         The compression context, shared by all inputs.
                /// \param max_batch_bytes Upper bound for the inputs combined into one nvcomp call, 0 for the
                ///                        codec's own `batch_bytes()`. Bounds the device memory of a call (about
                ///                        2x this plus the worst-case output plus the codec scratch).
                /// \param _filters        The filters to apply, the per-type defaults if not given.
                ///
                /// \return One chunk per input, in input order.
                std::vector<compressed_chunk<T>> compress_batch(
                    std::span<const std::span<const T>> inputs,
                    nvcomp_context context,
                    size_t max_batch_bytes = 0,
                    std::optional<std::vector<gpu_filter>> _filters = std::nullopt) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    if (max_batch_bytes == 0)
                    {
                        max_batch_bytes = env_batch_bytes("COMPRESSED_GPU_COMPRESS_BATCH_MB", this->batch_bytes());
                    }

                    std::vector<gpu_filter> filters = _filters.value_or(this->get_default_filters());
                    context.block_size = this->fit_block_size(context.block_size);
                    std::vector<compressed_chunk<T>> out(inputs.size());

                    // Empty inputs take the same short-cut as `compress`; constant ones are found inside the batches
                    // (see compress_group), where the scan overlaps the other lane's gpu work.
                    std::vector<size_t> pending;
                    for (size_t i = 0; i < inputs.size(); ++i)
                    {
                        if (inputs[i].empty())
                        {
                            out[i] = this->compress(inputs[i], context, filters);
                            continue;
                        }
                        pending.push_back(i);
                    }

                    this->compress_groups(inputs, pending, context, filters, max_batch_bytes, out, cudaMemcpyHostToDevice);
                    return out;
                }

                /// \brief Compress inputs that already live in device memory (e.g. render output) in batched calls.
                ///
                /// Same chunks as the host overload, except that the constant-chunk shortcut is not taken (the data
                /// is not host-readable); such chunks are compressed normally, stay tiny and decode identically.
                ///
                /// \param inputs  Device buffers to compress; they are only read.
                /// \param context The compression context, shared by all inputs.
                /// \param stream  If given, the inputs are read only after all work already enqueued on this stream
                ///                (e.g. the kernel producing them). Compression still returns once done: laying out
                ///                the output needs the compressed sizes on the host.
                std::vector<compressed_chunk<T>> compress_batch(
                    std::span<const device_span<const T>> inputs,
                    nvcomp_context context,
                    std::optional<cudaStream_t> stream = std::nullopt,
                    size_t max_batch_bytes = 0,
                    std::optional<std::vector<gpu_filter>> _filters = std::nullopt) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    std::vector<gpu_filter> filters = _filters.value_or(this->get_default_filters());
                    context.block_size = this->fit_block_size(context.block_size);
                    if (max_batch_bytes == 0)
                    {
                        max_batch_bytes = this->batch_bytes();
                    }
                    device_guard guard(context.gpu_device);
                    if (stream)
                    {
                        cuda_api::instance().stream_wait_stream(cudaStreamPerThread, *stream);
                    }

                    // Spans over device memory: only ever passed on as pointers, never dereferenced on the host.
                    std::vector<std::span<const T>> views;
                    views.reserve(inputs.size());
                    std::vector<compressed_chunk<T>> out(inputs.size());
                    std::vector<size_t> pending;
                    for (size_t i = 0; i < inputs.size(); ++i)
                    {
                        views.emplace_back(inputs[i].data(), inputs[i].size());
                        if (inputs[i].empty())
                        {
                            out[i] = this->compress(std::span<const T>{}, context, filters);
                        }
                        else
                        {
                            pending.push_back(i);
                        }
                    }
                    this->compress_groups(views, pending, context, filters, max_batch_bytes, out, cudaMemcpyDeviceToDevice);
                    return out;
                }


                /// \brief Decompress a compressed_chunk directly into a preallocated CPU buffer.
                ///
                /// This function decompresses all blocks in \p chunk and writes the output
                /// sequentially into \p output. The caller must ensure that \p output is
                /// large enough to hold the full decompressed data.
                ///
                /// \param chunk     The compressed data (blocks + sizes).
                /// \param output    The preallocated span of memory where the uncompressed data
                ///                  will be written.
                ///
                /// \throws std::runtime_error on CUDA or nvCOMP failure.
                void decompress(const compressed_chunk<T>& chunk, std::span<T> output) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();

                    if (chunk.constant_value)
                    {
                        std::fill(
                            std::execution::par_unseq,
                            output.begin(),
                            output.end(),
                            chunk.constant_value.value()
                        );
                        return;
                    }
                    nvcomp_context context = chunk.context;

                    device_guard guard(context.gpu_device);
                    cuda_api::instance().set_mem_pool_size(context.gpu_device);

                    const size_t num_blocks = chunk.compressed_block_sizes.size();

                    // ##################################################################################
                    // Slice flat buffer pointers back out on the host via prefix tracking
                    // ##################################################################################
                    std::vector<const void*> host_compressed_ptrs(num_blocks);
                    size_t running_offset = 0;
                    const std::byte* base_compressed_ptr = chunk.compressed_data.get();

                    for (size_t i = 0; i < num_blocks; ++i)
                    {
                        host_compressed_ptrs[i] = static_cast<const void*>(base_compressed_ptr + running_offset);
                        running_offset += chunk.compressed_block_sizes[i];
                    }

                    auto device_compressed_ptrs = cuda_device_buffer_async<const void
                        *>::from_host(host_compressed_ptrs);
                    auto device_compressed_bytes = cuda_device_buffer_async<size_t>::from_host(
                        chunk.compressed_block_sizes
                    );

                    // ##################################################################################
                    // Allocate single contiguous device buffer for all output
                    // ##################################################################################
                    auto device_output = make_device_buffer_async<T>(output.size());

                    std::vector<void*> host_uncompressed_ptrs(num_blocks);
                    size_t offset_bytes = 0;
                    for (size_t i = 0; i < num_blocks; ++i)
                    {
                        host_uncompressed_ptrs[i] = reinterpret_cast<void*>(device_output.get() + (offset_bytes / sizeof
                            (T)));
                        offset_bytes += context.block_size;
                    }

                    auto device_uncompressed_ptrs = cuda_device_buffer_async<void*>::from_host(host_uncompressed_ptrs);
                    auto device_uncompressed_bytes = cuda_device_buffer_async<size_t>::from_host(
                        std::span<const size_t>(chunk.uncompressed_block_sizes)
                    );

                    // ##################################################################################
                    // Allocate scratch buffer for decompression
                    // ##################################################################################
                    auto device_temp = this->generate_temp_buffer(
                        context.block_size,
                        num_blocks,
                        context.decomp_options
                    );
                    auto device_statuses = make_device_buffer_async<nvcompStatus_t>(num_blocks);

                    // ##################################################################################
                    // Call algorithm-specific device decompression
                    // ##################################################################################
                    decompression_impl(
                        num_blocks,
                        device_compressed_ptrs,
                        device_compressed_bytes,
                        device_temp,
                        device_uncompressed_ptrs,
                        device_uncompressed_bytes,
                        device_statuses,
                        context.decomp_options
                    );

                    // ##################################################################################
                    // Apply Backward Filter Pipeline (if any)
                    // ##################################################################################

                    // The pipeline ping-pongs between the decompressed buffer and this one, so the result lands in
                    // either.
                    cuda_device_buffer_async<T> device_unfiltered_data;
                    const void* active_decompressed_buffer = device_output.get_raw();

                    if (!chunk.filters.empty())
                    {
                        device_unfiltered_data = make_device_buffer_async<T>(output.size());

                        active_decompressed_buffer = cuda::apply_backward_pipeline<T>(
                            chunk.filters,
                            device_output.get_raw(),
                            device_unfiltered_data.get_raw(),
                            device_output.bytes(), // Keep length in bytes!
                            chunk.context.row_stride
                        );
                    }

                    // ##################################################################################
                    // Copy result back to host
                    // ##################################################################################
                    cuda_api::instance().memcpy_async(
                        static_cast<void*>(output.data()),
                        active_decompressed_buffer,
                        device_output.bytes(),
                        cudaMemcpyDeviceToHost
                    );

                    std::vector<nvcompStatus_t> host_statuses(num_blocks);
                    device_statuses.to_host(std::span<nvcompStatus_t>(host_statuses));

                    cuda_api::instance().stream_synchronize(cudaStreamPerThread);

                    compressor<T>::validate_per_block_statuses(host_statuses);
                }

                /// \brief Decompress several chunks (e.g. every chunk of every channel of an image) in batched calls.
                ///
                /// Produces exactly what `decompress` would for each chunk, but runs one nvcomp call per sub-batch
                /// over all of its blocks - reading the compressed blocks straight from each chunk's device buffer -
                /// with one scratch buffer and one synchronization instead of one call and several syncs per chunk.
                /// Every chunk must have been compressed with this compressor's codec.
                ///
                /// \param chunks  The chunks to decompress.
                /// \param outputs One preallocated host span per chunk, each exactly the chunk's size.
                /// \param outputs_zeroed Every output already holds zero bytes (a freshly value-initialized vector):
                ///                       constant chunks whose value is all zero bits are then not written again.
                void decompress_batch(
                    std::span<const compressed_chunk<T>* const> chunks,
                    std::span<const std::span<T>> outputs,
                    const bool outputs_zeroed = false) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    std::vector<size_t> pending;
                    std::vector<size_t> constant;
                    for (size_t i = 0; i < chunks.size(); ++i)
                    {
                        if (chunks[i]->constant_value)
                        {
                            if (!(outputs_zeroed && zero_bits(*chunks[i]->constant_value)))
                            {
                                constant.push_back(i);
                            }
                        }
                        else if (!outputs[i].empty())
                        {
                            pending.push_back(i);
                        }
                    }

                    // Constant chunks are filled on the host while the gpu decompresses the others.
                    auto fills = std::async(
                        std::launch::async,
                        [&]()
                        {
                            std::for_each(
                                std::execution::par,
                                constant.begin(),
                                constant.end(),
                                [&](const size_t i)
                                {
                                    std::fill(outputs[i].begin(), outputs[i].end(), chunks[i]->constant_value.value());
                                }
                            );
                        }
                    );
                    try
                    {
                        this->decompress_groups(chunks, outputs, pending, cudaMemcpyDeviceToHost, true);
                    }
                    catch (...)
                    {
                        fills.wait();  // the fills reference `outputs`; never leave them running
                        throw;
                    }
                    fills.get();
                }

                /// \brief Decompress chunks straight into device memory, with no round trip through the host.
                ///
                /// \param chunks  The chunks to decompress, all compressed with this compressor's codec.
                /// \param outputs One device buffer per chunk, each exactly the chunk's size.
                /// \param stream  If given, the call is asynchronous: the work is ordered after everything already
                ///                enqueued on `stream`, and anything enqueued on `stream` afterwards sees the
                ///                finished outputs. Without it the call returns once the outputs are ready. Per-block
                ///                nvcomp statuses are only validated in the synchronous form.
                void decompress_batch(
                    std::span<const compressed_chunk<T>* const> chunks,
                    std::span<const device_span<T>> outputs,
                    std::optional<cudaStream_t> stream = std::nullopt) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    if (chunks.empty())
                    {
                        return;
                    }
                    device_guard guard(chunks.front()->context.gpu_device);
                    if (stream)
                    {
                        cuda_api::instance().stream_wait_stream(cudaStreamPerThread, *stream);
                    }

                    std::vector<std::span<T>> views;  // device memory, never dereferenced on the host
                    views.reserve(outputs.size());
                    std::vector<size_t> pending;
                    for (size_t i = 0; i < chunks.size(); ++i)
                    {
                        views.emplace_back(outputs[i].data(), outputs[i].size());
                        if (chunks[i]->constant_value)
                        {
                            fill_device(outputs[i].data(), outputs[i].size(), chunks[i]->constant_value.value());
                        }
                        else if (!outputs[i].empty())
                        {
                            pending.push_back(i);
                        }
                    }
                    this->decompress_groups(chunks, views, pending, cudaMemcpyDeviceToDevice, !stream.has_value());
                    if (stream)
                    {
                        cuda_api::instance().stream_wait_stream(*stream, cudaStreamPerThread);
                    }
                    else
                    {
                        cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                    }
                }

                /// \brief The codec associated with the compressor.
                [[nodiscard]] virtual NAMESPACE_COMPRESSED_IMAGE::enums::codec codec() const noexcept = 0;

                [[nodiscard]] virtual compression_options default_compression_opts() const noexcept = 0;

                [[nodiscard]] virtual decompression_options default_decompression_opts() const noexcept = 0;

                /// \brief The max block size allowed for a given compressor. Implementation defined.
                [[nodiscard]] virtual size_t max_block_size() const noexcept = 0;

                /// \brief Input bytes per batched nvcomp call (see compress_batch).
                ///
                /// Most codecs' scratch grows with the number of blocks in a call (deflate/gdeflate ~0.19 MB per
                /// 32 KB block, lz4 32 KB per block), so batches are kept small; codecs with a large fixed scratch
                /// (zstd) override this with a bigger batch.
                [[nodiscard]] virtual size_t batch_bytes() const noexcept
                {
                    return size_t{16} << 20;
                }

                /// \brief Fits the given `block_size` to be <= what the compressor allows.
                ///
                /// Additionally, ensures the block size aligns to T such that we can go back and forth from
                /// std::byte <-> T cleanly.
                [[nodiscard]] size_t fit_block_size(size_t block_size) const noexcept
                {
                    auto fitted = std::min(block_size, this->max_block_size());
                    fitted -= fitted % sizeof(T);
                    return fitted;
                };

            private
            :
                /// ##################################################################################
                /// Pure virtual function, dependent on compressor.
                /// ##################################################################################

                /// \brief Retrieve the number of temporary device bytes needed for the compression/decompression procedure
                ///
                /// \param block_size The block size of one of the sub-streams
                /// \param num_blocks The total number of blocks
                /// \param options	  The compression/decompression options for which to get the number of temporary
                ///					  bytes
                virtual size_t get_temp_bytes(
                    size_t block_size,
                    size_t num_blocks,
                    std::variant<compression_options, decompression_options> options
                ) const
                =
                0;

                /// \brief Retrieve the maximum size required for compressing a single block for the given options
                ///
                /// \param block_size The size of a single block
                /// \param options	  The compression options which are used for compression.
                virtual size_t block_max_compressed_size(size_t block_size, compression_options& options) const
                =
                0;


                /// \brief Call the underlying compression implementation of the set of blocks.
                ///
                /// All memory allocation needs to happen before this point, as this assumes all of these buffers have
                /// been allocated and filled
                ///
                /// \param block_size				The overall block size, all blocks except for the last should have
                ///									this size.
                /// \param num_blocks				The overall number of blocks
                /// \param uncompressed_block_ptrs	The pointers to the start of each uncompressed block
                /// \param uncompressed_block_sizes	The size of each uncompressed block
                /// \param scratch_space			The scratch bytes used by the compressor during compression.
                /// \param compressed_block_ptrs	To be filled out by the implementation, the pointers to the start
                ///									of each (preallocated) compressed block
                /// \param compressed_block_sizes	To be filled out by the implementation, the sizes of the compressed
                ///									blocks.
                /// \param block_statuses			The statuses per compressed block, these live on the GPU and must be
                ///									copied back for introspection.
                /// \param options					The compression options to use, must be valid for the current
                ///									compressor.
                virtual void compression_impl(
                    size_t block_size,
                    size_t num_blocks,
                    const cuda_device_buffer_async<void*>& uncompressed_block_ptrs,
                    const cuda_device_buffer_async<size_t>& uncompressed_block_sizes,
                    cuda_device_buffer_async<std::byte>& scratch_space,
                    cuda_device_buffer_async<void*>& compressed_block_ptrs,
                    cuda_device_buffer_async<size_t>& compressed_block_sizes,
                    cuda_device_buffer_async<nvcompStatus_t>& block_statuses,
                    const compression_options& options
                ) const
                =
                0;

                /// \brief Low-level device decompression implementation.
                ///
                /// This function should be implemented by the derived class for a specific
                /// compression algorithm (e.g., lz, zstd). It operates entirely on device
                /// memory and writes decompressed data into `uncompressed_block_ptrs`.
                ///
                /// \param num_blocks               The overall number of blocks
                /// \param compressed_block_ptrs    Device buffer containing pointers to compressed blocks.
                /// \param compressed_block_sizes   Device buffer containing sizes of compressed blocks.
                /// \param scratch_space            Temporary device buffer allocated for decompression.
                /// \param uncompressed_block_ptrs	The pointers to the start of each uncompressed block, filled out by
                ///									this function
                /// \param uncompressed_block_sizes	The size of each uncompressed block, filled out by this function.
                /// \param block_statuses			The statuses per compressed block, these live on the GPU and must be
                ///									copied back for introspection.
                /// \param options                  Algorithm-specific decompression options.
                virtual void decompression_impl(
                    size_t num_blocks,
                    const cuda_device_buffer_async<const void*>& compressed_block_ptrs,
                    const cuda_device_buffer_async<size_t>& compressed_block_sizes,
                    cuda_device_buffer_async<std::byte>& scratch_space,
                    cuda_device_buffer_async<void*>& uncompressed_block_ptrs,
                    cuda_device_buffer_async<size_t>& uncompressed_block_sizes,
                    cuda_device_buffer_async<nvcompStatus_t>& block_statuses,
                    const decompression_options& options
                ) const
                =
                0;

            private
            :
                /// ##################################################################################
                /// Generic functions across all compressors
                /// ##################################################################################


                /// \brief Validate all the errors per-block collected during compression/decompression and throw these
                ///		   as aggregated exception
                ///
                /// The statuses must already have been copied to the host after the stream was synchronized, as
                /// otherwise they are not yet guaranteed to be valid.
                ///
                /// \param statuses The per-block statuses, on the host.
                void validate_per_block_statuses(std::span<const nvcompStatus_t> statuses) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();

                    std::vector<std::string> error_messages;
                    for (size_t i = 0; i < statuses.size(); ++i)
                    {
                        if (statuses[i] != nvcompStatus_t::nvcompSuccess)
                        {
                            error_messages.emplace_back(
                                std::format(
                                    "block {} failed with nvcomp status: '{}'",
                                    i,
                                    cuda::util::status_t_to_string(statuses[i])
                                )
                            );
                        }
                    }

                    if (!error_messages.empty())
                    {
                        std::string joined_errors;
                        joined_errors.reserve(error_messages.size() * 64);

                        for (size_t j = 0; j < error_messages.size(); ++j)
                        {
                            joined_errors += error_messages[j];
                            if (j + 1 < error_messages.size())
                            {
                                joined_errors += '\n';
                            }
                        }

                        throw std::runtime_error(
                            std::format(
                                "compression/decompression failed for {} out of {} blocks:\n{}",
                                error_messages.size(),
                                statuses.size(),
                                joined_errors
                            )
                        );
                    }
                }


                /// ponytail: experiment knob (GPU tuning campaign), remove once batch sizes are settled.
                static size_t env_batch_bytes(const char* name, size_t fallback)
                {
                    const char* value = std::getenv(name);
                    return value && *value ? static_cast<size_t>(std::stoull(value)) << 20 : fallback;
                }

                /// \brief Batches in flight per device (lanes). Each lane holds its own codec scratch (~420 MB for zstd)
                /// plus about 3x its batch in device buffers; with two, one lane uploads and filters while the other's
                /// nvcomp kernels run.
                /// ponytail: experiment knob (GPU tuning campaign), settle the value once measured.
                static size_t num_lanes()
                {
                    static const size_t lanes = []
                    {
                        const char* value = std::getenv("COMPRESSED_GPU_LANES");
                        return std::clamp<size_t>(value && *value ? std::stoull(value) : 2, 1, 4);
                    }();
                    return lanes;
                }

                /// \brief Serializes the use of one lane (its staging slots and its share of device memory).
                static std::mutex& lane_mutex(const int device, const size_t lane)
                {
                    static std::array<std::array<std::mutex, 4>, 16> mutexes;
                    return mutexes[static_cast<size_t>(device) % 16][lane % 4];
                }

                /// \brief Split `pending` into batches of at most `max_batch_bytes` (by `bytes_of`).
                template <typename BytesOf>
                static std::vector<std::span<const size_t>> split_batches(
                    const std::vector<size_t>& pending, const size_t max_batch_bytes, BytesOf&& bytes_of)
                {
                    std::vector<std::span<const size_t>> batches;
                    size_t begin = 0;
                    while (begin < pending.size())
                    {
                        size_t end = begin;
                        size_t batch_bytes = 0;
                        while (end < pending.size() && (end == begin || batch_bytes + bytes_of(pending[end]) <= max_batch_bytes))
                        {
                            batch_bytes += bytes_of(pending[end]);
                            ++end;
                        }
                        batches.emplace_back(pending.data() + begin, end - begin);
                        begin = end;
                    }
                    return batches;
                }

                /// \brief Run `fn(batch, lane)` for every batch, spreading them over the device's lanes.
                ///
                /// Lane 0 runs on the calling thread, the others on short-lived threads (each with its own per-thread
                /// stream, which is what lets their copies and kernels overlap). Worker streams first wait for all
                /// work already enqueued on the caller's stream (e.g. kernels producing device inputs), and every batch
                /// synchronizes its own stream before returning, so callers see finished results.
                template <typename Fn>
                static void run_lanes(const int device, const size_t count, const bool allow_workers, Fn&& fn)
                {
                    const size_t lanes = allow_workers ? std::min(num_lanes(), count) : size_t{1};
                    std::atomic<size_t> next{0};
                    std::exception_ptr error;
                    std::mutex error_mutex;
                    auto fail = [&]
                    {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        if (!error)
                        {
                            error = std::current_exception();
                        }
                        next = count;
                    };
                    auto work = [&](const size_t lane)
                    {
                        try
                        {
                            for (size_t i = next++; i < count; i = next++)
                            {
                                std::lock_guard<std::mutex> lock(lane_mutex(device, lane));
                                fn(i, lane);
                            }
                        }
                        catch (...)
                        {
                            fail();
                        }
                    };
                    if (lanes <= 1)
                    {
                        work(0);
                    }
                    else
                    {
                        auto& api = cuda_api::instance();
                        cudaEvent_t ready = api.event_create();
                        api.event_record(ready, cudaStreamPerThread);
                        std::vector<std::thread> workers;
                        for (size_t lane = 1; lane < lanes; ++lane)
                        {
                            workers.emplace_back([&, lane]
                            {
                                try
                                {
                                    device_guard guard(device);
                                    cuda_api::instance().stream_wait_event(cudaStreamPerThread, ready);
                                    work(lane);
                                }
                                catch (...)
                                {
                                    fail();
                                }
                            });
                        }
                        work(0);
                        for (auto& worker : workers)
                        {
                            worker.join();
                        }
                        api.event_destroy(ready);
                    }
                    if (error)
                    {
                        std::rethrow_exception(error);
                    }
                }

                /// \brief Split `pending` into sub-batches of at most `max_batch_bytes` and compress each in one call.
                void compress_groups(
                    std::span<const std::span<const T>> inputs,
                    const std::vector<size_t>& pending,
                    const nvcomp_context& context,
                    std::vector<gpu_filter>& filters,
                    const size_t max_batch_bytes,
                    std::vector<compressed_chunk<T>>& out,
                    const cudaMemcpyKind upload_kind) const
                {
                    const auto batches = split_batches(pending, max_batch_bytes, [&](size_t i) { return inputs[i].size_bytes(); });
                    run_lanes(context.gpu_device, batches.size(), true, [&](const size_t b, const size_t lane)
                    {
                        this->compress_group(inputs, batches[b], context, filters, out, upload_kind, lane);
                    });
                }

                /// \brief Split `pending` into 64 MB sub-batches and decompress each in one call.
                ///
                /// Decompression has no large fixed scratch (unlike zstd compression), so the batch bounds device
                /// memory (about 2x the batch plus scratch per lane). 64 MB: zstd 3.3 -> 19.5 GB/s into device memory
                /// with two lanes (16 MB left the gpu idle between calls; 256 MB no faster). The asynchronous form (`validate` off,
                /// ordered on a user stream) stays on the calling thread's stream.
                void decompress_groups(
                    std::span<const compressed_chunk<T>* const> chunks,
                    std::span<const std::span<T>> outputs,
                    const std::vector<size_t>& pending,
                    const cudaMemcpyKind download_kind,
                    const bool validate) const
                {
                    static const size_t max_batch_bytes = env_batch_bytes("COMPRESSED_GPU_DECOMPRESS_BATCH_MB", size_t{64} << 20);
                    if (pending.empty())
                    {
                        return;
                    }
                    const auto batches = split_batches(pending, max_batch_bytes, [&](size_t i) { return outputs[i].size_bytes(); });
                    run_lanes(chunks[pending.front()]->context.gpu_device, batches.size(), validate, [&](const size_t b, const size_t lane)
                    {
                        this->decompress_group(chunks, outputs, batches[b], download_kind, validate, lane);
                    });
                }

                /// \brief Whether every element of `data` equals the first, bitwise (NaN payloads, +0.0 vs -0.0).
                ///
                /// All elements equal the first exactly when each equals its successor, so the buffer is compared
                /// against itself shifted by one element: one vectorized memcmp (stopping at the first difference)
                /// instead of one call per element, which ran at ~2.3 GB/s per core and was a third of the compress
                /// cpu time on sparse frames.
                static bool is_constant(std::span<const T> data)
                {
                    return data.size() < 2 || std::memcmp(data.data(), data.data() + 1, (data.size() - 1) * sizeof(T)) == 0;
                }

                /// \brief Whether every byte of `value` is zero (bitwise: -0.0 is not).
                static bool zero_bits(const T& value)
                {
                    const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
                    return std::all_of(bytes, bytes + sizeof(T), [](const unsigned char b) { return b == 0; });
                }

                /// \brief Fill `count` device elements with `value`.
                ///
                /// A memset when every byte of the value is the same (e.g. zero), otherwise one upload followed by
                /// doubling device-to-device copies (log2(count) calls, no kernel needed).
                static void fill_device(T* dst, const size_t count, const T& value)
                {
                    if (count == 0)
                    {
                        return;
                    }
                    const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
                    if (std::all_of(bytes, bytes + sizeof(T), [&](unsigned char b) { return b == bytes[0]; }))
                    {
                        cuda_api::instance().memset_async(dst, bytes[0], count * sizeof(T));
                        return;
                    }
                    cuda_api::instance().memcpy_async(dst, &value, sizeof(T), cudaMemcpyHostToDevice);
                    for (size_t filled = 1; filled < count; filled *= 2)
                    {
                        cuda_api::instance().memcpy_async(
                            dst + filled,
                            dst,
                            std::min(filled, count - filled) * sizeof(T),
                            cudaMemcpyDeviceToDevice
                        );
                    }
                }

                /// \brief Compress `inputs[indices]` in one nvcomp call, writing the chunks to `out[indices]`.
                void compress_group(
                    std::span<const std::span<const T>> inputs,
                    std::span<const size_t> indices,
                    const nvcomp_context& context,
                    std::vector<gpu_filter>& filters,
                    std::vector<compressed_chunk<T>>& out,
                    const cudaMemcpyKind upload_kind,
                    const size_t lane) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    // The caller holds `lane`'s mutex (see run_lanes), which bounds the batches in flight per device.
                    device_guard guard(context.gpu_device);

                    // Constant host inputs are stored as their value (the same short-cut as `compress`), checked here
                    // in parallel rather than up front so the scan overlaps the other lane's kernels.
                    std::vector<size_t> live;
                    if (upload_kind == cudaMemcpyHostToDevice)
                    {
                        std::vector<char> constant(indices.size());
                        std::vector<size_t> order(indices.size());
                        std::iota(order.begin(), order.end(), size_t{0});
                        std::for_each(std::execution::par, order.begin(), order.end(), [&](const size_t g)
                        {
                            constant[g] = is_constant(inputs[indices[g]]);
                        });
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto data = inputs[indices[g]];
                            if (!constant[g])
                            {
                                live.push_back(indices[g]);
                                continue;
                            }
                            const size_t num_bytes = data.size_bytes();
                            const size_t num_blocks = (num_bytes + context.block_size - 1) / context.block_size;
                            out[indices[g]] = compressed_chunk<T>(
                                cuda_device_buffer_async<std::byte>{},
                                std::vector<size_t>(num_blocks, 0),
                                this->generate_block_sizes(num_bytes, context.block_size, num_blocks),
                                context,
                                filters,
                                data[0]
                            );
                        }
                        indices = live;
                        if (indices.empty())
                        {
                            return;
                        }
                    }
                    cuda_api::instance().set_mem_pool_size(context.gpu_device);

                    // Inputs sit back to back in one device buffer. 256-byte aligned offsets keep every block start
                    // aligned for nvcomp whatever the input sizes.
                    constexpr size_t alignment = 256;
                    std::vector<size_t> offsets(indices.size());
                    size_t total_bytes = 0;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        offsets[g] = total_bytes;
                        total_bytes += (inputs[indices[g]].size_bytes() + alignment - 1) / alignment * alignment;
                    }

                    auto device_uncompressed = make_device_buffer_async<std::byte>(total_bytes);
                    cuda_device_buffer_async<std::byte> device_filtered;
                    if (!filters.empty())
                    {
                        device_filtered = make_device_buffer_async<std::byte>(total_bytes);
                    }
                    // Pageable inputs go up through the pinned staging slots; inputs that are already page-locked are
                    // copied by DMA straight from where they are.
                    const bool staged = upload_kind == cudaMemcpyHostToDevice && !std::all_of(
                        indices.begin(), indices.end(),
                        [&](const size_t i) { return cuda_api::instance().is_pinned_host_pointer(inputs[i].data()); });
                    if (staged)
                    {
                        std::vector<pinned_staging::piece> pieces(indices.size());
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto data = inputs[indices[g]];
                            pieces[g] = {offsets[g], reinterpret_cast<const std::byte*>(data.data()), data.size_bytes()};
                        }
                        pinned_staging::for_lane(context.gpu_device, lane).upload(
                            device_uncompressed.get(), total_bytes, pieces, cudaStreamPerThread);
                    }
                    else
                    {
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto data = inputs[indices[g]];
                            cuda_api::instance().memcpy_async(
                                device_uncompressed.get() + offsets[g],
                                data.data(),
                                data.size_bytes(),
                                upload_kind
                            );
                        }
                    }
                    // Every input is a segment of the batch buffer: one launch per filter covers them all, and the
                    // pipeline ping-pongs the whole batch, so every result lands in the same buffer.
                    std::byte* source = device_uncompressed.get();
                    if (!filters.empty())
                    {
                        std::vector<size_t> lengths(indices.size());
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            lengths[g] = inputs[indices[g]].size_bytes();
                        }
                        source = static_cast<std::byte*>(cuda::apply_forward_pipeline<T>(
                            filters,
                            device_uncompressed.get(),
                            device_filtered.get(),
                            segment_table(offsets, std::move(lengths)),
                            context.row_stride
                        ));
                    }
                    // Release whichever buffer the filters did not end in before the nvcomp call; stream-ordered, so
                    // this is safe with the filter kernels still in flight and frees a whole batch of device memory.
                    if (!filters.empty())
                    {
                        if (source == device_uncompressed.get())
                        {
                            device_filtered = {};
                        }
                        else
                        {
                            device_uncompressed = {};
                        }
                    }

                    // One block list over every input; blocks never straddle two inputs.
                    std::vector<std::vector<size_t>> block_sizes(indices.size());
                    std::vector<void*> host_block_ptrs;
                    std::vector<size_t> host_block_bytes;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        const size_t num_bytes = inputs[indices[g]].size_bytes();
                        const size_t num_blocks = (num_bytes + context.block_size - 1) / context.block_size;
                        block_sizes[g] = this->generate_block_sizes(num_bytes, context.block_size, num_blocks);
                        for (size_t j = 0; j < num_blocks; ++j)
                        {
                            host_block_ptrs.push_back(source + offsets[g] + j * context.block_size);
                            host_block_bytes.push_back(block_sizes[g][j]);
                        }
                    }
                    const size_t total_blocks = host_block_ptrs.size();

                    auto options = context.comp_options;
                    const size_t max_compressed = this->block_max_compressed_size(context.block_size, options);
                    auto temp_compressed = make_device_buffer_async<std::byte>(total_blocks * max_compressed);
                    std::vector<void*> host_compressed_ptrs(total_blocks);
                    for (size_t k = 0; k < total_blocks; ++k)
                    {
                        host_compressed_ptrs[k] = temp_compressed.get() + k * max_compressed;
                    }

                    auto device_block_ptrs = cuda_device_buffer_async<void*>::from_host(host_block_ptrs);
                    auto device_block_bytes = cuda_device_buffer_async<size_t>::from_host(host_block_bytes);
                    auto device_compressed_ptrs = cuda_device_buffer_async<void*>::from_host(host_compressed_ptrs);
                    auto scratch = this->generate_temp_buffer(context.block_size, total_blocks, context.comp_options);
                    auto device_compressed_bytes = make_device_buffer_async<size_t>(total_blocks);
                    auto device_statuses = make_device_buffer_async<nvcompStatus_t>(total_blocks);

                    this->compression_impl(
                        context.block_size,
                        total_blocks,
                        device_block_ptrs,
                        device_block_bytes,
                        scratch,
                        device_compressed_ptrs,
                        device_compressed_bytes,
                        device_statuses,
                        context.comp_options
                    );

                    std::vector<size_t> host_compressed_bytes(total_blocks);
                    std::vector<nvcompStatus_t> host_statuses(total_blocks);
                    device_compressed_bytes.to_host(std::span<size_t>(host_compressed_bytes));
                    device_statuses.to_host(std::span<nvcompStatus_t>(host_statuses));
                    cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                    this->validate_per_block_statuses(host_statuses);

                    // Compact each input's blocks into its own tightly sized buffer, as `compress` does, with all the
                    // block copies of the batch in one gather kernel (one call per block cost ~8 us of host time each).
                    std::vector<std::byte*> copy_dsts;
                    std::vector<const std::byte*> copy_srcs;
                    std::vector<size_t> copy_sizes;
                    copy_dsts.reserve(total_blocks);
                    copy_srcs.reserve(total_blocks);
                    copy_sizes.reserve(total_blocks);
                    size_t block = 0;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        const size_t num_blocks = block_sizes[g].size();
                        std::vector<size_t> sizes(
                            host_compressed_bytes.begin() + static_cast<std::ptrdiff_t>(block),
                            host_compressed_bytes.begin() + static_cast<std::ptrdiff_t>(block + num_blocks)
                        );
                        const size_t fitted_bytes = std::accumulate(sizes.begin(), sizes.end(), size_t{0});
                        auto fitted = make_device_buffer_async<std::byte>(fitted_bytes);
                        size_t dst = 0;
                        for (size_t j = 0; j < num_blocks; ++j)
                        {
                            if (sizes[j] != 0)
                            {
                                copy_dsts.push_back(fitted.get() + dst);
                                copy_srcs.push_back(temp_compressed.get() + (block + j) * max_compressed);
                                copy_sizes.push_back(sizes[j]);
                            }
                            dst += sizes[j];
                        }
                        out[indices[g]] = compressed_chunk<T>(
                            std::move(fitted),
                            std::move(sizes),
                            std::move(block_sizes[g]),
                            context,
                            filters,
                            std::nullopt
                        );
                        block += num_blocks;
                    }
                    gather::instance().copy(copy_dsts, copy_srcs, copy_sizes);
                    cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                }


                /// \brief Decompress `chunks[indices]` into `outputs[indices]` with one nvcomp call.
                void decompress_group(
                    std::span<const compressed_chunk<T>* const> chunks,
                    std::span<const std::span<T>> outputs,
                    std::span<const size_t> indices,
                    const cudaMemcpyKind download_kind,
                    const bool validate,
                    const size_t lane) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    const nvcomp_context& context = chunks[indices.front()]->context;
                    device_guard guard(context.gpu_device);
                    cuda_api::instance().set_mem_pool_size(context.gpu_device);

                    // Outputs sit back to back in one device buffer at 256-byte aligned offsets.
                    constexpr size_t alignment = 256;
                    std::vector<size_t> offsets(indices.size());
                    size_t total_bytes = 0;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        offsets[g] = total_bytes;
                        total_bytes += (outputs[indices[g]].size_bytes() + alignment - 1) / alignment * alignment;
                    }
                    auto device_output = make_device_buffer_async<std::byte>(total_bytes);

                    // One block list over every chunk; the compressed blocks are read in place from device memory.
                    std::vector<const void*> host_compressed_ptrs;
                    std::vector<size_t> host_compressed_bytes;
                    std::vector<void*> host_uncompressed_ptrs;
                    std::vector<size_t> host_uncompressed_bytes;
                    size_t max_block_size = 0;
                    bool any_filters = false;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        const auto& chunk = *chunks[indices[g]];
                        const std::byte* compressed = chunk.compressed_data.get();
                        std::byte* uncompressed = device_output.get() + offsets[g];
                        for (size_t j = 0; j < chunk.compressed_block_sizes.size(); ++j)
                        {
                            host_compressed_ptrs.push_back(compressed);
                            host_compressed_bytes.push_back(chunk.compressed_block_sizes[j]);
                            host_uncompressed_ptrs.push_back(uncompressed);
                            host_uncompressed_bytes.push_back(chunk.uncompressed_block_sizes[j]);
                            compressed += chunk.compressed_block_sizes[j];
                            uncompressed += chunk.uncompressed_block_sizes[j];
                        }
                        max_block_size = std::max(max_block_size, chunk.context.block_size);
                        any_filters = any_filters || !chunk.filters.empty();
                    }
                    const size_t total_blocks = host_compressed_ptrs.size();

                    auto device_compressed_ptrs = cuda_device_buffer_async<const void*>::from_host(host_compressed_ptrs);
                    auto device_compressed_bytes = cuda_device_buffer_async<size_t>::from_host(host_compressed_bytes);
                    auto device_uncompressed_ptrs = cuda_device_buffer_async<void*>::from_host(host_uncompressed_ptrs);
                    auto device_uncompressed_bytes = cuda_device_buffer_async<size_t>::from_host(host_uncompressed_bytes);
                    auto scratch = this->generate_temp_buffer(max_block_size, total_blocks, context.decomp_options);
                    auto device_statuses = make_device_buffer_async<nvcompStatus_t>(total_blocks);

                    this->decompression_impl(
                        total_blocks,
                        device_compressed_ptrs,
                        device_compressed_bytes,
                        scratch,
                        device_uncompressed_ptrs,
                        device_uncompressed_bytes,
                        device_statuses,
                        context.decomp_options
                    );

                    // Every chunk records its own filters. A run of consecutive chunks sharing a pipeline and scanline
                    // width (normally the whole batch) is the segments of one backward pipeline call, i.e. one launch
                    // per filter. Runs, not groups: a segmented scan covers everything between its first and last
                    // segment. Each run's result lands in either buffer (ping-pong).
                    cuda_device_buffer_async<std::byte> device_unfiltered;
                    if (any_filters)
                    {
                        device_unfiltered = make_device_buffer_async<std::byte>(total_bytes);
                    }
                    std::vector<const std::byte*> results(indices.size());
                    const auto same_pipeline = [](const compressed_chunk<T>& a, const compressed_chunk<T>& b)
                    {
                        return a.context.row_stride == b.context.row_stride && std::ranges::equal(
                            a.filters, b.filters, [](const gpu_filter& x, const gpu_filter& y) { return x.type == y.type; });
                    };
                    for (size_t g = 0; g < indices.size();)
                    {
                        const auto& chunk = *chunks[indices[g]];
                        size_t end = g + 1;
                        while (end < indices.size() && same_pipeline(*chunks[indices[end]], chunk))
                        {
                            ++end;
                        }
                        const std::byte* base = device_output.get();
                        if (!chunk.filters.empty())
                        {
                            std::vector<size_t> run_lengths;
                            for (size_t h = g; h < end; ++h)
                            {
                                run_lengths.push_back(outputs[indices[h]].size_bytes());
                            }
                            base = static_cast<const std::byte*>(cuda::apply_backward_pipeline<T>(
                                chunk.filters,
                                device_output.get(),
                                device_unfiltered.get(),
                                segment_table(std::vector<size_t>(offsets.begin() + g, offsets.begin() + end),
                                              std::move(run_lengths)),
                                chunk.context.row_stride
                            ));
                        }
                        for (size_t h = g; h < end; ++h)
                        {
                            results[h] = base + offsets[h];
                        }
                        g = end;
                    }

                    // Pageable host outputs go down through the pinned staging slots, one DMA per window when every
                    // result landed in the same buffer (the ping-pong ends in the same one for equal filter counts).
                    // Outputs that are already page-locked are written by DMA directly.
                    const std::byte* result_base = results.front() - offsets.front();
                    bool one_buffer = true;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        one_buffer = one_buffer && results[g] - offsets[g] == result_base;
                    }
                    const bool pinned_outputs = download_kind == cudaMemcpyDeviceToHost && std::all_of(
                        indices.begin(), indices.end(),
                        [&](const size_t i) { return cuda_api::instance().is_pinned_host_pointer(outputs[i].data()); });
                    if (download_kind == cudaMemcpyDeviceToHost && one_buffer && !pinned_outputs)
                    {
                        std::vector<pinned_staging::out_piece> pieces(indices.size());
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto output = outputs[indices[g]];
                            pieces[g] = {offsets[g], reinterpret_cast<std::byte*>(output.data()), output.size_bytes()};
                        }
                        pinned_staging::for_lane(context.gpu_device, lane).download(result_base, total_bytes, pieces, cudaStreamPerThread);
                    }
                    else
                    {
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto output = outputs[indices[g]];
                            cuda_api::instance().memcpy_async(
                                static_cast<void*>(output.data()), results[g], output.size_bytes(), download_kind);
                        }
                    }

                    // The asynchronous (user stream) form cannot wait for the statuses; the temporaries are freed
                    // stream-ordered, so returning early is safe.
                    if (validate)
                    {
                        std::vector<nvcompStatus_t> host_statuses(total_blocks);
                        device_statuses.to_host(std::span<nvcompStatus_t>(host_statuses));
                        cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                        this->validate_per_block_statuses(host_statuses);
                    }
                }


                /// \brief Generates the temporary buffer the compressor uses internally.
                ///
                /// \param block_size The block size to use for compression
                /// \param num_blocks The number of blocks to compress
                /// \param options The compression/decompression options that will be used
                cuda_device_buffer_async<std::byte> generate_temp_buffer(
                    const size_t block_size,
                    const size_t num_blocks,
                    std::variant<compression_options, decompression_options> options
                ) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    auto size = this->get_temp_bytes(block_size, num_blocks, options);
                    return make_device_buffer_async<std::byte>(size);
                }

                /// \brief Generate a buffer (vector) containing pointers into the individual blocks
                ///
                /// These pointers index into the device memory from `device_buffer`
                ///
                /// \param device_uncompressed_data The device memory buffer which holds the uncompressed data
                /// \param block_size The size of a single block
                /// \param num_blocks The number of blocks `device_buffer` stores
                static cuda_device_buffer_async<void*> generate_device_block_pointers(
                    const void* device_uncompressed_data,
                    const size_t block_size,
                    const size_t num_blocks
                )
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    std::vector<const void*> ptrs(num_blocks);

                    auto device_base_ptr = static_cast<const char*>(device_uncompressed_data);
                    for (size_t i = 0; i < num_blocks; ++i)
                    {
                        ptrs[i] = device_base_ptr + block_size * i;
                    }

                    // Now that we have this memory on the host, we memcpy it over
                    auto device_buffer = make_device_buffer_async<void*>(num_blocks);
                    cuda_api::instance().memcpy_async(
                        device_buffer.get_raw(),
                        ptrs.data(),
                        device_buffer.bytes(),
                        cudaMemcpyHostToDevice
                    );

                    return std::move(device_buffer);
                }

                /// \brief Compute a vector of all the block sizes of the uncompressed data.
                ///
                /// All elements will be == to `block_size` except the last element which will be the mod.
                ///
                /// \param num_bytes The total uncompressed bytes
                /// \param block_size The block size, already fitted to fit within
                /// \param num_blocks The number of blocks to generate.
                std::vector<size_t> generate_block_sizes(
                    const size_t num_bytes,
                    const size_t block_size,
                    const size_t num_blocks
                ) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    std::vector<size_t> out(num_blocks, block_size);
                    if (!out.empty())
                    {
                        out[out.size() - 1] = num_bytes - (block_size * (num_blocks - 1));
                    }
                    return out;
                }
            };
        }
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
