/*
The chunks compressed by the gpu codecs. The compressors themselves are in base.h.

This header file includes the following:

compression_options, decompression_options
    The options of all nvcomp codecs.

nvcomp_context
    How a chunk is compressed and decompressed.

compressed_chunk
    A single compressed chunk.

chunk_group
    The chunks of a colour group, for predicting them from each other.
*/

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <nvcomp/cascaded.h>
#include <nvcomp/deflate.h>
#include <nvcomp/gdeflate.h>
#include <nvcomp/gzip.h>
#include <nvcomp/lz4.h>
#include <nvcomp/snappy.h>
#include <nvcomp/zstd.h>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "compressed/constants.h"
#include "compressed/cuda/memory.h"
#include "compressed/cuda/plugins/filters.h"
#include "compressed/enums.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief compression options for the various nvcomp compressors.
        using compression_options = std::variant<
            nvcompBatchedLZ4CompressOpts_t,
            nvcompBatchedCascadedCompressOpts_t,
            nvcompBatchedDeflateCompressOpts_t,
            nvcompBatchedGdeflateCompressOpts_t,
            nvcompBatchedGzipCompressOpts_t,
            nvcompBatchedSnappyCompressOpts_t,
            nvcompBatchedZstdCompressOpts_t>;

        /// \brief decompression options for the various nvcomp compressors.
        using decompression_options = std::variant<
            nvcompBatchedLZ4DecompressOpts_t,
            nvcompBatchedCascadedDecompressOpts_t,
            nvcompBatchedDeflateDecompressOpts_t,
            nvcompBatchedGdeflateDecompressOpts_t,
            nvcompBatchedGzipDecompressOpts_t,
            nvcompBatchedSnappyDecompressOpts_t,
            nvcompBatchedZstdDecompressOpts_t>;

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

            /// The number of elements in a row of the image, which is used by the filters for 2D prediction. These are
            /// skipped if this is 0.
            size_t row_stride = 0;
        };


        /// \brief A single compressed chunk holding a collection of blocks inside it.
        ///
        /// \note The block sizes of the chunk will always be equal to `max_block_size` except for the last block which
        ///       may be smaller.
        template<typename T>
        struct compressed_chunk
        {
            /// \brief The compressed data in device memory. This is never modified and shared with the chunks that are
            /// predicted from this one.
            std::shared_ptr<const cuda_device_buffer_async<std::byte>> compressed_data =
                std::make_shared<const cuda_device_buffer_async<std::byte>>();

            /// \brief The compressed size of each block in bytes.
            std::vector<size_t> compressed_block_sizes{};

            /// \brief The uncompressed block sizes of all the blocks inside. Expressed as bytes.
            std::vector<size_t> uncompressed_block_sizes{};

            /// \brief The compression context used for compression/decompression. Once set this may not be modified.
            nvcomp_context context{};

            /// \brief The filters the chunk was compressed with, in the order they were applied.
            std::vector<gpu_filter> filters{};

            /// \brief The value of all elements if they are the same, in which case there is no compressed data.
            std::optional<T> constant_value = std::nullopt;

            /// \brief The chunk of another channel this one is predicted from, see `params::cross_channel`. This chunk
            /// then stores the difference to it, so decompressing it decompresses the parent as well.
            ///
            /// This shares the compressed data of the other chunk, which can still be replaced in its channel.
            std::shared_ptr<const compressed_chunk> parent{};

            /// \brief The chunk of the beauty this one is predicted from, see `params::predict_layers`. If there is a
            /// parent as well, its values have to be added first.
            std::shared_ptr<const compressed_chunk> reference{};

            /// \brief The size of the chunk in bytes if the filter `planepack` made it shorter, otherwise 0. The blocks
            /// then hold the shorter data.
            size_t unpacked_bytes = 0;

            /// \brief Whether any chunk of the colour group was predicted from another one. Only these are predicted
            /// again when they are modified, see `compress_batch_against`.
            bool cross_group = false;

            compressed_chunk() = default;

            compressed_chunk(
                cuda_device_buffer_async<std::byte> _compressed_data,
                std::vector<size_t> _comp_sizes,
                std::vector<size_t> _uncomp_sizes,
                nvcomp_context ctx,
                std::vector<gpu_filter> _filters,
                std::optional<T> _chunk_constant,
                size_t _unpacked_bytes = 0)
                : compressed_data(
                      std::make_shared<const cuda_device_buffer_async<std::byte>>(std::move(_compressed_data)))
                , compressed_block_sizes(std::move(_comp_sizes))
                , uncompressed_block_sizes(std::move(_uncomp_sizes))
                , context(std::move(ctx))
                , filters(std::move(_filters))
                , constant_value(_chunk_constant)
                , unpacked_bytes(_unpacked_bytes)
            {
            }

            compressed_chunk(const compressed_chunk&) = delete;
            compressed_chunk& operator=(const compressed_chunk&) = delete;
            compressed_chunk(compressed_chunk&&) noexcept = default;
            compressed_chunk& operator=(compressed_chunk&&) noexcept = default;

            /// \brief Create an independent copy of this chunk.
            ///
            /// There is no copy constructor as this allocates device memory for the compressed data.
            [[nodiscard]] compressed_chunk clone() const
            {
                compressed_chunk out(
                    this->compressed_data->clone(),
                    this->compressed_block_sizes,
                    this->uncompressed_block_sizes,
                    this->context,
                    this->filters,
                    this->constant_value,
                    this->unpacked_bytes);
                out.parent = this->parent;
                out.cross_group = this->cross_group;
                out.reference = this->reference;
                return out;
            }

            /// \brief Create a chunk that shares the compressed data with this one.
            [[nodiscard]] std::shared_ptr<const compressed_chunk> share() const
            {
                auto out = std::make_shared<compressed_chunk>();
                out->compressed_data = this->compressed_data;
                out->compressed_block_sizes = this->compressed_block_sizes;
                out->uncompressed_block_sizes = this->uncompressed_block_sizes;
                out->context = this->context;
                out->filters = this->filters;
                out->constant_value = this->constant_value;
                out->unpacked_bytes = this->unpacked_bytes;
                out->parent = this->parent;
                out->cross_group = this->cross_group;
                out->reference = this->reference;
                return out;
            }

            /// \brief The compressed size in bytes, without that of the parent or reference.
            [[nodiscard]] size_t csize() const
            {
                return this->compressed_data->bytes();
            }

            /// \brief The number of elements.
            [[nodiscard]] size_t size() const
            {
                return this->byte_size() / sizeof(T);
            }

            /// \brief The uncompressed size in bytes.
            [[nodiscard]] size_t byte_size() const
            {
                if (unpacked_bytes != 0)
                {
                    return unpacked_bytes;
                }
                return this->block_bytes();
            }

            /// \brief The size of all blocks in bytes, which is less than `byte_size` if `planepack` made the chunk
            /// shorter.
            [[nodiscard]] size_t block_bytes() const
            {
                return std::accumulate(uncompressed_block_sizes.begin(), uncompressed_block_sizes.end(), size_t{0});
            }

            /// \brief The size of all blocks but the last one in bytes.
            [[nodiscard]] size_t max_block_size() const
            {
                if (uncompressed_block_sizes.empty())
                {
                    return 0;
                }
                return uncompressed_block_sizes.at(0);
            }
        };


        /// \brief The chunks of a colour group in a call to `compress_batch`, e.g. those of the channels R, G and B.
        /// These may then be predicted from each other.
        struct chunk_group
        {
            /// The indices of the chunks.
            std::array<size_t, 3> chunks{};
            /// Which of the three chunks each one is predicted from or -1 for none. This must not contain cycles.
            ///
            /// If this is not set or `cross::s_auto_star`, the chunks are only predicted from one that is not predicted
            /// itself. With `cross::s_auto` all combinations are considered.
            std::optional<std::array<int8_t, 3>> parents{};
            /// The index of the group of the beauty these chunks may be predicted from. That group must not have a
            /// reference itself.
            std::optional<size_t> reference{};
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
