/*
The stored form of gpu chunks: nvcomp options and context, compressed_chunk, chunk_group. Light enough for code that
only holds chunks (schunk_mixin.h, context.h); the compressors are in base.h.
*/

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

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
#include "compressed/cuda/filters/plugins.h"


namespace
NAMESPACE_COMPRESSED_IMAGE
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
            /// \brief The compressed data, on the device. Shared (never modified once compressed) so that the chunks
            /// predicted from this one can keep it alive, see `parent`.
            std::shared_ptr<const cuda_device_buffer_async<std::byte>> compressed_data =
                std::make_shared<const cuda_device_buffer_async<std::byte>>();

            /// \brief The compressed size of each block in bytes.
            std::vector<size_t> compressed_block_sizes{};

            /// \brief The uncompressed block sizes of all the blocks inside. Expressed as bytes.
            std::vector<size_t> uncompressed_block_sizes{};

            /// \brief The compression context used for compression/decompression. Once set this may not be modified.
            nvcomp_context context{};

            std::vector<gpu_filter> filters{};

            /// \brief Flag indicating if the entire chunk was filled with constant values
            std::optional<T> constant_value = std::nullopt;

            /// \brief Cross-channel prediction: if set, this chunk stores its values as the wrap-around difference to
            /// the parent's (in the fmap domain for floats, see plugins/cross), and decoding it decodes the parent too.
            /// The parent is a snapshot sharing the reference chunk's compressed bytes, so replacing the reference
            /// chunk in its channel later leaves this one decodable.
            std::shared_ptr<const compressed_chunk> parent{};
            /// \brief Cross-layer prediction (`params::predict_layers`): if set, this chunk's values, once its own
            /// cross-channel prediction is undone, are the wrap-around difference to the reference's (a beauty chunk,
            /// never predicted from a layer itself; fmap domain for floats, see plugins/cross/layers_kernels.cu).
            /// A snapshot like `parent`.
            std::shared_ptr<const compressed_chunk> reference{};
            /// \brief The chunk's bytes when its blocks hold a shorter planepack stream, 0 when the blocks hold the
            /// (filtered) chunk at its own length (no planepack, or a chunk planepack stored unpacked). A packed chunk
            /// keeps its block count; its blocks are the packed stream cut into equal parts, back to back.
            size_t unpacked_bytes = 0;

            /// \brief Its colour group used cross-channel prediction at this chunk index when compressed (kept when the
            /// chunk is compressed back): only such chunks are re-predicted then, see `compress_batch_against`.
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
                :
                compressed_data(std::make_shared<const cuda_device_buffer_async<std::byte>>(std::move(_compressed_data))),
                compressed_block_sizes(std::move(_comp_sizes)),
                uncompressed_block_sizes(std::move(_uncomp_sizes)),
                context(std::move(ctx)),
                filters(std::move(_filters)),
                constant_value(_chunk_constant),
                unpacked_bytes(_unpacked_bytes)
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
                compressed_chunk out(
                    this->compressed_data->clone(),
                    this->compressed_block_sizes,
                    this->uncompressed_block_sizes,
                    this->context,
                    this->filters,
                    this->constant_value,
                    this->unpacked_bytes
                );
                out.parent = this->parent;
                out.cross_group = this->cross_group;
                out.reference = this->reference;
                return out;
            }

            /// \brief A snapshot of this chunk sharing its compressed bytes (no device copy), e.g. to be a `parent`.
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

            /// \brief The compressed bytes this chunk holds itself (a parent's are counted by the parent).
            [[nodiscard]] size_t csize() const
            {
                return this->compressed_data->bytes();
            }

            [[nodiscard]] size_t size() const
            {
                return this->byte_size() / sizeof(T);
            }

            [[nodiscard]] size_t byte_size() const
            {
                if (unpacked_bytes != 0)
                {
                    return unpacked_bytes;
                }
                return this->block_bytes();
            }

            /// \brief The bytes the codec blocks hold (the planepack stream of a packed chunk).
            [[nodiscard]] size_t block_bytes() const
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


        /// \brief The chunks of one colour group in a `compress_batch` call: chunk k of e.g. the R, G and B channels of a
        /// layer (indices into the inputs). Each member is then stored raw or predicted from a sibling (see
        /// `compressed_chunk::parent`), chosen per group on the device.
        struct chunk_group
        {
            std::array<size_t, 3> chunks{};
            /// Forces the parents (-1 raw, else the member 0..2 predicted from; must be acyclic), e.g. for tests, or
            /// `cross::s_auto` x3 to let the device choose among all 16 modes. Unset: the star modes (`cross::s_auto_star`).
            std::optional<std::array<int8_t, 3>> parents{};
            /// Cross-layer prediction (`params::predict_layers`): the index, in the same span, of the beauty's group at
            /// this chunk index, which each member may then be predicted from (see `compressed_chunk::reference`).
            /// The referenced group must not have a reference itself.
            std::optional<size_t> reference{};
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
