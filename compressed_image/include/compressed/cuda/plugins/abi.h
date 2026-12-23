/*
The types that cross the boundary between the library and the CUDA plugins (plugins/ at the root of the repository).

This header is included by both sides, so it only holds plain structs and enums that are also valid in device code. All
pointers are device pointers unless documented otherwise. The entry points of a plugin have C linkage, take these
structs by reference and return a cudaError_t:

run_<filter>_forward, run_<filter>_backward (const filter_batch&)
    One stage of the filter pipeline. The names of the filters are listed in filters.h.

run_med_select_forward (const filter_batch&, const predictor_choice&)
    The forward pass of med with the predictor chosen per chunk.

run_planepack_forward (const filter_batch&, const packed_blocks&)
run_planepack_backward (const filter_batch&, const size_t* packed_lengths)
    The last stage of a pipeline, which changes the length of the data.

run_cross_estimate, run_cross_select, run_cross_forward, run_cross_backward
    Prediction of the channels of a colour group from each other, see cross.h.

run_layers_estimate, run_layers_select, run_layers_forward
    Prediction of the channels of a layer from those of the beauty, see layers.h.

run_gather, run_gather_2d
    Batched copies, see gather.h.

run_reduce4
    Downsampling by a factor of 4, see reduce.h.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace abi
        {
            // ##########################################################################
            // Filters
            // ##########################################################################

            /// \brief The chunks of a batch buffer. A filter treats each of these segments like a buffer of its own.
            struct device_segments
            {
                /// The byte offset of each segment in ascending order.
                const size_t* offsets = nullptr;
                /// The length of each segment in bytes, always a whole number of elements.
                const size_t* lengths = nullptr;
                /// The number of segments.
                size_t count = 0;
                /// The length of the longest segment in bytes.
                size_t max_length = 0;
                /// The end of the last segment in bytes.
                size_t span = 0;
            };

            /// \brief One launch of a filter over all segments of a batch.
            struct filter_batch
            {
                const std::byte* input = nullptr;
                /// The filtered segments, at the same offsets as in `input`.
                std::byte* output = nullptr;
                device_segments segments{};
                /// The size of an element in bytes.
                size_t typesize = 0;
                /// The row width in elements, shared by all segments. The 2D filters pass the data through if it is 0.
                size_t row_stride = 0;
                cudaStream_t stream = nullptr;
            };

            /// \brief The predictor a chunk was filtered with where the pipeline holds a `med`.
            enum class predictor : int8_t
            {
                /// The pipeline as given.
                med = 0,
                /// No prediction. The sign fold following the `med` is skipped too.
                none = 1,
                /// `med` over the four phases of a 2x2 pattern, for camera mosaics.
                med2 = 2,
            };

            /// \brief The outputs of the predictor choice.
            struct predictor_choice
            {
                /// The estimated cost of each predictor, three per segment. Scratch memory of the call.
                unsigned long long* sums = nullptr;
                /// The predictor of each segment.
                predictor* modes = nullptr;
                /// The bytes of each segment the sign fold has to process, 0 for a segment without a predictor.
                size_t* fold_lengths = nullptr;
            };

            /// \brief How planepack lays out the blocks for the codec over the data it packed.
            struct packed_blocks
            {
                /// The largest size of a block in bytes.
                size_t block_size = 0;
                /// The index of the first block of each segment.
                const size_t* first_block = nullptr;
                /// Written by the call: the start of each block.
                void** block_ptrs = nullptr;
                /// Written by the call: the size of each block in bytes.
                size_t* block_bytes = nullptr;
                /// Written by the call: the length of each packed segment in bytes.
                size_t* packed_lengths = nullptr;
            };

            // ##########################################################################
            // Prediction between channels
            // ##########################################################################

            /// \brief The domain in which a chunk is subtracted from another one. This has to match the first filter
            /// of the pipeline which the difference goes through afterwards.
            enum class prediction_domain : int
            {
                /// The values themselves, for integers.
                integer = 0,
                /// The order-preserving integers of the `fmap` filter, for floating point values.
                fmap = 1,
                /// The `f2h` filter, for 32-bit floats holding 16-bit floats.
                f2h = 2,
                /// The `q255` filter, for floating point values holding 8-bit levels.
                q255 = 3,
                /// The `q65535` filter, for floating point values holding 16-bit levels.
                q65535 = 4,
            };

            /// Entries of the parents of a colour group (see channel_group), which are otherwise the index of the
            /// channel to predict from or -1 for a channel stored as it is. With these the device chooses the parents.
            inline constexpr int8_t s_auto = 127;
            /// Like `s_auto`, but a channel is only predicted from one that is stored as it is.
            inline constexpr int8_t s_auto_star = 126;

            // The arrays below are plain ones as std::array cannot be indexed in device code.

            /// \brief The three chunks of a colour group, e.g. R, G and B.
            struct channel_group
            {
                /// The byte offset of each chunk in the batch.
                size_t channels[3] = {};
                /// The length of each chunk in bytes.
                size_t length = 0;
            };

            /// \brief The three chunks of a colour group and those of the beauty they may be predicted from.
            struct layer_group
            {
                /// The byte offset of each chunk of the layer in the batch.
                size_t channels[3] = {};
                /// The byte offset of each chunk of the beauty in the batch.
                size_t beauty[3] = {};
                /// The length of each chunk in bytes.
                size_t length = 0;
            };

            /// \brief The estimated size of the chunks of a colour group, in bits of the sampled elements.
            struct channel_costs
            {
                /// Each channel stored as it is.
                unsigned long long channels[3] = {};
                /// The difference between two channels, in the order 0-1, 0-2 and 1-2.
                unsigned long long differences[3] = {};
            };

            /// \brief The estimated size of the chunks of a layer, in bits of the sampled elements.
            struct layer_costs
            {
                /// Each channel stored as it is.
                unsigned long long channels[3] = {};
                /// Each channel stored as the difference to the beauty.
                unsigned long long to_beauty[3] = {};
                /// The difference between two channels, in the order 0-1, 0-2 and 1-2.
                unsigned long long differences[3] = {};
                /// The difference between two channels that are both stored as the difference to the beauty.
                unsigned long long to_beauty_differences[3] = {};
            };

            /// \brief The groups of a batch that are predicted together.
            template<typename Group>
            struct group_batch
            {
                /// The buffer holding the chunks of all groups.
                std::byte* base = nullptr;
                const Group* groups = nullptr;
                /// The number of groups.
                size_t count = 0;
                /// The length of the longest chunk in bytes.
                size_t max_length = 0;
                /// The row width of the chunks in elements.
                size_t width = 0;
                /// The size of an element in bytes.
                size_t typesize = 0;
                prediction_domain domain = prediction_domain::integer;
                cudaStream_t stream = nullptr;
            };

            /// \brief A chunk holding the difference to another one.
            struct chunk_link
            {
                /// The difference, replaced by the reconstructed values.
                std::byte* child = nullptr;
                const std::byte* parent = nullptr;
                /// The length of both chunks in bytes.
                size_t length = 0;
            };

            /// \brief The chunks to reconstruct in one launch. None may be the parent of another.
            struct link_batch
            {
                const chunk_link* links = nullptr;
                /// The number of links.
                size_t count = 0;
                /// The length of the longest chunk in bytes.
                size_t max_length = 0;
                /// The size of an element in bytes.
                size_t typesize = 0;
                prediction_domain domain = prediction_domain::integer;
                cudaStream_t stream = nullptr;
            };

            // ##########################################################################
            // Copies and downsampling
            // ##########################################################################

            /// \brief A rectangle to copy from one buffer to another.
            struct copy_rectangle
            {
                std::byte* dst = nullptr;
                const std::byte* src = nullptr;
                /// The distance between two rows in bytes.
                size_t dst_pitch = 0;
                size_t src_pitch = 0;
                size_t row_bytes = 0;
                size_t rows = 0;
            };

            /// \brief How four pixels are combined into one.
            enum class reduce_kind : int
            {
                /// The mean of unsigned integers.
                box_uint = 0,
                /// The mean of floating point values.
                box_float = 1,
                /// The top left pixel.
                nearest = 2,
            };

            /// \brief A rectangle of a level, computed from the level that is four times as large.
            ///
            /// The rectangle holds the pixels (x0, y0) to (x0 + width, y0 + height) of its level.
            struct reduce_segment
            {
                /// The source pixel (src_x0, src_y0). If it is a nullptr the rectangle is filled with the value whose
                /// bits are the lowest bytes of `src_pitch`.
                const void* src = nullptr;
                /// The distance between two rows in elements.
                uint64_t src_pitch = 0;
                uint32_t src_x0 = 0;
                uint32_t src_y0 = 0;
                /// The size of the whole source level. Pixels beyond it repeat its last column and row.
                uint32_t src_width = 0;
                uint32_t src_height = 0;
                /// The pixel (0, 0) of the level the rectangle belongs to.
                void* dst = nullptr;
                /// The distance between two rows in elements.
                uint64_t dst_pitch = 0;
                uint32_t x0 = 0;
                uint32_t y0 = 0;
                uint32_t width = 0;
                uint32_t height = 0;
            };
        } // namespace abi
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
