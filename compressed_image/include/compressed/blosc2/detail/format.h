/*
The ids of our blosc2 filters and the meaning of the bytes they store in the header of a chunk.

Note: These are part of the compressed data. The meaning of a value must not change, add a new id or bit instead.
*/

#pragma once

#include <cstdint>

#include "blosc2.h"

#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace blosc2
    {
        /// The filter that stores the difference of each element to the one before it (the residuals).
        constexpr inline uint8_t s_residual_filter_id = BLOSC2_USER_REGISTERED_FILTERS_START;
        /// The same filter for chunks that use `s_residual_raw` or a 2D predictor.
        constexpr inline uint8_t s_planes_filter_id = BLOSC2_USER_REGISTERED_FILTERS_START + 1;
        /// Marks a chunk that stores the difference to a chunk of another channel, see `cpu_chunk::parent`. The filter
        /// itself does not change the data.
        constexpr inline uint8_t s_colour_filter_id = BLOSC2_USER_REGISTERED_FILTERS_START + 2;
        /// The filter slot of the marker.
        constexpr inline int s_colour_slot = 3;

        // The meta byte of the residual filter holds the size of an element (1, 2, 4 or 8) in the lowest 4 bits. The
        // others are the following flags.

        /// Map floating point values to integers of the same order first.
        constexpr inline uint8_t s_residual_fmap = 0x10;
        /// Store the sign of the residuals in the lowest bit, as (|r| << 1) | sign. Otherwise they are stored as
        /// zigzag.
        constexpr inline uint8_t s_residual_signmag = 0x20;
        /// Store the residuals as bit planes, see `to_planes_scalar`.
        constexpr inline uint8_t s_residual_planes = 0x40;
        /// Store the bit planes of the values instead of those of the residuals. The flags for fmap and signmag are
        /// ignored. This is only used with `s_planes_filter_id`.
        constexpr inline uint8_t s_residual_raw = 0x80;

        /// The filter slot that holds the 2D predictor of a chunk with `s_planes_filter_id`, see
        /// `detail::predict_forward_rows`. The three slots before it hold the width of a row (24 bits, little endian).
        /// These slots have no filter, so blosc2 ignores the values.
        constexpr inline int s_predict_meta = 3;
        constexpr inline uint8_t s_predict_none = 0;
        /// The median edge detector, which predicts from the elements to the left, above and above to the left.
        constexpr inline uint8_t s_predict_med = 1;
        /// The same from elements that are 2 apart, for the 2x2 pattern of a camera sensor.
        constexpr inline uint8_t s_predict_bayer = 2;
    } // namespace blosc2
} // namespace NAMESPACE_COMPRESSED_IMAGE
