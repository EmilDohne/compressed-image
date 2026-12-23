/*
The stored format of cpu chunks: blosc2 user filter ids and the meta bytes in a chunk header. Never change what a
value means; add a new id or meta bit instead.
*/

#pragma once

#include <cstdint>

#include "blosc2.h"

#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace blosc2
    {
        /// The blosc2 filter id of `residual` (the first user-defined id).
        constexpr inline uint8_t s_residual_filter_id = BLOSC2_USER_REGISTERED_FILTERS_START;
        /// The same filter under the next id, for chunks whose meta uses `s_residual_raw` or `s_predict_meta`:
        /// libraries before Dec 2026 do not register it, so blosc2 refuses such chunks there instead of decoding them
        /// wrongly.
        constexpr inline uint8_t s_planes_filter_id = BLOSC2_USER_REGISTERED_FILTERS_START + 1;
        /// Marks a chunk that stores the difference to its parent channel's chunk (cross-channel colour prediction,
        /// `cpu_chunk::parent`): ints c - p, floats fmap^-1(fmap(c) - fmap(p)). An identity filter in slot
        /// `s_colour_slot` (free in every pipeline we write): libraries before Dec 2026 do not register it, so blosc2
        /// refuses such chunks there instead of returning the differences.
        constexpr inline uint8_t s_colour_filter_id = BLOSC2_USER_REGISTERED_FILTERS_START + 2;
        constexpr inline int s_colour_slot = 3;

        /// `residual` meta: bits 0-3 the typesize (1, 2, 4 or 8), plus these flags.
        constexpr inline uint8_t s_residual_fmap = 0x10;
        /// `residual` meta flag: fold the residuals as sign-magnitude ((|r| << 1) | sign) instead of zigzag.
        constexpr inline uint8_t s_residual_signmag = 0x20;
        /// `residual` meta flag: store the residuals as bit planes (see `to_planes_scalar`) instead of as elements.
        constexpr inline uint8_t s_residual_planes = 0x40;
        /// `residual` meta flag (with `s_residual_planes`): store the values themselves as bit planes, no delta and no
        /// fold (fmap and signmag are ignored). Wins on sparse small integers (counting detectors) and noisy data where
        /// a delta doubles the noise. Only written under `s_planes_filter_id`.
        constexpr inline uint8_t s_residual_raw = 0x80;

        /// Filter slot whose meta byte names the 2D predictor of a chunk (`detail::predict_forward_rows`): 0 none, 1
        /// MED, 2 MED from neighbours 2 apart (Bayer mosaics). The slots before it hold the row width (little endian,
        /// 24 bits). Their filters are BLOSC_NOFILTER, so blosc2 itself ignores these bytes. Only read in chunks whose
        /// last filter is `s_planes_filter_id` (older chunks have zeros there).
        constexpr inline int s_predict_meta = 3;
        /// The 2D predictors (`s_predict_meta` values).
        constexpr inline uint8_t s_predict_none = 0;
        constexpr inline uint8_t s_predict_med = 1;
        constexpr inline uint8_t s_predict_bayer = 2;
    } // namespace blosc2
} // namespace NAMESPACE_COMPRESSED_IMAGE
