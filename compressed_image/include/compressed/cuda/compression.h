/*
Factory functions for initializing a gpu compressor or compression context. Not typically required for users
as this is handled automatically as part of the `channel`/`image` APIs
*/

#pragma once

#include <cstddef>
#include <format>
#include <stdexcept>
#include <variant>

#include "compressed/cuda/compressors/cascaded.h"
#include "compressed/cuda/compressors/deflate.h"
#include "compressed/cuda/compressors/gdeflate.h"
#include "compressed/cuda/compressors/lz4.h"
#include "compressed/cuda/compressors/snappy.h"
#include "compressed/cuda/compressors/zstd.h"
#include "compressed/cuda/gpu.h"
#include "compressed/cuda/hooks/nvcomp_hook.h"
#include "compressed/detail/scoped_timer.h"
#include "compressed/enums.h"
#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief The compressor of any gpu codec.
        template<typename T>
        using compressor_var = std::variant<
            lz4_compressor<T>,
            snappy_compressor<T>,
            zstd_compressor<T>,
            deflate_compressor<T>,
            gdeflate_compressor<T>,
            cascaded_compressor<T>>;


        /// \brief Create the compressor of a gpu codec.
        ///
        /// \throws std::runtime_error if nvcomp could not be loaded.
        /// \throws std::invalid_argument if this is not a gpu codec.
        template<typename T>
        compressor_var<T> make_compressor(NAMESPACE_COMPRESSED_IMAGE::enums::codec codec)
        {
            if (!nvcomp_api::instance().available())
            {
                throw std::runtime_error(
                    std::format(
                        "The gpu codec '{}' needs nvcomp, which is not loaded: {}",
                        NAMESPACE_COMPRESSED_IMAGE::enums::to_string(codec),
                        unavailable_reason().value_or("unknown reason")));
            }
            switch (codec)
            {
            case NAMESPACE_COMPRESSED_IMAGE::enums::codec::lz4_gpu:
                return lz4_compressor<T>{};
            case NAMESPACE_COMPRESSED_IMAGE::enums::codec::snappy_gpu:
                return snappy_compressor<T>{};
            case NAMESPACE_COMPRESSED_IMAGE::enums::codec::zstd_gpu:
                return zstd_compressor<T>{};
            case NAMESPACE_COMPRESSED_IMAGE::enums::codec::deflate_gpu:
                return deflate_compressor<T>{};
            case NAMESPACE_COMPRESSED_IMAGE::enums::codec::gdeflate_gpu:
                return gdeflate_compressor<T>{};
            case NAMESPACE_COMPRESSED_IMAGE::enums::codec::cascaded_gpu:
                return cascaded_compressor<T>{};
            default:
                throw std::invalid_argument(
                    std::format("Unknown or unsupported gpu codec: {}", static_cast<int>(codec)));
            }
        }

        /// \brief Create the compressor a chunk was compressed with.
        template<typename T>
        compressor_var<T> make_compressor(const cuda::compressed_chunk<T>& chunk)
        {
            return make_compressor<T>(chunk.context.codec);
        }


        /// \brief Create the context for compressing and decompressing with a gpu codec.
        ///
        /// \param codec      The gpu codec.
        /// \param gpu_device The gpu to use.
        /// \param block_size The size of a block in bytes.
        /// \param row_stride The number of elements in a row of the image, 0 if it is not known.
        template<typename T>
        nvcomp_context make_compression_context(
            const NAMESPACE_COMPRESSED_IMAGE::enums::codec codec,
            const int gpu_device,
            const size_t block_size,
            const size_t row_stride = 0)
        {
            _COMPRESSED_PROFILE_FUNCTION();

            auto compressor = make_compressor<T>(codec);

            return std::visit(
                [&](auto&& compressor_raw)
                {
                    return nvcomp_context{
                        .comp_options = compressor_raw.default_compression_opts(),
                        .decomp_options = compressor_raw.default_decompression_opts(),
                        .block_size = block_size,
                        .codec = codec,
                        .gpu_device = gpu_device,
                        .row_stride = row_stride};
                },
                compressor);
        }
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
