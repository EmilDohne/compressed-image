/*
The gpu compressor for the lz4 codec.
*/

#pragma once

#include <algorithm>
#include <cstddef>

#include "compressed/cuda/compressors/chunk.h"
#include "compressed/cuda/compressors/detail/util.h"
#include "compressed/cuda/compressors/nvcomp_compressor.h"
#include "compressed/cuda/hooks/nvcomp_hook.h"
#include "compressed/enums.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        template<typename T>
        struct lz4_compressor final : public cuda::detail::nvcomp_compressor<T, nvcomp_lz4>
        {
            lz4_compressor()
                : cuda::detail::nvcomp_compressor<T, nvcomp_lz4>(nvcomp_api::instance().lz4())
            {
            }

            [[nodiscard]] NAMESPACE_COMPRESSED_IMAGE::enums::codec codec() const noexcept override
            {
                return NAMESPACE_COMPRESSED_IMAGE::enums::codec::lz4_gpu;
            }

            [[nodiscard]] compression_options default_compression_opts() const noexcept override
            {
                auto options = nvcompBatchedLZ4CompressDefaultOpts;
                options.data_type = cuda::detail::to_nvcomp_type<T>();
                return options;
            }

            [[nodiscard]] decompression_options default_decompression_opts() const noexcept override
            {
                return nvcompBatchedLZ4DecompressDefaultOpts;
            }

            [[nodiscard]] size_t max_block_size() const noexcept override
            {
                return nvcompLZ4CompressionMaxAllowedChunkSize;
            }

            /// \brief lz4 needs 32 KB of scratch memory per block of any size, so the batch is limited to 4096 blocks
            /// and to 128 MB.
            [[nodiscard]] size_t batch_bytes(const size_t block_size) const noexcept override
            {
                return std::min(4096 * block_size, size_t{128} << 20);
            }
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
