/*
The gpu compressor for the zstd codec.
*/

#pragma once

#include <cstddef>

#include "compressed/cuda/compressors/chunk.h"
#include "compressed/cuda/compressors/nvcomp_compressor.h"
#include "compressed/cuda/hooks/nvcomp_hook.h"
#include "compressed/enums.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        template<typename T>
        struct zstd_compressor final : public cuda::detail::nvcomp_compressor<T, nvcomp_zstd>
        {
            zstd_compressor()
                : cuda::detail::nvcomp_compressor<T, nvcomp_zstd>(nvcomp_api::instance().zstd())
            {
            }

            [[nodiscard]] NAMESPACE_COMPRESSED_IMAGE::enums::codec codec() const noexcept override
            {
                return NAMESPACE_COMPRESSED_IMAGE::enums::codec::zstd_gpu;
            }

            [[nodiscard]] compression_options default_compression_opts() const noexcept override
            {
                return nvcompBatchedZstdCompressDefaultOpts;
            }

            [[nodiscard]] decompression_options default_decompression_opts() const noexcept override
            {
                return nvcompBatchedZstdDecompressDefaultOpts;
            }

            [[nodiscard]] size_t max_block_size() const noexcept override
            {
                return nvcompZstdCompressionMaxAllowedChunkSize;
            }

            /// \brief zstd needs about 420 MB of scratch memory for any number of blocks, so a large batch costs little
            /// extra device memory.
            [[nodiscard]] size_t batch_bytes(size_t /*block_size*/) const noexcept override
            {
                return size_t{128} << 20;
            }

            /// \brief zstd's compression kernels occupy the whole gpu, the lanes lose no time by sharing one scratch
            /// buffer.
            [[nodiscard]] bool shares_compression_scratch() const noexcept override
            {
                return true;
            }
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
