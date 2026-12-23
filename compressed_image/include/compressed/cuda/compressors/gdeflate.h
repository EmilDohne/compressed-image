/*
The gpu compressor for the gdeflate codec.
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
        struct gdeflate_compressor final : public cuda::detail::nvcomp_compressor<T, nvcomp_gdeflate>
        {
            gdeflate_compressor()
                : cuda::detail::nvcomp_compressor<T, nvcomp_gdeflate>(nvcomp_api::instance().gdeflate())
            {
            }

            [[nodiscard]] NAMESPACE_COMPRESSED_IMAGE::enums::codec codec() const noexcept override
            {
                return NAMESPACE_COMPRESSED_IMAGE::enums::codec::gdeflate_gpu;
            }

            [[nodiscard]] compression_options default_compression_opts() const noexcept override
            {
                // This defaults to a low compression, high throughput mode.
                return nvcompBatchedGdeflateCompressDefaultOpts;
            }

            [[nodiscard]] decompression_options default_decompression_opts() const noexcept override
            {
                return nvcompBatchedGdeflateDecompressDefaultOpts;
            }

            [[nodiscard]] size_t max_block_size() const noexcept override
            {
                return nvcompGdeflateCompressionMaxAllowedChunkSize;
            }

            /// \brief gdeflate needs about 6 bytes of scratch memory per input byte. Batches above 64 MB are barely
            /// faster.
            [[nodiscard]] size_t batch_bytes(size_t /*block_size*/) const noexcept override
            {
                return size_t{64} << 20;
            }
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
