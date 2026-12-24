/*
The part of a gpu compressor that calls nvcomp, shared by the compressors of all codecs.
*/

#pragma once

#include <cstddef>
#include <variant>

#include "compressed/cuda/compressors/base.h"
#include "compressed/cuda/compressors/chunk.h"
#include "compressed/cuda/hooks/nvcomp_hook.h"
#include "compressed/detail/scoped_timer.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace detail
        {
            /// \brief Implements the block compression of a compressor with an nvcomp codec.
            ///
            /// A compressor derives from this and adds the settings of its codec.
            ///
            /// \tparam T     The element type of the chunks.
            /// \tparam Codec The nvcomp_codec to use, e.g. nvcomp_zstd.
            template<typename T, typename Codec>
            class nvcomp_compressor : public compressor<T>
            {
            protected:
                /// \param codec The functions of the codec, which have to outlive the compressor.
                explicit nvcomp_compressor(const Codec& codec) noexcept
                    : m_codec(&codec)
                {
                }

            private:
                using compress_options = typename Codec::compress_options;
                using decompress_options = typename Codec::decompress_options;

                [[nodiscard]] size_t compress_scratch_bytes(
                    const size_t num_blocks,
                    const size_t block_size,
                    const compression_options& options) const override
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    return m_codec->compress_scratch_bytes(num_blocks, block_size, std::get<compress_options>(options));
                }

                [[nodiscard]] size_t decompress_scratch_bytes(
                    const size_t num_blocks,
                    const size_t block_size,
                    const decompression_options& options) const override
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    return m_codec->decompress_scratch_bytes(
                        num_blocks,
                        block_size,
                        std::get<decompress_options>(options));
                }

                [[nodiscard]] size_t max_compressed_bytes(const size_t block_size, const compression_options& options)
                    const override
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    return m_codec->max_compressed_bytes(block_size, std::get<compress_options>(options));
                }

                void compress_blocks(const nvcomp_compress_batch& batch, const compression_options& options)
                    const override
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    m_codec->compress(batch, std::get<compress_options>(options));
                }

                void decompress_blocks(const nvcomp_decompress_batch& batch, const decompression_options& options)
                    const override
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    m_codec->decompress(batch, std::get<decompress_options>(options));
                }

                const Codec* m_codec;
            };
        } // namespace detail
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
