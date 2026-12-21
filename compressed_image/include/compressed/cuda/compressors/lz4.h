#pragma once

#include "compressed/macros.h"

#include "compressed/cuda/compressors/base.h"
#include "compressed/cuda/compressors/detail/util.h"
#include "compressed/cuda/hooks/nvcomp_hook.h"

#include <algorithm>


namespace
NAMESPACE_COMPRESSED_IMAGE::cuda
{
    template <typename T>
    struct lz4_compressor : public detail::compressor<T>
    {
        [[nodiscard]] NAMESPACE_COMPRESSED_IMAGE::enums::codec codec() const noexcept override
        {
            return NAMESPACE_COMPRESSED_IMAGE::enums::codec::lz4_gpu;
        };

        [[nodiscard]] compression_options default_compression_opts() const noexcept override
        {
            auto opts = nvcompBatchedLZ4CompressDefaultOpts;
            opts.data_type = util::to_nvcomp_type<T>();
            if (opts.data_type == nvcompType_t::NVCOMP_TYPE_FLOAT16)
            {
                opts.data_type = nvcompType_t::NVCOMP_TYPE_SHORT;
            }
            return opts;
        };

        [[nodiscard]] decompression_options default_decompression_opts() const noexcept override
        {
            return nvcompBatchedLZ4DecompressDefaultOpts;
        };

        [[nodiscard]] size_t max_block_size() const noexcept override
        {
            return nvcompLZ4CompressionMaxAllowedChunkSize;
        };

        /// lz4's scratch is 32 KB per block whatever the block size, so the batch is a block count: 4096 blocks (64 MB at
        /// the 16 KB default, 128 MB at 32 KB). 128 MB of 32 KB blocks compressed at 8.5 GB/s vs 6.2 at 16 MB; 64 MB of
        /// 16 KB blocks is as fast as 128 MB with the compress VRAM of 32 KB blocks (full frames -27%), while 64 MB of
        /// 32 KB blocks cost +24% compress (Blue_Lagoon float). At most 128 MB, so big blocks cannot make huge batches.
        [[nodiscard]] size_t batch_bytes(const size_t block_size) const noexcept override
        {
            return std::min(4096 * block_size, size_t{128} << 20);
        }

    private:
        size_t get_temp_bytes(
            size_t block_size,
            size_t num_blocks,
            std::variant<compression_options, decompression_options> options
        ) const override
        {
            _COMPRESSED_PROFILE_FUNCTION();
            if (std::holds_alternative<compression_options>(options))
            {
                size_t temp_bytes{};
                const auto status = nvcomp_api::instance().LZ4CompressGetTempSizeAsync(
                    num_blocks,
                    block_size,
                    std::get<nvcompBatchedLZ4CompressOpts_t>(std::get<compression_options>(options)),
                    &temp_bytes,
                    block_size * num_blocks
                );

                if (status != nvcompStatus_t::nvcompSuccess)
                {
                    throw std::runtime_error(
                        std::format(
                            "lz4: Unable to retrieve the scratch bytes required for compression due to nvcomp error: '{}'",
                            util::status_t_to_string(status)
                        )
                    );
                }

                return temp_bytes;
            }

            size_t temp_bytes{};
            const auto status = nvcomp_api::instance().LZ4DecompressGetTempSizeAsync(
                num_blocks,
                block_size,
                std::get<nvcompBatchedLZ4DecompressOpts_t>(std::get<decompression_options>(options)),
                &temp_bytes,
                block_size * num_blocks
            );

            if (status != nvcompStatus_t::nvcompSuccess)
            {
                throw std::runtime_error(
                    std::format(
                        "lz4: Unable to retrieve the scratch bytes required for decompression due to nvcomp error: '{}'",
                        util::status_t_to_string(status)
                    )
                );
            }

            return temp_bytes;
        }


        size_t block_max_compressed_size(size_t block_size, compression_options& options) const override
        {
            _COMPRESSED_PROFILE_FUNCTION();
            size_t max_bytes = 0;
            const auto status = nvcomp_api::instance().LZ4CompressGetMaxOutputChunkSize(
                block_size,
                std::get<nvcompBatchedLZ4CompressOpts_t>(options),
                &max_bytes
            );

            if (status != nvcompStatus_t::nvcompSuccess)
            {
                throw std::runtime_error(
                    std::format(
                        "lz4: Unable to retrieve the maximum compressed size for a block due to nvcomp error: '{}'",
                        util::status_t_to_string(status)
                    )
                );
            }

            return max_bytes;
        }


        void compression_impl(
            size_t block_size,
            size_t num_blocks,
            const cuda_device_buffer_async<void*>& uncompressed_block_ptrs,
            const cuda_device_buffer_async<size_t>& uncompressed_block_sizes,
            cuda_device_buffer_async<std::byte>& scratch_space,
            cuda_device_buffer_async<void*>& compressed_block_ptrs,
            cuda_device_buffer_async<size_t>& compressed_block_sizes,
            cuda_device_buffer_async<nvcompStatus_t>& block_statuses,
            const compression_options& options
        ) const override
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const auto status = nvcomp_api::instance().LZ4CompressAsync(
                uncompressed_block_ptrs.get(),
                uncompressed_block_sizes.get(),
                block_size,
                num_blocks,
                scratch_space.get_raw(),
                scratch_space.bytes(),
                compressed_block_ptrs.get(),
                compressed_block_sizes.get(),
                std::get<nvcompBatchedLZ4CompressOpts_t>(options),
                block_statuses.get(),
                cudaStreamPerThread
            );

            if (status != nvcompStatus_t::nvcompSuccess)
            {
                throw std::runtime_error(
                    std::format(
                        "lz4: nvcompBatchedLZ4CompressAsync failed to launch due to nvcomp error: '{}'",
                        util::status_t_to_string(status)
                    )
                );
            }
        };

        void decompression_impl(
            size_t num_blocks,
            const cuda_device_buffer_async<const void*>& compressed_block_ptrs,
            const cuda_device_buffer_async<size_t>& compressed_block_sizes,
            cuda_device_buffer_async<std::byte>& scratch_space,
            cuda_device_buffer_async<void*>& uncompressed_block_ptrs,
            cuda_device_buffer_async<size_t>& uncompressed_block_sizes,
            cuda_device_buffer_async<nvcompStatus_t>& block_statuses,
            const decompression_options& options
        ) const override
        {
            _COMPRESSED_PROFILE_FUNCTION();
            auto block_sizes_out = cuda::make_device_buffer_async<size_t>(num_blocks);

            const auto status = nvcomp_api::instance().LZ4DecompressAsync(
                compressed_block_ptrs.get(),
                compressed_block_sizes.get(),
                uncompressed_block_sizes.get(),
                block_sizes_out.get(),
                num_blocks,
                scratch_space.get_raw(),
                scratch_space.size,
                uncompressed_block_ptrs.get(),
                std::get<nvcompBatchedLZ4DecompressOpts_t>(options),
                block_statuses.get(),
                cudaStreamPerThread
            );

            if (status != nvcompStatus_t::nvcompSuccess)
            {
                throw std::runtime_error(
                    std::format(
                        "lz4: nvcompBatchedLZ4DecompressAsync failed to launch due to nvcomp error: '{}'",
                        util::status_t_to_string(status)
                    )
                );
            }
        }
    };
} // namespace NAMESPACE_COMPRESSED_IMAGE::cuda
