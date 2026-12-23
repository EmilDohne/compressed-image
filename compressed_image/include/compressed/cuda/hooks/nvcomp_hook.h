/*
nvcomp, loaded at runtime. `nvcomp_api` resolves the batched functions of every codec the library uses by name, so that
nothing links against nvcomp.

nvcomp calls the pieces it compresses independently of each other 'chunks'. We call these blocks, as each of our chunks
is split into several of them.
*/

#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include <format>
#include <nvcomp.h>
#include <nvcomp/cascaded.h>
#include <nvcomp/deflate.h>
#include <nvcomp/gdeflate.h>
#include <nvcomp/lz4.h>
#include <nvcomp/snappy.h>
#include <nvcomp/version.h>
#include <nvcomp/zstd.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include "compressed/cuda/hooks/proc_util.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace detail
        {
            /// \brief A human-readable description of an nvcomp status.
            [[nodiscard]] constexpr std::string_view to_string(const nvcompStatus_t status) noexcept
            {
                switch (status)
                {
                case nvcompStatus_t::nvcompSuccess:
                    return "success";
                case nvcompStatus_t::nvcompErrorInvalidValue:
                    return "invalid value";
                case nvcompStatus_t::nvcompErrorNotSupported:
                    return "not supported";
                case nvcompStatus_t::nvcompErrorCannotDecompress:
                    return "cannot decompress";
                case nvcompStatus_t::nvcompErrorBadChecksum:
                    return "bad checksum";
                case nvcompStatus_t::nvcompErrorCannotVerifyChecksums:
                    return "cannot verify checksums";
                case nvcompStatus_t::nvcompErrorOutputBufferTooSmall:
                    return "output buffer too small";
                case nvcompStatus_t::nvcompErrorWrongHeaderLength:
                    return "wrong header length";
                case nvcompStatus_t::nvcompErrorAlignment:
                    return "alignment error";
                case nvcompStatus_t::nvcompErrorChunkSizeTooLarge:
                    return "chunk size too large";
                case nvcompStatus_t::nvcompErrorCannotCompress:
                    return "cannot compress";
                case nvcompStatus_t::nvcompErrorWrongInputLength:
                    return "wrong input length";
                case nvcompStatus_t::nvcompErrorCudaError:
                    return "CUDA error";
                case nvcompStatus_t::nvcompErrorInternal:
                    return "internal error";
                default:
                    return "unknown error";
                }
            }
        } // namespace detail


        /// \brief The arguments of a batched nvcomp compression call. All arrays live on the device and hold one entry
        /// per block.
        struct nvcomp_compress_batch
        {
            size_t num_blocks = 0;
            /// The size of the largest uncompressed block in bytes.
            size_t block_size = 0;
            const void* const* uncompressed_ptrs = nullptr;
            const size_t* uncompressed_sizes = nullptr;
            /// Temporary device memory of at least `compress_scratch_bytes` bytes.
            void* scratch = nullptr;
            size_t scratch_bytes = 0;
            /// Where to write each block, with room for `max_compressed_bytes` bytes.
            void* const* compressed_ptrs = nullptr;
            /// Written by the call: the compressed size of each block in bytes.
            size_t* compressed_sizes = nullptr;
            /// Written by the call.
            nvcompStatus_t* statuses = nullptr;
        };


        /// \brief The arguments of a batched nvcomp decompression call. All arrays live on the device and hold one
        /// entry per block.
        struct nvcomp_decompress_batch
        {
            size_t num_blocks = 0;
            const void* const* compressed_ptrs = nullptr;
            const size_t* compressed_sizes = nullptr;
            /// Temporary device memory of at least `decompress_scratch_bytes` bytes.
            void* scratch = nullptr;
            size_t scratch_bytes = 0;
            /// Where to write each block.
            void* const* uncompressed_ptrs = nullptr;
            /// The size of each uncompressed block in bytes.
            const size_t* uncompressed_sizes = nullptr;
            /// Written by the call: the number of bytes each block decompressed to.
            size_t* decompressed_sizes = nullptr;
            /// Written by the call.
            nvcompStatus_t* statuses = nullptr;
        };


        /// \brief The batched functions of one nvcomp codec.
        ///
        /// These have the same shape for every codec and only differ in the types of their options. Every function
        /// throws a std::runtime_error naming the nvcomp function if it fails or if nvcomp is not loaded.
        template<typename CompressOptions, typename DecompressOptions>
        class nvcomp_codec
        {
        public:
            using compress_options = CompressOptions;
            using decompress_options = DecompressOptions;

            /// \param library The nvcomp library to resolve the functions from.
            /// \param name    The codec as spelled in nvcomp's function names, e.g. "Zstd".
            nvcomp_codec(const proc::dynamic_library& library, const std::string_view name)
                : m_compress_temp_size(library, std::format("nvcompBatched{}CompressGetTempSizeAsync", name))
                , m_decompress_temp_size(library, std::format("nvcompBatched{}DecompressGetTempSizeAsync", name))
                , m_max_output_size(library, std::format("nvcompBatched{}CompressGetMaxOutputChunkSize", name))
                , m_compress(library, std::format("nvcompBatched{}CompressAsync", name))
                , m_decompress(library, std::format("nvcompBatched{}DecompressAsync", name))
            {
            }

            /// \brief The temporary device memory needed to compress `num_blocks` blocks of `block_size` bytes.
            [[nodiscard]] size_t compress_scratch_bytes(
                const size_t num_blocks,
                const size_t block_size,
                const CompressOptions& options) const
            {
                size_t bytes = 0;
                nvcomp_codec::call(
                    m_compress_temp_size,
                    num_blocks,
                    block_size,
                    options,
                    &bytes,
                    num_blocks * block_size);
                return bytes;
            }

            /// \brief The temporary device memory needed to decompress `num_blocks` blocks of `block_size` bytes.
            [[nodiscard]] size_t decompress_scratch_bytes(
                const size_t num_blocks,
                const size_t block_size,
                const DecompressOptions& options) const
            {
                size_t bytes = 0;
                nvcomp_codec::call(
                    m_decompress_temp_size,
                    num_blocks,
                    block_size,
                    options,
                    &bytes,
                    num_blocks * block_size);
                return bytes;
            }

            /// \brief The largest size a block of `block_size` bytes may compress to.
            [[nodiscard]] size_t max_compressed_bytes(const size_t block_size, const CompressOptions& options) const
            {
                size_t bytes = 0;
                nvcomp_codec::call(m_max_output_size, block_size, options, &bytes);
                return bytes;
            }

            /// \brief Enqueue the compression of a batch of blocks on `stream`.
            void compress(
                const nvcomp_compress_batch& batch,
                const CompressOptions& options,
                const cudaStream_t stream = cudaStreamPerThread) const
            {
                nvcomp_codec::call(
                    m_compress,
                    batch.uncompressed_ptrs,
                    batch.uncompressed_sizes,
                    batch.block_size,
                    batch.num_blocks,
                    batch.scratch,
                    batch.scratch_bytes,
                    batch.compressed_ptrs,
                    batch.compressed_sizes,
                    options,
                    batch.statuses,
                    stream);
            }

            /// \brief Enqueue the decompression of a batch of blocks on `stream`.
            void decompress(
                const nvcomp_decompress_batch& batch,
                const DecompressOptions& options,
                const cudaStream_t stream = cudaStreamPerThread) const
            {
                nvcomp_codec::call(
                    m_decompress,
                    batch.compressed_ptrs,
                    batch.compressed_sizes,
                    batch.uncompressed_sizes,
                    batch.decompressed_sizes,
                    batch.num_blocks,
                    batch.scratch,
                    batch.scratch_bytes,
                    batch.uncompressed_ptrs,
                    options,
                    batch.statuses,
                    stream);
            }

            /// \brief Whether the functions of the nvcomp headers have the signatures this class calls them with.
            template<
                typename CompressTempSize,
                typename DecompressTempSize,
                typename MaxOutputSize,
                typename Compress,
                typename Decompress>
            [[nodiscard]] static consteval bool matches() noexcept
            {
                return std::is_same_v<CompressTempSize, compress_temp_size_signature> &&
                       std::is_same_v<DecompressTempSize, decompress_temp_size_signature> &&
                       std::is_same_v<MaxOutputSize, max_output_size_signature> &&
                       std::is_same_v<Compress, compress_signature> && std::is_same_v<Decompress, decompress_signature>;
            }

        private:
            using compress_temp_size_signature = nvcompStatus_t(size_t, size_t, CompressOptions, size_t*, size_t);
            using decompress_temp_size_signature = nvcompStatus_t(size_t, size_t, DecompressOptions, size_t*, size_t);
            using max_output_size_signature = nvcompStatus_t(size_t, CompressOptions, size_t*);
            using compress_signature = nvcompStatus_t(
                const void* const*,
                const size_t*,
                size_t,
                size_t,
                void*,
                size_t,
                void* const*,
                size_t*,
                CompressOptions,
                nvcompStatus_t*,
                cudaStream_t);
            using decompress_signature = nvcompStatus_t(
                const void* const*,
                const size_t*,
                const size_t*,
                size_t*,
                size_t,
                void*,
                size_t,
                void* const*,
                DecompressOptions,
                nvcompStatus_t*,
                cudaStream_t);

            template<typename Signature, typename... Args>
            static void call(const proc::dynamic_function<Signature>& function, Args&&... args)
            {
                if (const nvcompStatus_t status = function(std::forward<Args>(args)...);
                    status != nvcompStatus_t::nvcompSuccess)
                {
                    throw std::runtime_error(
                        std::format("{} failed: {}", function.name(), cuda::detail::to_string(status)));
                }
            }

            proc::dynamic_function<compress_temp_size_signature> m_compress_temp_size;
            proc::dynamic_function<decompress_temp_size_signature> m_decompress_temp_size;
            proc::dynamic_function<max_output_size_signature> m_max_output_size;
            proc::dynamic_function<compress_signature> m_compress;
            proc::dynamic_function<decompress_signature> m_decompress;
        };

        using nvcomp_lz4 = nvcomp_codec<nvcompBatchedLZ4CompressOpts_t, nvcompBatchedLZ4DecompressOpts_t>;
        using nvcomp_cascaded =
            nvcomp_codec<nvcompBatchedCascadedCompressOpts_t, nvcompBatchedCascadedDecompressOpts_t>;
        using nvcomp_deflate = nvcomp_codec<nvcompBatchedDeflateCompressOpts_t, nvcompBatchedDeflateDecompressOpts_t>;
        using nvcomp_gdeflate =
            nvcomp_codec<nvcompBatchedGdeflateCompressOpts_t, nvcompBatchedGdeflateDecompressOpts_t>;
        using nvcomp_snappy = nvcomp_codec<nvcompBatchedSnappyCompressOpts_t, nvcompBatchedSnappyDecompressOpts_t>;
        using nvcomp_zstd = nvcomp_codec<nvcompBatchedZstdCompressOpts_t, nvcompBatchedZstdDecompressOpts_t>;

#define COMPRESSED_CHECK_NVCOMP_CODEC(codec, name)                                                                     \
    static_assert(                                                                                                     \
        codec::matches<                                                                                                \
            decltype(nvcompBatched##name##CompressGetTempSizeAsync),                                                   \
            decltype(nvcompBatched##name##DecompressGetTempSizeAsync),                                                 \
            decltype(nvcompBatched##name##CompressGetMaxOutputChunkSize),                                              \
            decltype(nvcompBatched##name##CompressAsync),                                                              \
            decltype(nvcompBatched##name##DecompressAsync)>(),                                                         \
        "nvcomp changed the functions of the " #name " codec")

        COMPRESSED_CHECK_NVCOMP_CODEC(nvcomp_lz4, LZ4);
        COMPRESSED_CHECK_NVCOMP_CODEC(nvcomp_cascaded, Cascaded);
        COMPRESSED_CHECK_NVCOMP_CODEC(nvcomp_deflate, Deflate);
        COMPRESSED_CHECK_NVCOMP_CODEC(nvcomp_gdeflate, Gdeflate);
        COMPRESSED_CHECK_NVCOMP_CODEC(nvcomp_snappy, Snappy);
        COMPRESSED_CHECK_NVCOMP_CODEC(nvcomp_zstd, Zstd);

#undef COMPRESSED_CHECK_NVCOMP_CODEC


        /// \brief The codecs of the nvcomp library, a process-wide singleton.
        class nvcomp_api
        {
        public:
            static nvcomp_api& instance()
            {
                static nvcomp_api api;
                return api;
            }

            nvcomp_api(const nvcomp_api&) = delete;
            nvcomp_api& operator=(const nvcomp_api&) = delete;
            nvcomp_api(nvcomp_api&&) = delete;
            nvcomp_api& operator=(nvcomp_api&&) = delete;

            [[nodiscard]] bool available() const noexcept
            {
                return m_library.loaded();
            }

            /// \brief The file name of the nvcomp library, e.g. "nvcomp64_5.dll". Empty on unsupported platforms.
            [[nodiscard]] static constexpr std::string_view library_name() noexcept
            {
#if defined(_WIN32)
                return "nvcomp64_5.dll";
#elif defined(__linux__)
                return "libnvcomp.so.5";
#else
                return {};
#endif
            }

            /// \brief The file nvcomp was loaded from, or nullopt if it is not loaded.
            [[nodiscard]] std::optional<std::string> library_path() const
            {
                return m_library.path();
            }

            /// \brief The nvcomp version of the headers this was compiled against, as (major, minor, patch).
            ///
            /// nvcomp has no function to query the version of the loaded library.
            [[nodiscard]] static constexpr std::tuple<int, int, int> version() noexcept
            {
                return {NVCOMP_VER_MAJOR, NVCOMP_VER_MINOR, NVCOMP_VER_PATCH};
            }

            [[nodiscard]] const nvcomp_lz4& lz4() const noexcept
            {
                return m_lz4;
            }

            [[nodiscard]] const nvcomp_cascaded& cascaded() const noexcept
            {
                return m_cascaded;
            }

            [[nodiscard]] const nvcomp_deflate& deflate() const noexcept
            {
                return m_deflate;
            }

            [[nodiscard]] const nvcomp_gdeflate& gdeflate() const noexcept
            {
                return m_gdeflate;
            }

            [[nodiscard]] const nvcomp_snappy& snappy() const noexcept
            {
                return m_snappy;
            }

            [[nodiscard]] const nvcomp_zstd& zstd() const noexcept
            {
                return m_zstd;
            }

        private:
            nvcomp_api() = default;

            // The library has to be declared before the codecs as these are resolved from it on construction.
            proc::dynamic_library m_library{std::string(nvcomp_api::library_name())};

            nvcomp_lz4 m_lz4{m_library, "LZ4"};
            nvcomp_cascaded m_cascaded{m_library, "Cascaded"};
            nvcomp_deflate m_deflate{m_library, "Deflate"};
            nvcomp_gdeflate m_gdeflate{m_library, "Gdeflate"};
            nvcomp_snappy m_snappy{m_library, "Snappy"};
            nvcomp_zstd m_zstd{m_library, "Zstd"};
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
