#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <blosc2.h>
#include <chrono>
#include <cstring>
#include <execution>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <span>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <vector>

#ifdef COMPRESSED_IMAGE_OIIO_AVAILABLE
#include <OpenImageIO/filesystem.h>
#include <OpenImageIO/imageio.h>
#endif

#include <BS_thread_pool.hpp>

#include "blosc2/lazyschunk.h"
#include "blosc2/schunk.h"

#include "channel.h"
#include "constants.h"
#include "detail/oiio_util.h"
#include "detail/scoped_timer.h"
#include "image_algo.h"
#include "json_alias.h"
#include "macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace detail
    {
        /// The level reduction of each channel, from the image alone (no user input), in this order:
        /// cryptomatte ID / coverage ranks `<name>NN.*` of every `cryptomatte/<key>/name` = <name> in the metadata
        /// take the top-left pixel (all ranks of a layer share it, so ID and coverage stay paired) and the preview
        /// `<name>.*` the mean; a name component in the OpenEXR ID names (id, objectid, materialid, particleid,
        /// instanceid, optionally suffixed 0/1), a channel named Z / ZBack, or a layer named z / depth / zdepth take
        /// the top-left pixel; everything else (beauty, alpha, normals, position, AOVs) the mean.
        ///
        /// ponytail: the source file's UINT channel type is not known after the read converts it; pass it in if
        /// uint ID channels with other names turn up.
        inline std::vector<enums::reduction> classify_reductions(
            const std::vector<std::string>& names,
            const json_ordered& metadata,
            const size_t count)
        {
            auto lower = [](std::string text)
            {
                std::transform(
                    text.begin(),
                    text.end(),
                    text.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                return text;
            };
            std::vector<std::string> crypto_layers;
            if (metadata.is_object())
            {
                for (const auto& [key, value] : metadata.items())
                {
                    if (key.starts_with("cryptomatte/") && key.ends_with("/name") && value.is_string() &&
                        std::count(key.begin(), key.end(), '/') == 2)
                    {
                        crypto_layers.push_back(value.get<std::string>());
                    }
                }
            }
            const std::array<std::string_view, 5> id_names =
                {"id", "objectid", "materialid", "particleid", "instanceid"};
            std::vector<enums::reduction> result(count, enums::reduction::box);
            for (size_t idx = 0; idx < std::min(count, names.size()); ++idx)
            {
                const std::string& name = names[idx];
                bool nearest = false;
                bool preview = false;
                for (const auto& layer : crypto_layers)
                {
                    if (name.size() > layer.size() + 3 && name.starts_with(layer) &&
                        std::isdigit(static_cast<unsigned char>(name[layer.size()])) &&
                        std::isdigit(static_cast<unsigned char>(name[layer.size() + 1])) &&
                        name[layer.size() + 2] == '.')
                    {
                        nearest = true;
                    }
                    else if (name.starts_with(layer + "."))
                    {
                        preview = true;
                    }
                }
                if (!nearest && !preview)
                {
                    const std::string lowered = lower(name);
                    std::vector<std::string> parts;
                    for (size_t begin = 0, end = 0; end != std::string::npos; begin = end + 1)
                    {
                        end = lowered.find('.', begin);
                        parts.push_back(
                            lowered.substr(begin, end == std::string::npos ? std::string::npos : end - begin));
                    }
                    nearest = lowered == "z" || lowered == "zback";
                    for (size_t part = 0; part < parts.size(); ++part)
                    {
                        std::string_view word = parts[part];
                        if (word.size() > 1 && (word.back() == '0' || word.back() == '1'))
                        {
                            word.remove_suffix(1);
                        }
                        if (std::find(id_names.begin(), id_names.end(), word) != id_names.end() ||
                            std::find(id_names.begin(), id_names.end(), std::string_view(parts[part])) !=
                                id_names.end())
                        {
                            nearest = true;
                        }
                        if (part + 1 < parts.size() &&
                            (parts[part] == "z" || parts[part] == "depth" || parts[part] == "zdepth"))
                        {
                            nearest = true;
                        }
                    }
                }
                result[idx] = nearest ? enums::reduction::nearest : enums::reduction::box;
            }
            return result;
        }
    } // namespace detail

    /// What `image<T>::read` reads; how it compresses is a separate `params`.
    template<typename T>
    struct read_options
    {
        /// The subimage (part) of a multi-part file.
        int subimage = 0;
        /// The channels to read, in any order; the image keeps them in the file's order. Empty reads every channel.
        /// Exclusive with `channel_indices`.
        std::vector<std::string> channel_names{};
        /// The channels to read by their index in the file. Exclusive with `channel_names`.
        std::vector<int> channel_indices{};
        /// If set, called on every band of every channel after it is read and before it is compressed (e.g. a colour
        /// conversion), as `postprocess(channel index in the file, the band's pixels)`. A band is whole scanlines of
        /// one channel: one chunk row with a cpu codec, about 32 MB across the channels read together with a gpu
        /// codec. It runs on worker threads, at most two calls at once on different bands, so it must be thread-safe;
        /// an exception it throws propagates out of `read`.
        std::function<void(size_t, std::span<T>)> postprocess{};
    };

    /// Compressed Image representation with easy access to different channels. Internally functions very similar to an
    /// NDArray with the important distinction that the number of dimensions is fixed to be 3-Dimensional (width,
    /// height, channels). They are laid out in scanline order with each channel being its own distinct object which may
    /// have any size.
    ///
    /// The image is stored in a non-resizable fashion so whatever the resolution was going into it, is what the image
    /// will be. To rescale or refit the image a new `image` has to be constructed.
    ///
    /// The data is compressed in-memory, and we store it as part of a blosc2 super-chunk, which is essentially a 3d
    /// array of super-chunk -> chunk -> block. Where having the block size fit into L1 cache and the Chunk size into L3
    /// cache is desirable as each block can be handled by a single cpu core while the chunk fits well within shared L3
    /// memory.
    template<typename T>
    struct image
    {
        /// \name Types
        ///@{

        using value_type = T;
        using read_options = NAMESPACE_COMPRESSED_IMAGE::read_options<T>;
        ///@}

        /// \name Construction and reading
        ///@{

        image() = default;
        image(image&&) = default;
        image& operator=(image&&) = default;
        image(const image&) = delete;
        image& operator=(const image&) = delete;
        ~image() = default;


        /// \brief Construct an image by compressing planar channels straight from device (gpu) memory.
        ///
        /// With a gpu codec every chunk of every channel goes through batched nvcomp calls and the data never leaves
        /// the device; with a cpu codec each channel is downloaded and compressed on the host.
        ///
        /// \param channels      One device buffer of width * height elements per channel; only read.
        /// \param width         The width of the image in pixels.
        /// \param height        The height of the image in pixels.
        /// \param channel_names Optional channel names: none, or one per channel.
        /// \param compression   How to compress; the codec defaults to `lz4_gpu`.
        /// \param stream        If given, the channels are read only after the work already enqueued on it.
        ///
        /// \throws std::invalid_argument if a buffer has the wrong size or is not device memory, the names do not
        ///         match the channels, or on invalid `compression` parameters.
        image(
            std::vector<cuda::device_span<const T>> channels,
            size_t width,
            size_t height,
            std::vector<std::string> channel_names = {},
            const params& compression = {},
            std::optional<cudaStream_t> stream = std::nullopt)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            m_width = width;
            m_height = height;
            m_channel_names = validate_channel_names(std::move(channel_names), channels.size());
            for (const auto& channel : channels)
            {
                cuda::validate_device_span(channel, width * height, "compressed::image");
            }

            // Resolved once, so a missing gpu warns once rather than once per channel.
            const auto resolved = detail::resolve_params(
                compression,
                enums::codec::lz4_gpu,
                detail::layout_hint{width, height, channels.size(), sizeof(T)});
            if (!enums::is_gpu_codec(resolved.codec))
            {
                for (const auto& channel : channels)
                {
                    m_channels.emplace_back(channel, width, height, resolved.as_params(), stream);
                }
                this->finish_levels(resolved, nullptr);
                return;
            }
            auto levels = make_gpu_levels(resolved, width, height, m_channel_names, {}, channels.size());
            for (auto& schunk : detail::compress_gpu<T>(
                     std::span<const cuda::device_span<const T>>(channels),
                     width,
                     resolved,
                     stream,
                     levels.get(),
                     m_channel_names))
            {
                m_channels.emplace_back(schunk_var<T>(std::move(schunk)), width, height, resolved.as_params());
            }
            this->link_colour_groups(resolved);
            this->finish_levels(resolved, levels.get());
        }

        /// Constructs an image object with the specified channels, dimensions, and optional compression parameters.
        ///
        /// Example:
        /// \code{.cpp}
        /// std::vector<std::span<const uint8_t>> channels = ...;
        /// compressed::image<uint8_t> my_image(channels, 1920, 1080, {"r", "g", "b"}, {.codec =
        /// compressed::enums::codec::zstd});
        /// \endcode
        ///
        /// \param channels A vector of spans containing the image channels (each channel is a 2D array of pixel data).
        ///					on construction these will be compressed thus the data can be safely freed after this
        /// function.
        /// \param width The width of the image in pixels.
        /// \param height The height of the image in pixels.
        /// \param channel_names Optional channel names: none, or one per channel.
        /// \param compression How to compress; the codec defaults to `lz4`.
        ///
        /// \throws std::invalid_argument if a channel does not hold width * height elements, the names do not match the
        ///         channels, or on invalid `compression` parameters.
        image(
            std::vector<std::span<const T>> channels,
            size_t width,
            size_t height,
            std::vector<std::string> channel_names = {},
            const params& compression = {})
        {
            _COMPRESSED_PROFILE_FUNCTION();
            m_width = width;
            m_height = height;
            m_channel_names = validate_channel_names(std::move(channel_names), channels.size());
            for (size_t idx = 0; idx < channels.size(); ++idx)
            {
                if (channels[idx].size() != width * height)
                {
                    throw std::invalid_argument(
                        std::format(
                            "Invalid channel data passed for channel {}. Expected its size to match up to width *"
                            " height ({} * {}) which would be {:L}. Instead received {:L}",
                            idx,
                            width,
                            height,
                            width * height,
                            channels[idx].size()));
                }
            }

            // Resolved once, so a missing gpu warns once rather than once per channel.
            const auto resolved = detail::resolve_params(
                compression,
                enums::codec::lz4,
                detail::layout_hint{width, height, channels.size(), sizeof(T)});
            // A single channel batches its own chunks (see schunk's constructor), so only several channels gain from
            // being batched together.
            auto levels = make_gpu_levels(resolved, width, height, m_channel_names, {}, channels.size());
            if (enums::is_gpu_codec(resolved.codec) && (channels.size() > 1 || levels))
            {
                for (auto& schunk : detail::compress_gpu<T>(
                         std::span<const std::span<const T>>(channels),
                         width,
                         resolved,
                         std::nullopt,
                         levels.get(),
                         m_channel_names))
                {
                    m_channels.emplace_back(schunk_var<T>(std::move(schunk)), width, height, resolved.as_params());
                }
                this->link_colour_groups(resolved);
                this->finish_levels(resolved, levels.get());
                return;
            }
            this->construct_cpu_channels(channels, width, height, resolved);
            this->finish_levels(resolved, nullptr);
        }

        /// Constructs an image from host vectors, see the `std::span` constructor.
        image(
            const std::vector<std::vector<T>>& channels,
            size_t width,
            size_t height,
            std::vector<std::string> channel_names = {},
            const params& compression = {})
            : image(
                  std::vector<std::span<const T>>(channels.begin(), channels.end()),
                  width,
                  height,
                  std::move(channel_names),
                  compression)
        {
        }

        /// Constructs an image object with the specified channels and dimensions, optionally passing channel names.
        ///
        /// \param channels A vector of compressed::channel instances to initialize the image with.
        /// \param width The width of the image in pixels.
        /// \param height The height of the image in pixels.
        /// \param channel_names Optional channel names: none, or one per channel.
        ///
        /// \throws std::invalid_argument if a channel's size, block size or chunk size differs from the image's (or
        ///         the first channel's), or the names do not match the channels.
        image(
            std::vector<NAMESPACE_COMPRESSED_IMAGE::channel<T>> channels,
            size_t width,
            size_t height,
            std::vector<std::string> channel_names = {})
        {
            _COMPRESSED_PROFILE_FUNCTION();
            m_width = width;
            m_height = height;
            auto names = validate_channel_names(std::move(channel_names), channels.size());
            for (size_t idx = 0; idx < channels.size(); ++idx)
            {
                this->validate_channel(channels[idx], names.empty() ? std::to_string(idx) : names[idx]);
                m_channels.push_back(std::move(channels[idx]));
            }
            m_channel_names = std::move(names);
        }

        ///@}


#ifdef COMPRESSED_IMAGE_OIIO_AVAILABLE

        /// \name Construction and reading
        ///@{

        /// \brief Read an image file with OpenImageIO, compressing it while it is read.
        ///
        /// Requires CompressedImage to have been compiled with OpenImageIO support.
        ///
        /// The file is read in bands that are compressed on the fly, so this takes a fraction of the memory of a plain
        /// OpenImageIO read at about the same speed. On an image that is well compressible this can easily achieve a
        /// compression ratio of 5-10x.
        ///
        /// The type does not have to match that of the underlying image as OpenImageIO will take care of converting the
        /// files into the specified format. It is perfectly valid to read a floating point image as e.g. uint16_t etc.
        ///
        /// Example:
        /// \code{.cpp}
        /// auto beauty = compressed::image<float>::read("beauty.exr");
        ///
        /// // Only the RGB channels, adding 1 to every value before it is compressed, with the gpu zstd codec.
        /// auto rgb = compressed::image<float>::read(
        ///     "beauty.exr",
        ///     {
        ///         .channel_names = {"R", "G", "B"},
        ///         .postprocess = [](size_t, std::span<float> band)
        ///         {
        ///             std::ranges::for_each(band, [](float& value) { value += 1.0f; });
        ///         }
        ///     },
        ///     {.codec = compressed::enums::codec::zstd_gpu}
        /// );
        /// \endcode
        ///
        /// \param filepath The file path of the image to read.
        /// \param options What to read: the subimage, the channels and an optional postprocess.
        /// \param compression How to compress; the codec defaults to `lz4`.
        /// \return A compressed image instance.
        ///
        /// \throws std::filesystem::filesystem_error if the file does not exist.
        /// \throws std::runtime_error if OpenImageIO cannot open it.
        /// \throws std::invalid_argument if the options or compression parameters are invalid.
        /// \throws std::out_of_range if the subimage or a requested channel does not exist.
        static image read(
            const std::filesystem::path& filepath,
            const read_options& options = {},
            const params& compression = {});

        /// \brief Read an image from an already opened OpenImageIO input, compressing it while it is read.
        ///
        /// See the path overload; this one lets you open the input yourself (e.g. with a configuration or IOProxy).
        ///
        /// \param input_ptr The opened OIIO input pointer.
        /// \param options What to read: the subimage, the channels and an optional postprocess.
        /// \param compression How to compress; the codec defaults to `lz4`.
        /// \return A compressed image instance.
        ///
        /// \throws std::invalid_argument if the input is null or the options or compression parameters are invalid.
        /// \throws std::out_of_range if the subimage or a requested channel does not exist.
        static image read(
            std::unique_ptr<OIIO::ImageInput> input_ptr,
            const read_options& options = {},
            const params& compression = {});

        /// \brief Read a compressed image from an in-memory encoded image buffer via OpenImageIO.
        ///
        /// This is the in-memory counterpart to \ref read. Instead of a path on disk it takes a buffer
        /// containing a full encoded image (e.g. the bytes of an `.exr`/`.png` file) and an OpenImageIO
        /// IOProxy is used to decode it without touching the filesystem. See GitHub issue #7.
        ///
        /// \param buffer      The encoded image bytes.
        /// \param format      Format/extension hint used to select the OpenImageIO reader, e.g. "exr", "png".
        /// \param options     What to read: the subimage, the channels and an optional postprocess.
        /// \param compression How to compress; the codec defaults to `lz4`.
        /// \throws std::runtime_error if the buffer cannot be decoded, otherwise as `read`.
        static image read_from_memory(
            std::span<const std::byte> buffer,
            const std::string& format,
            const read_options& options = {},
            const params& compression = {});

        ///@}

        /// \name Metadata
        ///@{

        /// \brief Read the metadata from the openimageio pointer into a json representation
        /// \return The metadata encoded as json. This does not recursively parse jsons!
        static json_ordered read_oiio_metadata(const OIIO::ImageSpec& spec);

        /// \brief Read the metadata from the file into a json representation
        ///
        /// \throws std::filesystem::filesystem_error if the file does not exist, std::runtime_error if it cannot be
        ///         opened.
        ///
        /// \return The metadata encoded as json. This does not recursively parse jsons!
        static json_ordered read_oiio_metadata(const std::filesystem::path& filepath);

        ///@}

        /// \name Writing
        ///@{

        /// \brief Write the image to disk via OpenImageIO.
        ///
        /// The output format is inferred from the file extension (e.g. `.exr`, `.tif`, `.png`).
        ///
        /// The image is written in bands of whole scanlines: each band is region-read from every channel,
        /// interleaved and written. Peak extra memory is therefore about two bands (~32 MB) rather than the whole
        /// uncompressed image, mirroring the streaming behaviour of the `read()` methods.
        ///
        /// Channel names (if set) and simple scalar metadata (string / integer / float) are written to
        /// the file; array-valued metadata is currently not written back
        /// (handled by the internal `detail::param_value` helpers).
        ///
        /// \param filepath The destination path; its extension selects the output format.
        /// \throws std::runtime_error if the image has no channels or the file cannot be created/written.
        void write(const std::filesystem::path& filepath) const;

        ///@}

#endif // COMPRESSED_IMAGE_OIIO_AVAILABLE

        /// \name Channel management
        ///@{

        /// Adds a compressed channel to the image.
        ///
        /// This method moves the provided channel into the image's internal storage, adding it to the list of channels.
        ///
        /// Example:
        /// \code{.cpp}
        /// compressed::channel<uint8_t> channel = ...;
        /// my_image.add_channel(std::move(channel));
        /// \endcode
        ///
        /// \param _channel The channel to be added to the image.
        /// \param name The channel's name: required when the image's channels are named, not allowed when they are not
        ///             (an image without channels takes either).
        ///
        /// \throws std::invalid_argument if the channel's size, block size or chunk size differs from the image's, or
        ///         the name does not follow the rule above.
        void add_channel(
            NAMESPACE_COMPRESSED_IMAGE::channel<T> _channel,
            std::optional<std::string> name = std::nullopt)
        {
            this->validate_channel(_channel, name.value_or(std::to_string(m_channels.size())));
            if (!m_channels.empty() && m_channel_names.empty() == name.has_value())
            {
                throw std::invalid_argument(
                    std::format(
                        "Cannot add channel '{}': the image's channels are {}, so the new one must {}.",
                        name.value_or(std::to_string(m_channels.size())),
                        m_channel_names.empty() ? "unnamed" : "named",
                        m_channel_names.empty() ? "have no name" : "have a name too"));
            }
            if (name)
            {
                m_channel_names.push_back(std::move(*name));
            }
            m_channels.push_back(std::move(_channel));
        }

        /// Adds a channel to the image.
        ///
        /// This method moves the provided channel into the image's internal storage, compressing it and adding it to
        /// the list of channels.
        ///
        /// Example:
        /// \code{.cpp}
        /// std::span<const T> channel = ...;
        /// my_image.add_channel(channel, 1920, 1080, "red");
        /// \endcode
        ///
        /// \param data The channel to be added to the image.
        /// \param width The width of the channel
        /// \param height The height of the channel
        /// \param name (Optional) Channel name of the channel to be inserted. If no channel names are set this argument
        /// is ignored.
        /// \param compression How to compress. An unset codec takes the image's codec and level (lz4 for an image
        ///                    without channels); unset block / chunk / tile sizes take the image's, which every
        ///                    channel shares.
        void add_channel(
            std::span<const T> data,
            size_t width,
            size_t height,
            std::optional<std::string> name = std::nullopt,
            params compression = {})
        {
            if (!m_channels.empty())
            {
                const auto& first = m_channels.front();
                // The level only follows the codec: zstd at lz4's level 9 would be zstd-22, ~200x slower.
                if (!compression.codec)
                {
                    compression.codec = first.codec();
                    compression.level = compression.level.value_or(first.level());
                }
                compression.block_bytes = compression.block_bytes.value_or(this->block_bytes());
                compression.chunk_bytes = compression.chunk_bytes.value_or(this->chunk_bytes());
                if (!compression.tile_width && !compression.tile_height)
                {
                    compression.tile_width = first.tile_width();
                    compression.tile_height = first.tile_height();
                }
            }
            this->add_channel(
                NAMESPACE_COMPRESSED_IMAGE::channel<T>(data, width, height, compression),
                std::move(name));
        }


        /// Remove a channel by its index.
        ///
        /// \param index The index of the channel to remove.
        /// \throws std::out_of_range if the index is out of bounds.
        void remove_channel(size_t index)
        {
            // Extract the channel and let it exit the scope to destruct
            auto channel = this->extract_channel(index);
        }

        /// Remove a channel by its name.
        ///
        /// \param name The name of the channel to remove.
        /// \throws std::out_of_range if the channel name is invalid.
        void remove_channel(const std::string_view name)
        {
            // Extract the channel and let it exit the scope to destruct
            auto channel = this->extract_channel(name);
        }

        /// Extracts a channel by its index.
        ///
        /// Remove the channel from the image and gives you full control over the channel. Also erases
        /// its channel name.
        ///
        /// \param index The index of the channel to retrieve.
        /// \return The channel object.
        /// \throws std::out_of_range if the index is out of bounds.
        NAMESPACE_COMPRESSED_IMAGE::channel<T> extract_channel(size_t index)
        {
            if (index >= m_channels.size())
            {
                throw std::out_of_range("Channel index out of range");
            }
            auto ret = std::move(m_channels[index]);

            m_channels.erase(m_channels.begin() + index);
            // An unnamed image has no names to keep in sync.
            if (!m_channel_names.empty())
            {
                m_channel_names.erase(m_channel_names.begin() + index);
            }

            return ret;
        }

        /// Extracts a channel by its name.
        ///
        /// Remove the channel from the image and gives you full control over the channel. Also erases
        /// its channel name.
        ///
        /// \param name The name of the channel to retrieve.
        /// \return The channel object.
        /// \throws std::out_of_range if the channel name is invalid.
        NAMESPACE_COMPRESSED_IMAGE::channel<T> extract_channel(const std::string_view name)
        {
            size_t index = channel_index(name);
            return extract_channel(index);
        }

        ///@}

        /// \name Statistics
        ///@{

        /// \brief Prints statistical information about the image file structure.
        ///
        /// This function outputs various details about the compressed image,
        /// including dimensions, number of channels, compression ratio, and metadata.
        ///
        /// Example output:
        ///
        ///		Statistics for image buffer:
        ///		 Width:             1024
        ///		 Height:            768
        ///		 Channels:          3
        ///		 Channelnames:      [R, G, B]
        ///		 --------------
        ///		 Compressed Size:   123456 bytes
        ///		 Uncompressed Size: 3145728 bytes
        ///		 Compression ratio: 25.5x
        ///		 Num Chunks:        512
        ///		 Metadata:
        ///		 {
        ///		    "author": "User",
        ///		    "timestamp": "2024-03-15"
        ///		 }
        void print_statistics() const
        {
            size_t num_chunks = 0;
            for (const auto& channel : m_channels)
            {
                num_chunks += channel.num_chunks();
            }

            std::cout << "Statistics for image buffer:" << std::endl;
            std::cout << " Width:             " << m_width << std::endl;
            std::cout << " Height:            " << m_height << std::endl;
            std::cout << " Channels:          " << m_channels.size() << std::endl;
            std::cout << " Channelnames:      [";

            for (size_t i = 0; i < m_channel_names.size(); ++i)
            {
                std::cout << m_channel_names[i];
                if (i < m_channel_names.size() - 1)
                {
                    std::cout << ", ";
                }
            }

            std::cout << "]" << std::endl;
            std::cout << " --------------     " << std::endl;
            std::cout << " Compressed Size:   " << this->compressed_bytes() << " bytes" << std::endl;
            std::cout << " Uncompressed Size: " << this->uncompressed_bytes() << " bytes" << std::endl;
            std::cout << " Compression ratio: " << this->compression_ratio() << "x" << std::endl;
            std::cout << " Num Chunks:        " << num_chunks << std::endl;
            std::cout << " Metadata:          " << "\n " << m_metadata.dump(4) << std::endl;
        }


        /// The compressed size of all channels; gpu chunks that share their bytes (see
        /// compressor::share_duplicates) count once, so this can be less than the sum over the channels.
        size_t compressed_bytes() const
        {
            size_t total_compressed = 0;
            std::unordered_set<const void*> shared;
            std::vector<const cuda::compressed_chunk<T>*> chunks;
            for (const auto& channel : m_channels)
            {
                if (!channel.gpu_chunks(chunks))
                {
                    total_compressed += channel.compressed_bytes();
                    continue;
                }
                for (const auto* chunk : chunks)
                {
                    if (chunk->csize() == 0 || shared.insert(chunk->compressed_data.get()).second)
                    {
                        total_compressed += chunk->csize();
                    }
                }
            }
            return total_compressed;
        }

        size_t uncompressed_bytes() const
        {
            size_t total_uncompressed = 0;
            for (const auto& channel : m_channels)
            {
                total_uncompressed += channel.uncompressed_bytes();
            }
            return total_uncompressed;
        }

        /// Return the compression ratio over all channels.
        double compression_ratio() const noexcept
        {
            const size_t compressed_bytes = std::max(size_t{1}, this->compressed_bytes());
            const size_t uncompressed_bytes = std::max(size_t{1}, this->uncompressed_bytes());
            return static_cast<double>(uncompressed_bytes) / compressed_bytes;
        }

        ///@}


        /// \name Iteration
        ///@{

        auto begin() noexcept
        {
            return m_channels.begin();
        }
        auto begin() const noexcept
        {
            return m_channels.begin();
        }
        auto end() noexcept
        {
            return m_channels.end();
        }
        auto end() const noexcept
        {
            return m_channels.end();
        }
        ///@}


        /// \name Channel access
        ///@{

        /// Retrieves a reference to a channel by its index.
        ///
        /// \param index The index of the channel to retrieve.
        /// \return A reference to the requested channel.
        /// \throws std::out_of_range if the index is out of bounds.
        NAMESPACE_COMPRESSED_IMAGE::channel<T>& channel(size_t index)
        {
            if (index >= m_channels.size())
            {
                throw std::out_of_range("Channel index out of range");
            }
            return m_channels[index];
        }

        /// Retrieves a reference to a channel by its name.
        ///
        /// \param name The name of the channel to retrieve.
        /// \return A reference to the requested channel.
        /// \throws std::out_of_range if the channel name is invalid.
        NAMESPACE_COMPRESSED_IMAGE::channel<T>& channel(const std::string_view name)
        {
            size_t index = channel_index(name);
            return m_channels[index];
        }

        /// \copydoc channel(size_t)
        const NAMESPACE_COMPRESSED_IMAGE::channel<T>& channel(size_t index) const
        {
            return m_channels.at(index);
        }

        /// \copydoc channel(const std::string_view)
        const NAMESPACE_COMPRESSED_IMAGE::channel<T>& channel(const std::string_view name) const
        {
            return m_channels[channel_index(name)];
        }

        /// Retrieves references to multiple channels by name and returns them as a tuple.
        ///
        /// Can be used with structured bindings to quickly get the specified channels from an image.
        /// These are returned as references (but don't have to be bound as such)
        ///
        /// Example:
        ///
        /// \code{.cpp}
        /// compressed::image<float> my_image = ...;
        /// auto [r, g, b] = my_image.channels("r", "g", "b");
        /// \endcode
        ///
        /// \tparam Args Variadic template arguments, each convertible to std::string.
        /// \param channel_names The names of the channels to retrieve.
        /// \return A tuple containing references to the requested channels.
        template<typename... Args>
            requires(std::conjunction_v<std::is_constructible<std::string, Args>...>)
        auto channels(Args... channel_names)
        {
            return std::tie(this->channel(std::forward<Args>(channel_names))...);
        }

        /// Retrieves references to multiple channels by index and returns them as a tuple.
        ///
        /// Can be used with structured bindings to quickly get the specified channels from an image.
        /// These are returned as references (but don't have to be bound as such)
        ///
        /// Example:
        ///
        /// \code{.cpp}
        /// compressed::image<float> my_image = ...;
        /// auto [r, g, b] = my_image.channels(0, 1, 2);
        /// \endcode
        ///
        /// \tparam Args Variadic template arguments, each convertible to size_t.
        /// \param channel_indices The indices of the channels to get
        /// \return A tuple containing references to the requested channels.
        template<typename... Args>
            requires(std::conjunction_v<std::is_convertible<Args, size_t>...>)
        auto channels(Args... channel_indices)
        {
            return std::tie(this->channel(std::forward<Args>(channel_indices))...);
        }

        /// Retrieves references to all of the channels in the image
        ///
        /// \return A vector containing references to the all the channels.
        std::vector<NAMESPACE_COMPRESSED_IMAGE::channel<T>>& channels()
        {
            return m_channels;
        }

        /// Retrieves const references to all of the channels in the image
        ///
        /// \return A vector containing references to the all the channels.
        const std::vector<NAMESPACE_COMPRESSED_IMAGE::channel<T>>& channels() const
        {
            return m_channels;
        }

        /// \brief Decompress every channel straight into device (gpu) memory, one planar buffer per channel.
        ///
        /// Gpu-compressed channels are decompressed on the device in batched calls across all channels and never
        /// touch the host; cpu-compressed or lazy channels are decompressed on the host and uploaded.
        ///
        /// \param outputs One device buffer of width * height elements per channel, in channel order.
        /// \param stream  If given, the call is asynchronous: ordered after the work already enqueued on this
        ///                stream, and work enqueued on it afterwards sees the results. Without it the call returns
        ///                once every buffer is ready. Per-block status checks only happen in the synchronous form.
        ///
        /// \throws std::invalid_argument on a buffer count or size mismatch, or a buffer that is not device memory.
        void get_decompressed(
            std::span<const cuda::device_span<T>> outputs,
            std::optional<cudaStream_t> stream = std::nullopt) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            this->validate_output_count(outputs.size());
            for (const auto& output : outputs)
            {
                cuda::validate_device_span(output, m_width * m_height, "compressed::image::get_decompressed");
            }

            // All gpu channels of one codec: a single batched decompression across every channel.
            std::vector<const cuda::compressed_chunk<T>*> chunks;
            std::vector<cuda::device_pitched_span<T>> chunk_outputs;
            if (this->batched_gpu_chunks(outputs, chunks, chunk_outputs))
            {
                auto compressor = cuda::make_compressor<T>(m_channels.front().m_codec);
                std::visit(
                    [&](auto& _compressor)
                    {
                        _compressor.decompress_batch(
                            std::span<const cuda::compressed_chunk<T>* const>(chunks),
                            std::span<const cuda::device_pitched_span<T>>(chunk_outputs),
                            stream);
                    },
                    compressor);
                return;
            }
            for (size_t idx = 0; idx < m_channels.size(); ++idx)
            {
                m_channels[idx].get_decompressed(outputs[idx], stream);
            }
        }

        /// \brief Decompress every channel into host memory owned by the caller, one planar buffer per channel.
        ///
        /// Gpu-compressed channels are decompressed in batched calls across all channels, cpu-compressed channels in
        /// parallel with one task per chunk of every channel. Nothing is written to a buffer before its data is
        /// decoded, so uninitialized buffers (e.g. numpy.empty) are first touched by the decoder, and reused buffers
        /// cost no page faults at all.
        ///
        /// \param outputs One host buffer of width * height elements per channel, in channel order.
        ///
        /// \throws std::invalid_argument on a buffer count or size mismatch.
        void get_decompressed(std::span<const std::span<T>> outputs) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            this->decompress_into(outputs, false);
        }

        /// \brief Decompress all of the channels and return them in planar fashion, one vector per channel.
        ///
        /// \note The vectors are value-initialized (zero-filled) before decoding, spread over threads; to skip that,
        ///       pass your own buffers to the span overload.
        ///
        /// \return A vector of decompressed channel data, where each inner vector corresponds to a channel.
        std::vector<std::vector<T>> get_decompressed() const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            std::vector<std::vector<T>> result(m_channels.size());
            // A std::vector cannot skip its zero-fill; doing it per channel in parallel at least spreads the fill
            // and the first-touch page faults over threads instead of paying them all on this one.
            std::for_each(
                std::execution::par,
                result.begin(),
                result.end(),
                [&](auto& channel) { channel.resize(m_width * m_height); });
            std::vector<std::span<T>> outputs(result.begin(), result.end());
            this->decompress_into(std::span<const std::span<T>>(outputs), true);
            return result;
        }

        /// \brief Decompress a region of every channel into host memory owned by the caller, one buffer per channel.
        ///
        /// Only the chunks the region overlaps are decompressed, every channel in the same batched calls, see
        /// `channel::get_decompressed(region, std::span)` for the layout of each buffer.
        ///
        /// \param area    The region to decompress; it must lie inside the image.
        /// \param outputs One host buffer of area.width * area.height elements per channel, in channel order.
        ///
        /// \throws std::out_of_range if the region exceeds the image.
        /// \throws std::invalid_argument on a buffer count or size mismatch.
        void get_decompressed(const region& area, std::span<const std::span<T>> outputs) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            this->validate_output_count(outputs.size());
            if (area.width == m_width && area.height == m_height && area.size() > 0)
            {
                this->get_decompressed(outputs);
                return;
            }
            this->read_region(this->all_channel_indices(), area, outputs, std::nullopt);
        }

        /// \brief Decompress a region of the channels `channels` (logical indices, any order) into host memory, one
        /// buffer per requested channel in the order requested; only those channels are decompressed.
        ///
        /// \throws std::out_of_range if the region exceeds the image or an index does not exist.
        /// \throws std::invalid_argument on a buffer count or size mismatch.
        void get_decompressed(
            const region& area,
            std::span<const size_t> channels,
            std::span<const std::span<T>> outputs) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            this->read_region(std::vector<size_t>(channels.begin(), channels.end()), area, outputs, std::nullopt);
        }

        /// \brief Decompress a region of every channel straight into device (gpu) memory, one buffer per channel.
        ///
        /// \param area    The region to decompress; it must lie inside the image.
        /// \param outputs One device buffer of area.width * area.height elements per channel, in channel order.
        /// \param stream  If given, the call is asynchronous on this stream, see the whole-image device overload.
        ///
        /// \throws std::out_of_range if the region exceeds the image.
        /// \throws std::invalid_argument on a buffer count or size mismatch, or a buffer that is not device memory.
        void get_decompressed(
            const region& area,
            std::span<const cuda::device_span<T>> outputs,
            std::optional<cudaStream_t> stream = std::nullopt) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            this->validate_output_count(outputs.size());
            if (area.width == m_width && area.height == m_height && area.size() > 0)
            {
                this->get_decompressed(outputs, stream);
                return;
            }
            this->read_region(this->all_channel_indices(), area, outputs, stream);
        }

        /// \brief Decompress a region of the channels `channels` straight into device memory, see the host overload.
        void get_decompressed(
            const region& area,
            std::span<const size_t> channels,
            std::span<const cuda::device_span<T>> outputs,
            std::optional<cudaStream_t> stream = std::nullopt) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            this->read_region(std::vector<size_t>(channels.begin(), channels.end()), area, outputs, stream);
        }

        /// \brief Decompress a region of every channel into new vectors, one per channel.
        ///
        /// \throws std::out_of_range if the region exceeds the image.
        std::vector<std::vector<T>> get_decompressed(const region& area) const
        {
            std::vector<std::vector<T>> result(m_channels.size(), std::vector<T>(area.size()));
            std::vector<std::span<T>> spans(result.begin(), result.end());
            this->get_decompressed(area, std::span<const std::span<T>>(spans));
            return result;
        }


        /// \name Levels (derived, downsampled copies for fast reads at power-of-two scales)
        ///@{

        /// \brief Store downsampled levels of every channel (derived data for fast reads at power-of-two scales).
        ///
        /// Every second power of two (sparse: 4x, 16x, 64x ...) or every one (full), until the coarsest level fits
        /// 256 pixels each way. Each channel's reduction is chosen from the image: cryptomatte ID / coverage ranks
        /// (from the `cryptomatte/<key>/name` metadata), OpenEXR ID names and depth take the top-left pixel,
        /// everything else the mean. The channels' own chunks are untouched. This decodes and reduces the whole
        /// image on the host; `params::levels` builds sparse levels on the gpu while a gpu image is compressed, with
        /// the same result bit for bit.
        void build_levels(const enums::levels mode = enums::levels::sparse)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const std::vector<size_t> shifts = detail::level_shifts_for(m_width, m_height, mode);
            const auto methods = detail::classify_reductions(m_channel_names, m_metadata, m_channels.size());
            if (shifts.empty() || m_channels.empty() || !enums::is_gpu_codec(m_channels.front().codec()))
            {
                for (size_t idx = 0; idx < m_channels.size(); ++idx)
                {
                    m_channels[idx].build_levels(shifts, methods[idx]);
                }
                return;
            }
            // gpu: one batched compression per shift across a group of channels; a call per level and channel is
            // latency bound (levels are small).
            const auto resolved =
                detail::resolve_params(m_channels.front().compression_params(), m_channels.front().codec());
            for (size_t first = 0; first < m_channels.size();)
            {
                std::vector<std::vector<util::default_init_vector<T>>> gathered;
                size_t group_bytes = 0;
                size_t last = first;
                while (last < m_channels.size() && (last == first || group_bytes < detail::s_level_group_bytes))
                {
                    gathered.push_back(m_channels[last].reduce_levels(shifts, methods[last]));
                    for (const auto& level : gathered.back())
                    {
                        group_bytes += level.size() * sizeof(T);
                    }
                    ++last;
                }
                for (size_t idx = first; idx < last; ++idx)
                {
                    m_channels[idx].m_levels.clear();
                    m_channels[idx].m_level_shifts = shifts;
                    m_channels[idx].m_reduction = methods[idx];
                }
                for (size_t level = 0; level < shifts.size(); ++level)
                {
                    std::vector<std::span<const T>> inputs;
                    for (auto& channel_levels : gathered)
                    {
                        inputs.emplace_back(channel_levels[level]);
                    }
                    const size_t level_width =
                        NAMESPACE_COMPRESSED_IMAGE::channel<T>::level_size(m_width, shifts[level]);
                    const size_t level_height =
                        NAMESPACE_COMPRESSED_IMAGE::channel<T>::level_size(m_height, shifts[level]);
                    auto schunks =
                        detail::compress_gpu<T>(std::span<const std::span<const T>>(inputs), level_width, resolved);
                    for (size_t idx = first; idx < last; ++idx)
                    {
                        m_channels[idx].m_levels.emplace_back(
                            schunk_var<T>(std::move(schunks[idx - first])),
                            level_width,
                            level_height,
                            resolved.as_params());
                        util::default_init_vector<T>().swap(gathered[idx - first][level]);
                    }
                }
                first = last;
            }
        }

        /// \brief Decompress a region of every channel at 1/2^shift of the full resolution into host buffers.
        ///
        /// `area` is in full-resolution pixels; each output holds `channel::scaled_region(area, shift)`, row by row.
        /// When every channel stores level `shift`, one batched region read covers them all; otherwise each channel
        /// reads its finest stored level at or below `shift` and reduces the rest of the way on the host (see the
        /// channel overload). shift 0 is a plain region read.
        ///
        /// \throws std::out_of_range if the region exceeds the image.
        /// \throws std::invalid_argument if the outputs are not one per channel of the scaled region's size.
        void get_decompressed(const region& area, const size_t shift, std::span<const std::span<T>> outputs) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            this->validate_output_count(outputs.size());
            if (shift == 0)
            {
                this->get_decompressed(area, outputs);
                return;
            }
            std::vector<const NAMESPACE_COMPRESSED_IMAGE::channel<T>*> levels;
            for (const auto& channel : m_channels)
            {
                const auto shifts = channel.level_shifts();
                const auto found = std::find(shifts.begin(), shifts.end(), shift);
                if (found == shifts.end())
                {
                    break;
                }
                levels.push_back(&channel.levels()[static_cast<size_t>(found - shifts.begin())]);
            }
            if (levels.empty() || levels.size() != m_channels.size())
            {
                for (size_t idx = 0; idx < m_channels.size(); ++idx)
                {
                    m_channels[idx].get_decompressed(area, shift, outputs[idx]);
                }
                return;
            }
            const region scaled = m_channels.front().scaled_region(area, shift);
            for (size_t idx = 0; idx < m_channels.size(); ++idx)
            {
                m_channels[idx].validate_region(area, area.size(), "compressed::image::get_decompressed");
                levels[idx]->validate_region(scaled, outputs[idx].size(), "compressed::image::get_decompressed");
            }
            NAMESPACE_COMPRESSED_IMAGE::channel<T>::read_region(
                std::span<const NAMESPACE_COMPRESSED_IMAGE::channel<T>* const>(levels),
                scaled,
                outputs,
                std::nullopt);
        }

        /// \brief Decompress a region of every channel at 1/2^shift of the full resolution into new vectors.
        std::vector<std::vector<T>> get_decompressed(const region& area, const size_t shift) const
        {
            const size_t count = m_channels.empty() ? 0 : m_channels.front().scaled_region(area, shift).size();
            std::vector<std::vector<T>> result(m_channels.size(), std::vector<T>(count));
            std::vector<std::span<T>> spans(result.begin(), result.end());
            this->get_decompressed(area, shift, std::span<const std::span<T>>(spans));
            return result;
        }
        ///@}


        /// Retrieve the logical index of the given channel.
        ///
        /// This function searches for the specified channel name in the list of available channels.
        /// If the channel is not found, it throws a `std::invalid_argument`.
        ///
        /// \param channelname The name of the channel to search for.
        /// \return The index of the channel if found.
        /// \throws std::out_of_range if the channel is not available.
        size_t channel_index(const std::string_view channelname) const
        {
            for (size_t i = 0; i < m_channel_names.size(); ++i)
            {
                if (m_channel_names[i] == channelname)
                {
                    return i;
                }
            }
            throw std::out_of_range(std::format("Unknown channel name '{}'", channelname));
        }

        ///@}

        /// \name Image properties
        ///@{

        /// Width of the Image
        size_t width() const noexcept
        {
            return m_width;
        }

        /// Height of the image
        size_t height() const noexcept
        {
            return m_height;
        }

        /// Total number of channels in the image
        size_t num_channels() const noexcept
        {
            return m_channels.size();
        }

        /// Names of the channels stored on the image, are stored in the same order as the logical indices. So if the
        /// channelnames are { "B", "G", "R" } accessing channel "R" would be index 2.
        const std::vector<std::string>& channel_names() const noexcept
        {
            return m_channel_names;
        }

        /// Set the channelnames according to their logical indices,
        void channel_names(std::vector<std::string> _channel_names)
        {
            if (_channel_names.size() != m_channels.size())
            {
                throw std::invalid_argument(
                    std::format(
                        "Invalid number of arguments received for setting channelnames. Expected vector size to be "
                        "exactly {} but instead got {}",
                        m_channels.size(),
                        _channel_names.size())
                        .c_str());
            }
            m_channel_names = _channel_names;
        }

        ///@}

        /// \name Metadata
        ///@{

        /// Arbitrary user metadata, not authored or managed by image class, it's up to the caller to handle what goes
        /// in and comes out
        void metadata(const json_ordered& _metadata) noexcept
        {
            m_metadata = _metadata;
        }

        /// Arbitrary user metadata, not authored or managed by the image class, it's up to the caller to handle what
        /// goes in and comes out
        json_ordered& metadata() noexcept
        {
            return m_metadata;
        }

        /// Arbitrary user metadata, not authored or managed by image class, it's up to the caller to handle what goes
        /// in and comes out
        const json_ordered& metadata() const noexcept
        {
            return m_metadata;
        }

        ///@}

        /// \name Performance tuning
        ///@{

        /// Update the number of threads used internally by c-blosc2 for compression and decompression of every
        /// channel. Only affects the cpu codecs.
        void update_nthreads(size_t nthreads)
        {
            for (auto& channel : m_channels)
            {
                channel.update_nthreads(nthreads);
            }
        }

        /// \brief Get the chunk size used for compression, this is the same across all channels.
        ///
        /// \throws std::runtime_error If the channels of the image do not all share the same chunk size as this is
        ///							   currently unsupported.
        ///
        /// \return The chunk size in bytes.
        size_t chunk_bytes() const
        {
            size_t chunk_size = 0;
            for (const auto& channel : m_channels)
            {
                if (chunk_size != 0 && channel.chunk_bytes() != chunk_size)
                {
                    throw std::runtime_error(
                        "Validation Error: Channels in image do not all have the same chunk size. This is currently"
                        " unsupported.");
                }
                chunk_size = channel.chunk_bytes();
            }
            return chunk_size;
        }

        size_t block_bytes() const
        {
            size_t block_size = 0;
            for (const auto& channel : m_channels)
            {
                if (block_size != 0 && channel.block_bytes() != block_size)
                {
                    throw std::runtime_error(
                        "Validation Error: Channels in image do not all have the same block size. This is currently"
                        " unsupported.");
                }
                block_size = channel.block_bytes();
            }
            return block_size;
        }

        /// The tile width every channel shares (see `params::tile_width`), 0 for runs of scanlines or no channels.
        size_t tile_width() const noexcept
        {
            return m_channels.empty() ? 0 : m_channels.front().tile_width();
        }

        /// The tile height every channel shares, 0 for runs of scanlines or no channels.
        size_t tile_height() const noexcept
        {
            return m_channels.empty() ? 0 : m_channels.front().tile_height();
        }

        ///@}

    private:
        /// \brief The span overload of get_decompressed. `outputs_zeroed`: every output already holds zero bytes (the
        /// vector API's value-initialized vectors), so constant chunks of zero bits are not written again.
        void decompress_into(std::span<const std::span<T>> outputs, const bool outputs_zeroed) const
        {
            this->validate_output_count(outputs.size());
            if (m_channels.empty())
            {
                return;
            }
            for (const auto& output : outputs)
            {
                if (output.size() != m_width * m_height)
                {
                    throw std::invalid_argument(
                        std::format(
                            "compressed::image::get_decompressed: expected {} elements per buffer, got {}",
                            m_width * m_height,
                            output.size()));
                }
            }

            std::vector<const cuda::compressed_chunk<T>*> chunks;
            std::vector<cuda::pitched_span<T>> chunk_outputs;
            if (this->batched_gpu_chunks(outputs, chunks, chunk_outputs))
            {
                auto compressor = cuda::make_compressor<T>(m_channels.front().m_codec);
                std::visit(
                    [&](auto& _compressor)
                    {
                        _compressor.decompress_batch(
                            std::span<const cuda::compressed_chunk<T>* const>(chunks),
                            std::span<const cuda::pitched_span<T>>(chunk_outputs),
                            outputs_zeroed);
                    },
                    compressor);
                return;
            }

            const bool all_cpu = std::all_of(
                m_channels.begin(),
                m_channels.end(),
                [](const auto& channel) { return channel.is_regular_cpu(); });
            if (all_cpu)
            {
                // Every chunk of every channel is one task, so the chunks of few-channel images still spread over
                // all cores and no chunk waits for a channel barrier. A colour-predicted chunk whose parent chunk is
                // decoded here too (same bytes) decodes to its differences, and a second pass adds the parent's output:
                // no barrier between the decodes and no second decode of the parent.
                std::vector<std::tuple<size_t, size_t, std::span<T>, const T*>> tasks;
                // The decoded parent of chunk `chunk_idx` of channel `idx`, if another channel holds those bytes.
                const auto parent_output = [&](const size_t idx, const size_t chunk_idx) -> const T*
                {
                    const auto* parent =
                        std::get<detail::schunk<T>>(*m_channels[idx].m_schunk).cpu_chunk_at(chunk_idx)->parent.get();
                    for (size_t other = 0; parent && other < m_channels.size(); ++other)
                    {
                        const auto& schunk = std::get<detail::schunk<T>>(*m_channels[other].m_schunk);
                        if (other != idx && chunk_idx < schunk.num_chunks() &&
                            schunk.cpu_chunk_at(chunk_idx)->bytes_id() == parent &&
                            schunk.chunk_elements(chunk_idx) == m_channels[idx].chunk_elems(chunk_idx))
                        {
                            return outputs[other].data() + chunk_idx * m_channels[other].chunk_elems();
                        }
                    }
                    return nullptr;
                };
                for (size_t idx = 0; idx < m_channels.size(); ++idx)
                {
                    for (const auto& [chunk_idx, span] : m_channels[idx].cpu_chunk_tasks(outputs[idx]))
                    {
                        tasks.emplace_back(idx, chunk_idx, span, parent_output(idx, chunk_idx));
                    }
                }
                const size_t chunk_threads = tasks.size() >= std::thread::hardware_concurrency()
                                                 ? size_t{1}
                                                 : m_channels.front().decompression_threads();
                std::for_each(
                    std::execution::par,
                    tasks.begin(),
                    tasks.end(),
                    [&](const auto& task)
                    {
                        const auto& [idx, chunk_idx, span, parent] = task;
                        m_channels[idx].decompress_cpu_chunk(span, chunk_idx, chunk_threads, parent != nullptr);
                    });
                // The additions in pieces of 64K elements, so few large chunks still spread over the cores.
                constexpr size_t piece = size_t{1} << 16;
                std::vector<std::tuple<T*, const T*, size_t>> pieces;
                for (const auto& [idx, chunk_idx, span, parent] : tasks)
                {
                    for (size_t offset = 0; parent && offset < span.size(); offset += piece)
                    {
                        pieces.emplace_back(
                            span.data() + offset,
                            parent + offset,
                            std::min(piece, span.size() - offset));
                    }
                }
                std::for_each(
                    std::execution::par,
                    pieces.begin(),
                    pieces.end(),
                    [](const auto& p)
                    { blosc2::detail::colour_backward(std::get<0>(p), std::get<1>(p), std::get<2>(p)); });
                return;
            }

            for (size_t idx = 0; idx < m_channels.size(); ++idx)
            {
                m_channels[idx].decompress_into(outputs[idx], outputs_zeroed);
            }
        }

        /// \brief Collect every chunk of every channel with its destination view (a run, or a tile's rectangle), if
        /// all channels are gpu-compressed with one codec in regular schunks (so one batched decompression can cover
        /// them).
        ///
        /// \tparam Span std::span<T> (host) or cuda::device_span<T> (device) outputs.
        /// \tparam View cuda::pitched_span<T> (host) or cuda::device_pitched_span<T> (device).
        ///
        /// \return false (leaving the vectors unspecified) if the channels cannot be batched.
        template<typename Span, typename View>
        bool batched_gpu_chunks(
            std::span<const Span> outputs,
            std::vector<const cuda::compressed_chunk<T>*>& chunks,
            std::vector<View>& chunk_outputs) const
        {
            if (m_channels.empty() || !enums::is_gpu_codec(m_channels.front().m_codec))
            {
                return false;
            }
            for (size_t idx = 0; idx < m_channels.size(); ++idx)
            {
                std::vector<const cuda::compressed_chunk<T>*> channel_chunks;
                if (m_channels[idx].m_codec != m_channels.front().m_codec ||
                    !m_channels[idx].gpu_chunks(channel_chunks))
                {
                    return false;
                }
                chunks.insert(chunks.end(), channel_chunks.begin(), channel_chunks.end());
                m_channels[idx].append_chunk_views(chunk_outputs, outputs[idx].data());
            }
            return true;
        }

        std::vector<size_t> all_channel_indices() const
        {
            std::vector<size_t> indices(m_channels.size());
            std::iota(indices.begin(), indices.end(), size_t{0});
            return indices;
        }

        /// The region read of the channels `indices` into `outputs` (one per index): one plan and one batched call per
        /// window across all of them if they share a codec, else channel by channel.
        template<typename Out>
        void read_region(
            const std::vector<size_t>& indices,
            const region& area,
            std::span<const Out> outputs,
            std::optional<cudaStream_t> stream) const
        {
            if (outputs.size() != indices.size())
            {
                throw std::invalid_argument(
                    std::format(
                        "compressed::image::get_decompressed: expected {} buffers (one per channel), got {}",
                        indices.size(),
                        outputs.size()));
            }
            std::vector<const NAMESPACE_COMPRESSED_IMAGE::channel<T>*> channels;
            for (size_t k = 0; k < indices.size(); ++k)
            {
                if (indices[k] >= m_channels.size())
                {
                    throw std::out_of_range(
                        std::format("compressed::image::get_decompressed: no channel {}", indices[k]));
                }
                channels.push_back(&m_channels[indices[k]]);
                channels.back()->validate_region(area, outputs[k].size(), "compressed::image::get_decompressed");
                if constexpr (std::is_same_v<Out, cuda::device_span<T>>)
                {
                    cuda::validate_device_span(outputs[k], area.size(), "compressed::image::get_decompressed");
                }
            }
            const bool one_codec = std::all_of(
                channels.begin(),
                channels.end(),
                [&](const auto* channel) { return channel->m_codec == channels.front()->m_codec; });
            if (one_codec)
            {
                NAMESPACE_COMPRESSED_IMAGE::channel<T>::read_region(
                    std::span<const NAMESPACE_COMPRESSED_IMAGE::channel<T>* const>(channels),
                    area,
                    outputs,
                    stream);
                return;
            }
            for (size_t k = 0; k < channels.size(); ++k)
            {
                NAMESPACE_COMPRESSED_IMAGE::channel<T>::read_region(
                    std::span<const NAMESPACE_COMPRESSED_IMAGE::channel<T>* const>(&channels[k], 1),
                    area,
                    outputs.subspan(k, 1),
                    stream);
            }
        }

        /// The gpu level builder for an image about to be compressed with `resolved` (see `params::levels`), or null
        /// when its levels, if it wants any, are built on the host afterwards (finish_levels).
        static std::unique_ptr<detail::gpu_levels<T>> make_gpu_levels(
            const detail::resolved_params& resolved,
            const size_t width,
            const size_t height,
            const std::vector<std::string>& names,
            const json_ordered& metadata,
            const size_t nchannels,
            std::optional<size_t> chunk_rows = std::nullopt)
        {
            if (nchannels == 0 || width == 0 || height == 0)
            {
                return nullptr;
            }
            if (!chunk_rows)
            {
                chunk_rows = util::align_chunk_to_scanlines_elems<T>(width, resolved.chunk_bytes) / width;
            }
            if (!detail::gpu_levels<T>::supported(resolved, width, height, *chunk_rows))
            {
                return nullptr;
            }
            return std::make_unique<detail::gpu_levels<T>>(
                width,
                height,
                *chunk_rows,
                resolved,
                detail::classify_reductions(names, metadata, nchannels));
        }

        /// Give every channel the levels `resolved.levels` asks for: the gpu builder's, else built on the host now.
        void finish_levels(const detail::resolved_params& resolved, detail::gpu_levels<T>* levels)
        {
            if (!levels)
            {
                if (resolved.levels != enums::levels::none)
                {
                    this->build_levels(resolved.levels);
                }
                return;
            }
            const auto level_params = detail::resolve_params(m_channels.front().compression_params(), resolved.codec);
            auto schunks = levels->finish(level_params);
            for (size_t idx = 0; idx < m_channels.size(); ++idx)
            {
                auto& channel = m_channels[idx];
                channel.m_levels.clear();
                channel.m_level_shifts = levels->shifts();
                channel.m_reduction = levels->methods()[idx];
                for (size_t level = 0; level < levels->shifts().size(); ++level)
                {
                    const size_t shift = levels->shifts()[level];
                    channel.m_levels.emplace_back(
                        schunk_var<T>(std::move(schunks[level][idx])),
                        NAMESPACE_COMPRESSED_IMAGE::channel<T>::level_size(m_width, shift),
                        NAMESPACE_COMPRESSED_IMAGE::channel<T>::level_size(m_height, shift),
                        level_params.as_params());
                }
            }
        }

        void validate_output_count(const size_t count) const
        {
            if (count != m_channels.size())
            {
                throw std::invalid_argument(
                    std::format(
                        "compressed::image::get_decompressed: expected {} buffers (one per channel), got {}",
                        m_channels.size(),
                        count));
            }
        }

        /// \throws std::invalid_argument if `channel` does not fit this image: another width or height, or another
        ///         tile, block or chunk size than the image's channels, which all share them.
        void validate_channel(const NAMESPACE_COMPRESSED_IMAGE::channel<T>& channel, const std::string_view name) const
        {
            if (channel.width() != m_width || channel.height() != m_height)
            {
                throw std::invalid_argument(
                    std::format(
                        "Cannot add channel '{}': it is {}x{} pixels, the image {}x{}.",
                        name,
                        channel.width(),
                        channel.height(),
                        m_width,
                        m_height));
            }
            if (!m_channels.empty() && (channel.tile_width() != m_channels.front().tile_width() ||
                                        channel.tile_height() != m_channels.front().tile_height()))
            {
                throw std::invalid_argument(
                    std::format(
                        "Cannot add channel '{}': its tiles of {} x {} differ from the image's {} x {} (0 x 0: runs of"
                        " scanlines), which every channel shares.",
                        name,
                        channel.tile_width(),
                        channel.tile_height(),
                        m_channels.front().tile_width(),
                        m_channels.front().tile_height()));
            }
            if (!m_channels.empty() && (channel.block_bytes() != m_channels.front().block_bytes() ||
                                        channel.chunk_bytes() != m_channels.front().chunk_bytes()))
            {
                throw std::invalid_argument(
                    std::format(
                        "Cannot add channel '{}': its block / chunk size of {:L} / {:L} bytes differs from the image's"
                        " {:L} / {:L}, which every channel shares.",
                        name,
                        channel.block_bytes(),
                        channel.chunk_bytes(),
                        m_channels.front().block_bytes(),
                        m_channels.front().chunk_bytes()));
            }
        }

        /// `names` if it is empty or holds one name per channel.
        ///
        /// \throws std::invalid_argument otherwise.
        static std::vector<std::string> validate_channel_names(
            std::vector<std::string> names,
            const size_t num_channels)
        {
            if (!names.empty() && names.size() != num_channels)
            {
                throw std::invalid_argument(
                    std::format(
                        "Expected no channel names or one per channel ({}), got {} names.",
                        num_channels,
                        names.size()));
            }
            return names;
        }

        /// Bytes per channel of a ring slot: a band, which tiled storage holds tile-major with its padding columns.
        static size_t slot_bytes(
            const size_t band_size_aligned,
            const size_t width,
            const detail::resolved_params& resolved)
        {
            if (resolved.tile_width == 0)
            {
                return band_size_aligned;
            }
            // Whole padded tiles: an image shorter than a tile still fills a full tile row.
            const size_t padded = (width + resolved.tile_width - 1) / resolved.tile_width * resolved.tile_width;
            const size_t th = resolved.tile_height;
            const size_t rows = (band_size_aligned / (width * sizeof(T)) + th - 1) / th * th;
            return rows * padded * sizeof(T);
        }

#ifdef COMPRESSED_IMAGE_OIIO_AVAILABLE
        /// \brief Convert pixels read in the file's own channel formats into T, channel `c` to `outputs[c]` (every
        /// `stride` elements).
        ///
        /// OIIO's read_scanlines does the same conversion (convert_pixel_values per channel) whenever a file's formats
        /// differ from the requested type, but on the reading thread, one channel after the other: on MonzaSP1 (mixed
        /// half/float channels) a read as half took 950 ms where OpenEXR decoding into half buffers takes 640. Here it
        /// runs over pixel blocks in parallel.
        ///
        /// \param native The interleaved pixels as stored, channel c in `formats[c]`.
        /// \param formats The stored format of each channel.
        /// \param outputs Where each channel's first converted value goes.
        /// \param stride The element step between a channel's values in `outputs`.
        static void convert_native(
            std::span<const std::byte> native,
            std::span<const OIIO::TypeDesc> formats,
            std::span<T* const> outputs,
            const size_t stride);
#endif // COMPRESSED_IMAGE_OIIO_AVAILABLE

        struct ring_buffer_slot
        {
            /// Planar band per channel; tile-major (chunk order, padded) with tiled storage.
            std::vector<util::default_init_vector<T>> deinterleaved_buffer;

            /// Resize the ring buffer slots.
            ///
            /// The buffers are deliberately not page-locked: registering them costs more per read (50-130 ms for
            /// 64 MB) than the pageable host-to-device copies it would speed up.
            static void resize(
                std::vector<ring_buffer_slot>& buffers,
                size_t num_channels,
                [[maybe_unused]] size_t max_chunk_size,
                size_t chunk_size_aligned)
            {
                for (auto& slot : buffers)
                {
                    slot.deinterleaved_buffer.resize(num_channels);
                    for (auto& buffer : slot.deinterleaved_buffer)
                    {
                        buffer.resize(chunk_size_aligned / sizeof(T));
                    }
                }
            }

            ring_buffer_slot() = default;
            ring_buffer_slot(ring_buffer_slot&&) noexcept = default;
            ring_buffer_slot& operator=(ring_buffer_slot&&) noexcept = default;
            ring_buffer_slot(const ring_buffer_slot&) = delete;
            ring_buffer_slot& operator=(const ring_buffer_slot&) = delete;
        };

        using ring_buffer_t = std::vector<ring_buffer_slot>;

        /// Reader threads of a read, each with its own band buffer (and its own ImageInput where the file can be opened
        /// again): each reads a band, deinterleaves and compresses it, so while one compresses the other keeps
        /// OpenEXR's pool busy, and two inputs fill the idle tail of each other's read call.
        /// Three readers were up to 10% faster on full frames but held ~450 MB more host memory on MonzaSP1.
        static constexpr size_t s_readers = 2;
        /// Bytes per read_scanlines / read_tiles call. OpenEXR decodes the line blocks of one call in parallel, so
        /// small calls starve its thread pool: 8 MB (4 zip blocks of an 8000-wide RGBA float image) made a read ~50%
        /// slower than a plain OIIO read of the whole image, 32 MB is faster than it (Blue_Lagoon float, lz4: 695 ->
        /// 380 ms).
        static constexpr size_t s_sub_band_bytes = size_t{32} << 20;
        /// Input bytes per gpu band, i.e. per batched compress call (see band_chunk_rows). 32 MB is where the per-call
        /// cost stops showing (Blue_Lagoon float zstd_gpu: one 4 MB chunk row per call 1000 ms, 32 MB bands 362 ms).
        static constexpr size_t s_gpu_band_bytes = size_t{32} << 20;

        /// \brief How many chunk rows one band of a read spans.
        ///
        /// A band is one read and one compression task. For gpu codecs that task is one batched compress call with an
        /// upload, the nvcomp launches, a download and a sync; a single chunk row of a few channels (4 MB for an RGBA
        /// float image) is far too little work to amortise that, so gpu bands span several chunk rows. The chunks keep
        /// their size (and so their random access granularity). cpu codecs compress per chunk anyway: one row.
        ///
        /// \param codec The compression codec.
        /// \param chunk_row_bytes The bytes of one chunk row over all channels read together.
        /// \param total_chunk_rows The chunk rows of the image; a band never spans more.
        static size_t band_chunk_rows(enums::codec codec, size_t chunk_row_bytes, size_t total_chunk_rows)
        {
            if (!enums::is_gpu_codec(codec) || chunk_row_bytes == 0)
            {
                return 1;
            }
            const size_t rows = std::max<size_t>(1, s_gpu_band_bytes / chunk_row_bytes);
            return std::max<size_t>(1, std::min(rows, total_chunk_rows));
        }

    private:
        /// All the channels, each holding their own decompression and compression context.
        std::vector<NAMESPACE_COMPRESSED_IMAGE::channel<T>> m_channels{};

        /// Arbitrary user metadata, not authored or managed by us, it's up to the caller to handle what goes in and
        /// comes out
        json_ordered m_metadata{};

        /// Optional set of channelnames to associate to the channels. If not specified sensible defaults are chosen.
        /// For example, if 3 channels are provided we default to { "R", "G", "B" }
        std::vector<std::string> m_channel_names{};

        /// \brief Compress host `channels` into `m_channels` with a cpu codec. With `cross_channel` the members 0 and 2
        /// of each colour group (R, B / X, Z) store chunks as differences to member 1 where that pays (see
        /// `detail::schunk::set_chunk_from_parent`); member 1 is compressed first. Tiled channels stay independent.
        void construct_cpu_channels(
            const std::vector<std::span<const T>>& channels,
            const size_t width,
            const size_t height,
            const detail::resolved_params& resolved)
        {
            std::vector<int> parent_of(channels.size(), -1);
            if (resolved.cross_channel && resolved.tile_width == 0 && !enums::is_gpu_codec(resolved.codec))
            {
                for (const auto& members : detail::colour_groups(m_channel_names))
                {
                    parent_of[members[0]] = static_cast<int>(members[1]);
                    parent_of[members[2]] = static_cast<int>(members[1]);
                }
            }
            // The colour estimates (`blosc2::detail::colour_pays`, single-threaded per chunk) of every child chunk go
            // to the shared pool first and run while the parents compress: made one after another between the
            // children's parallel compressions they left the pool idle (photo_srgb: -10% construct time without them).
            const size_t chunk_elems = util::align_chunk_to_scanlines_elems<T>(width, resolved.chunk_bytes);
            std::vector<std::array<size_t, 2>> estimates; // {channel, first element}
            for (size_t idx = 0; idx < channels.size(); ++idx)
            {
                if (parent_of[idx] >= 0 && chunk_elems > 0)
                {
                    for (size_t first = 0; first < channels[idx].size(); first += chunk_elems)
                    {
                        estimates.push_back({idx, first});
                    }
                }
            }
            std::vector<uint8_t> pays(estimates.size(), 0);
            std::optional<decltype(blosc2::detail::thread_pool().submit_loop(size_t{0}, size_t{1}, [](size_t) {}))>
                pending;
            if (!estimates.empty())
            {
                auto probe = detail::create_compression_context<T>(
                    resolved.codec,
                    1,
                    resolved.level,
                    resolved.block_bytes,
                    0,
                    width);
                blosc2_cparams cparams;
                blosc2_ctx_get_cparams(std::get<cpu_compression_context>(probe).compression_ctx.get(), &cparams);
                const size_t estimate_width =
                    blosc2::detail::is_adaptive(cparams) ? blosc2::detail::context_width(cparams) : 0;
                const int compcode = cparams.compcode;
                pending.emplace(
                    blosc2::detail::thread_pool().submit_loop(
                        size_t{0},
                        estimates.size(),
                        [&, estimate_width, compcode](const size_t e)
                        {
                            const auto [idx, first] = estimates[e];
                            const size_t count = std::min(chunk_elems, channels[idx].size() - first);
                            const auto parent = channels[static_cast<size_t>(parent_of[idx])];
                            pays[e] = parent.size() == channels[idx].size() && blosc2::detail::colour_pays(
                                                                                   channels[idx].data() + first,
                                                                                   parent.data() + first,
                                                                                   count,
                                                                                   estimate_width,
                                                                                   compcode);
                        }));
            }
            // Wait for the estimates on every way out: they write into `pays`.
            const auto wait_estimates = [&pending]
            {
                if (pending)
                {
                    pending->wait();
                    pending.reset();
                }
            };
            struct estimates_guard
            {
                const decltype(wait_estimates)& wait;
                ~estimates_guard()
                {
                    wait();
                }
            } guard{wait_estimates};

            std::vector<std::optional<NAMESPACE_COMPRESSED_IMAGE::channel<T>>> built(channels.size());
            for (size_t idx = 0; idx < channels.size(); ++idx)
            {
                if (parent_of[idx] < 0)
                {
                    built[idx].emplace(channels[idx], width, height, resolved.as_params());
                }
            }
            wait_estimates();
            for (size_t idx = 0; idx < channels.size(); ++idx)
            {
                if (parent_of[idx] < 0)
                {
                    continue;
                }
                const auto parent_idx = static_cast<size_t>(parent_of[idx]);
                const auto& parent = *built[parent_idx];
                const auto* parent_schunk = std::get_if<detail::schunk<T>>(parent.m_schunk.get());
                if (!parent_schunk)
                {
                    built[idx].emplace(channels[idx], width, height, resolved.as_params());
                    continue;
                }
                auto context = detail::create_compression_context<T>(
                    resolved.codec,
                    parent.m_num_threads,
                    resolved.level,
                    resolved.block_bytes,
                    0,
                    width);
                auto& cpu_context = std::get<cpu_compression_context>(context).compression_ctx;
                detail::schunk<T> schunk(resolved.block_bytes, parent_schunk->chunk_bytes());
                schunk.resize(parent_schunk->num_chunks());
                // The up-front estimates hold only if the parent was cut into the same chunks; otherwise estimate here.
                const auto first_estimate =
                    std::find_if(estimates.begin(), estimates.end(), [idx](const auto& e) { return e[0] == idx; });
                const bool same_chunks =
                    parent_schunk->chunk_elements() == chunk_elems && first_estimate != estimates.end() &&
                    static_cast<size_t>(std::count_if(
                        estimates.begin(),
                        estimates.end(),
                        [idx](const auto& e) { return e[0] == idx; })) == parent_schunk->num_chunks();
                size_t offset = 0;
                for (size_t chunk = 0; chunk < parent_schunk->num_chunks(); ++chunk)
                {
                    const size_t count = parent_schunk->chunk_elements(chunk);
                    std::optional<bool> decided;
                    if (same_chunks)
                    {
                        decided = pays[static_cast<size_t>(first_estimate - estimates.begin()) + chunk] != 0;
                    }
                    schunk.set_chunk_from_parent(
                        cpu_context,
                        channels[idx].subspan(offset, count),
                        channels[parent_idx].subspan(offset, count),
                        *parent_schunk,
                        chunk,
                        decided);
                    offset += count;
                }
                built[idx].emplace(schunk_var<T>(std::move(schunk)), width, height, resolved.as_params());
                built[idx]->m_num_threads = parent.m_num_threads;
            }
            for (auto& channel : built)
            {
                m_channels.push_back(std::move(*channel));
            }
        }

        /// Point every member of a colour group at its siblings' storage, so chunks compressed back later keep the
        /// cross-channel prediction (see `channel::m_siblings`). Only where the groups were predicted at construction.
        void link_colour_groups(const detail::resolved_params& resolved)
        {
            if (!enums::is_gpu_codec(resolved.codec) || !resolved.cross_channel)
            {
                return;
            }
            for (const auto& members : detail::colour_groups(m_channel_names))
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    m_channels[members[c]].m_siblings = {
                        m_channels[members[(c + 1) % 3]].m_schunk,
                        m_channels[members[(c + 2) % 3]].m_schunk};
                }
            }
        }

        /// The width of the image file
        size_t m_width = 0;

        /// The height of the image file
        size_t m_height = 0;

    private:
        // Implementations for the read() functions.
        // -----------------------------------------------------------------------------------
        // -----------------------------------------------------------------------------------

#ifdef COMPRESSED_IMAGE_OIIO_AVAILABLE

        /// \brief `read` over one or more inputs of the same file: one reader thread per input (see
        /// read_contiguous_channels_impl). Every input must be open on the same file; the first one is configured.
        static image read_inputs(
            std::vector<std::unique_ptr<OIIO::ImageInput>> inputs,
            const read_options& options,
            const params& compression);

        /// \brief Read a contiguous channel sequence from the passed inputs
        ///
        /// When reading with OpenImageIO it is a lot more efficient to parse as many channels as possible in one go
        /// rather than reading one channel at a time as the ImageInput keeps the data as compressed (in many cases).
        /// If we were to read one channel at a time this would significantly slow down our read speeds.
        ///
        /// Due to us only being able to read contiguous channels at a time this helper function allows us to do that.
        ///
        /// One reader thread per ring buffer slot takes the next band, reads it into its slot, deinterleaves and
        /// compresses it. Readers share the inputs round robin, one read call per input at a time.
        ///
        /// \param inputs The opened OpenImageIO ImageInputs, all on the same file and subimage.
        /// \param subimage The subimage to read
        /// \param chbegin The start channel to read
        /// \param chend The end channel to read
        /// \param resolved The codec, level, block size and gpu device to compress with
        /// \param ring_buffer One band buffer per reader thread.
        /// \param scanlines_per_chunk The number of scanlines that fit into one chunk (exactly).
        /// \param chunks_per_band How many chunk rows one band (one read and one compression task) spans.
        /// \param schunks The schunks for compression, must be exactly nchannels amount
        /// \param postprocess If set, applied to each band of each channel before it is compressed.
        /// \param levels If set, every gpu chunk is also reduced into its levels while it is on the device.
        /// \param first_channel The image's index of channel `chbegin` (for `levels`).
        template<bool read_tiles>
        static void read_contiguous_channels_impl(
            std::span<const std::unique_ptr<OIIO::ImageInput>> inputs,
            const int subimage,
            const int chbegin,
            const int chend,
            const detail::resolved_params& resolved,
            ring_buffer_t& ring_buffer,
            size_t scanlines_per_chunk,
            size_t chunks_per_band,
            std::vector<detail::schunk<T>>& schunks,
            const std::function<void(size_t, std::span<T>)>& postprocess,
            detail::gpu_levels<T>* levels,
            const size_t first_channel);


#endif // COMPRESSED_IMAGE_OIIO_AVAILABLE
    };
} // namespace NAMESPACE_COMPRESSED_IMAGE

#ifdef COMPRESSED_IMAGE_OIIO_AVAILABLE
#include "detail/image_io.h"
#endif
