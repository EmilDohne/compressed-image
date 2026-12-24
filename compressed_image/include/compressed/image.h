/*
A compressed image made up of any number of channels.

This header file includes the following:

detail::classify_reductions
    How the pixels of each channel are reduced for its downsampled levels.

read_options
    What to read from an image file.

image
    The compressed image, which can be read from a file or created from uncompressed channels.
*/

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
        /// How to reduce the pixels of each channel for its levels, chosen by the names of the channels.
        ///
        /// Channels whose values cannot be averaged take the top-left pixel. These are:
        /// - the ID and coverage channels `<name>NN.*` of every cryptomatte `cryptomatte/<key>/name` in the metadata
        /// - channels where a part of the name is an OpenEXR ID name (id, objectid, materialid, particleid or
        ///   instanceid, which may be followed by a 0 or 1)
        /// - depth, which are channels named Z or ZBack and those of a layer named z, depth or zdepth
        ///
        /// All others take the mean, including the preview `<name>.*` of a cryptomatte.
        ///
        /// \note Integer channels with IDs are not detected if they have another name.
        ///
        /// \param names    The names of the channels, may be empty.
        /// \param metadata The metadata of the image.
        /// \param count    The number of channels.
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
                        std::string_view id_name = parts[part];
                        if (id_name.size() > 1 && (id_name.back() == '0' || id_name.back() == '1'))
                        {
                            id_name.remove_suffix(1);
                        }
                        if (std::find(id_names.begin(), id_names.end(), id_name) != id_names.end() ||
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

    /// What to read from an image file.
    template<typename T>
    struct read_options
    {
        /// The subimage (part) of a multi-part file.
        int subimage = 0;
        /// The channels to read, which are always stored in the order of the file. All of them are read if this is
        /// empty. Cannot be combined with `channel_indices`.
        std::vector<std::string> channel_names{};
        /// The channels to read by their index in the file. Cannot be combined with `channel_names`.
        std::vector<int> channel_indices{};
        /// A function that modifies the pixels before they are compressed, e.g. to convert their colours.
        ///
        /// It is called with the index of the channel in the file and a number of whole scanlines of that channel. It
        /// may be called from two threads at once with different scanlines. Exceptions it throws are passed on by
        /// `read`.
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

        /// \brief Construct an image by compressing planar channels from device (gpu) memory.
        ///
        /// A gpu codec compresses the data on the device. For a cpu codec it is downloaded first.
        ///
        /// \param channels      A device buffer of width * height elements for each channel.
        /// \param width         The width of the image in pixels.
        /// \param height        The height of the image in pixels.
        /// \param channel_names The names of the channels, may be empty.
        /// \param compression   How to compress. The codec defaults to `lz4_gpu`.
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
            m_channel_names = image::validate_channel_names(std::move(channel_names), channels.size());
            for (const auto& channel : channels)
            {
                cuda::validate_device_span(channel, width * height, "compressed::image");
            }

            // Resolving this once for all channels also logs a missing gpu only once.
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
            auto levels = image::make_gpu_levels(resolved, width, height, m_channel_names, {}, channels.size());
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
        /// \param channels The pixels of each channel. These are copied into the compressed image, so they can be freed
        ///                 afterwards.
        /// \param width The width of the image in pixels.
        /// \param height The height of the image in pixels.
        /// \param channel_names The names of the channels, may be empty.
        /// \param compression How to compress. The codec defaults to `lz4`.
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
            m_channel_names = image::validate_channel_names(std::move(channel_names), channels.size());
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

            // Resolving this once for all channels also logs a missing gpu only once.
            const auto resolved = detail::resolve_params(
                compression,
                enums::codec::lz4,
                detail::layout_hint{width, height, channels.size(), sizeof(T)});
            // Compress the chunks of all channels together. A single channel already does this on its own.
            auto levels = image::make_gpu_levels(resolved, width, height, m_channel_names, {}, channels.size());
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

        /// Constructs an image from vectors, see the constructor taking spans.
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
        /// \param channel_names The names of the channels, may be empty.
        ///
        /// \throws std::invalid_argument if the size of a channel is not that of the image, if the channels differ in
        ///         their block, chunk or tile size, or if the names do not match the channels.
        image(
            std::vector<NAMESPACE_COMPRESSED_IMAGE::channel<T>> channels,
            size_t width,
            size_t height,
            std::vector<std::string> channel_names = {})
        {
            _COMPRESSED_PROFILE_FUNCTION();
            m_width = width;
            m_height = height;
            auto names = image::validate_channel_names(std::move(channel_names), channels.size());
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
        /// The file is read in bands that are compressed immediately, so the uncompressed image is never held in memory
        /// as a whole.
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
        /// \param compression How to compress. The codec defaults to `lz4`.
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
        /// This is the same as the overload taking a path, but allows for passing a configuration or IOProxy when
        /// opening the input.
        ///
        /// \param input_ptr The opened OIIO input pointer.
        /// \param options What to read: the subimage, the channels and an optional postprocess.
        /// \param compression How to compress. The codec defaults to `lz4`.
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
        /// \param buffer      The content of an image file, e.g. an `.exr` or `.png`.
        /// \param format      The file extension to choose the OpenImageIO reader with, e.g. "exr" or "png".
        /// \param options     What to read: the subimage, the channels and an optional postprocess.
        /// \param compression How to compress. The codec defaults to `lz4`.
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
        /// The image is decompressed and written in bands of whole scanlines, so the uncompressed image is never held
        /// in memory as a whole.
        ///
        /// The names of the channels are written to the file, as well as any metadata that is a string, integer or
        /// float.
        ///
        /// \param filepath The path of the file to write.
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
        /// \param name The name of the channel. This is required if the other channels have names and not allowed if
        ///             they do not.
        ///
        /// \throws std::invalid_argument if the size of the channel, its blocks, chunks or tiles is not that of the
        ///         image or if the name does not follow the rule above.
        void add_channel(
            NAMESPACE_COMPRESSED_IMAGE::channel<T> _channel,
            std::optional<std::string> name = std::nullopt)
        {
            this->validate_channel(_channel, name.value_or(std::to_string(m_channels.size())));
            if (!m_channels.empty() && m_channel_names.empty() == name.has_value())
            {
                throw std::invalid_argument(
                    std::format(
                        "Cannot add channel '{}', the channels of the image are {} so the new one must {}.",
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
        /// \param width The width of the channel.
        /// \param height The height of the channel.
        /// \param name The name of the channel. This is required if the other channels have names and not allowed if
        ///             they do not.
        /// \param compression How to compress. The codec and all sizes that are unset are those of the other channels.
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
                // The levels of the codecs differ, so only use the one of the image together with its codec.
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
            const size_t index = this->channel_index(name);
            return this->extract_channel(index);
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

        /// The compressed size of all channels. Identical gpu chunks only store their data once, so this can be less
        /// than the sum over the channels.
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
            return m_channels[this->channel_index(name)];
        }

        /// \copydoc channel(size_t)
        const NAMESPACE_COMPRESSED_IMAGE::channel<T>& channel(size_t index) const
        {
            return m_channels.at(index);
        }

        /// \copydoc channel(const std::string_view)
        const NAMESPACE_COMPRESSED_IMAGE::channel<T>& channel(const std::string_view name) const
        {
            return m_channels[this->channel_index(name)];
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

        /// \brief Decompress every channel into device (gpu) memory.
        ///
        /// Channels compressed with a cpu codec are decompressed on the host and uploaded.
        ///
        /// \param outputs A device buffer of width * height elements for each channel.
        /// \param stream  If given, the work is enqueued on this stream and the call returns without waiting for it.
        ///                Blocks that fail to decompress are only reported without a stream.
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

        /// \brief Decompress every channel into host memory owned by the caller.
        ///
        /// \param outputs A host buffer of width * height elements for each channel. They do not have to be
        /// initialized.
        ///
        /// \throws std::invalid_argument on a buffer count or size mismatch.
        void get_decompressed(std::span<const std::span<T>> outputs) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            this->decompress_into(outputs, false);
        }

        /// \brief Decompress all of the channels and return them in planar fashion, one vector per channel.
        ///
        /// \note The vectors are filled with zeros first. Pass own buffers to the overload taking spans to avoid this.
        ///
        /// \return A vector of decompressed channel data, where each inner vector corresponds to a channel.
        std::vector<std::vector<T>> get_decompressed() const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            std::vector<std::vector<T>> result(m_channels.size());
            // Fill the vectors in parallel as this takes a considerable part of the time.
            std::for_each(
                std::execution::par,
                result.begin(),
                result.end(),
                [&](auto& channel) { channel.resize(m_width * m_height); });
            std::vector<std::span<T>> outputs(result.begin(), result.end());
            this->decompress_into(std::span<const std::span<T>>(outputs), true);
            return result;
        }

        /// \brief Decompress a region of every channel into host memory owned by the caller.
        ///
        /// Only the chunks that overlap the region are decompressed.
        ///
        /// \param area    The region to decompress, which must lie inside the image.
        /// \param outputs A host buffer of area.width * area.height elements for each channel, filled with the rows of
        ///                the region.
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

        /// \brief Decompress a region of some of the channels into host memory owned by the caller.
        ///
        /// \param area     The region to decompress, which must lie inside the image.
        /// \param channels The indices of the channels in any order.
        /// \param outputs  A host buffer of area.width * area.height elements for each index.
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

        /// \brief Decompress a region of every channel into device (gpu) memory.
        ///
        /// \param area    The region to decompress, which must lie inside the image.
        /// \param outputs A device buffer of area.width * area.height elements for each channel.
        /// \param stream  If given, the work is enqueued on this stream and the call returns without waiting for it.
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

        /// \brief Decompress a region of some of the channels into device (gpu) memory.
        ///
        /// \param area     The region to decompress, which must lie inside the image.
        /// \param channels The indices of the channels in any order.
        /// \param outputs  A device buffer of area.width * area.height elements for each index.
        /// \param stream   If given, the work is enqueued on this stream and the call returns without waiting for it.
        ///
        /// \throws std::out_of_range if the region exceeds the image or an index does not exist.
        /// \throws std::invalid_argument on a buffer count or size mismatch, or a buffer that is not device memory.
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

        ///@}

        /// \name Levels (downsampled copies for fast reads at power-of-two scales)
        ///@{

        /// \brief Store downsampled levels of every channel for fast reads at power-of-two scales.
        ///
        /// The levels are the mean of the pixels, except for channels that cannot be averaged like IDs, cryptomattes
        /// and depth. These take the top-left pixel instead.
        ///
        /// \note This decompresses the whole image. Setting `params::levels` when creating the image avoids that for
        ///       the gpu codecs and gives the same result.
        ///
        /// \param mode Whether to store every second power of two (4x, 16x, 64x, ...) or all of them, up to the level
        ///             that is at most 256 pixels wide and high.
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
            // The levels are small, so compress those of many channels together.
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
        /// If the level is not stored, it is computed from the next larger one or from the full resolution.
        ///
        /// \param area    The region in pixels of the full resolution.
        /// \param shift   The level to read, 0 for the full resolution.
        /// \param outputs A host buffer for each channel, filled with the rows of `channel::scaled_region(area,
        /// shift)`.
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

        /// \name Image properties
        ///@{

        /// Retrieve the index of the given channel.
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

        /// Set the channelnames in the order of the channels.
        ///
        /// \throws std::invalid_argument if there is not exactly one name per channel.
        void channel_names(std::vector<std::string> _channel_names)
        {
            if (_channel_names.size() != m_channels.size())
            {
                throw std::invalid_argument(
                    std::format(
                        "Invalid number of arguments received for setting channelnames. Expected vector size to be "
                        "exactly {} but instead got {}",
                        m_channels.size(),
                        _channel_names.size()));
            }
            m_channel_names = std::move(_channel_names);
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
        /// \throws std::runtime_error If the channels do not all have the same chunk size.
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

        /// \brief Get the block size used for compression, this is the same across all channels.
        ///
        /// \throws std::runtime_error If the channels do not all have the same block size.
        ///
        /// \return The block size in bytes.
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

        /// The tile width of all channels (see `params::tile_width`), 0 if they are not tiled.
        size_t tile_width() const noexcept
        {
            return m_channels.empty() ? 0 : m_channels.front().tile_width();
        }

        /// The tile height of all channels, 0 if they are not tiled.
        size_t tile_height() const noexcept
        {
            return m_channels.empty() ? 0 : m_channels.front().tile_height();
        }

        ///@}

    private:
        /// \brief A chunk to decompress on the host.
        struct chunk_task
        {
            size_t channel = 0;
            /// The index of the chunk within the channel.
            size_t chunk = 0;
            std::span<T> output{};
            /// The decompressed chunk to add to the output, a nullptr if there is none.
            const T* parent = nullptr;
        };

        /// \brief Elements of a chunk to add to the differences in `output`.
        struct parent_sum
        {
            T* output = nullptr;
            const T* parent = nullptr;
            size_t count = 0;
        };

        /// \brief Decompress every channel into host memory.
        ///
        /// \param outputs        A buffer of width * height elements for each channel.
        /// \param outputs_zeroed Whether the buffers are filled with zeros, in which case chunks of zeros are skipped.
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
                // Decompress all chunks at once. Those that are predicted from another channel are decompressed to the
                // difference to it, which is added once both are done. This way the parent is only decompressed once.
                std::vector<chunk_task> tasks;
                // Where the parent of a chunk is decompressed to, if it is still the chunk of another channel.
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
                        tasks.push_back({idx, chunk_idx, span, parent_output(idx, chunk_idx)});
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
                        m_channels[task.channel]
                            .decompress_cpu_chunk(task.output, task.chunk, chunk_threads, task.parent != nullptr);
                    });

                // Split the additions so that a few large chunks also use all cores.
                constexpr size_t piece_elems = size_t{1} << 16;
                std::vector<parent_sum> sums;
                for (const auto& task : tasks)
                {
                    for (size_t offset = 0; task.parent && offset < task.output.size(); offset += piece_elems)
                    {
                        sums.push_back(
                            {task.output.data() + offset,
                             task.parent + offset,
                             std::min(piece_elems, task.output.size() - offset)});
                    }
                }
                std::for_each(
                    std::execution::par,
                    sums.begin(),
                    sums.end(),
                    [](const auto& sum) { blosc2::detail::colour_backward(sum.output, sum.parent, sum.count); });
                return;
            }

            for (size_t idx = 0; idx < m_channels.size(); ++idx)
            {
                m_channels[idx].decompress_into(outputs[idx], outputs_zeroed);
            }
        }

        /// \brief Collect the chunks of all channels if they can be decompressed in a single batch.
        ///
        /// \param outputs       The output of each channel.
        /// \param chunks        Set to the chunks. The content is unspecified if this returns false.
        /// \param chunk_outputs Set to the part of the output for each chunk.
        ///
        /// \tparam Span std::span<T> for host memory or cuda::device_span<T> for device memory.
        /// \tparam View cuda::pitched_span<T> for host memory or cuda::device_pitched_span<T> for device memory.
        ///
        /// \return False if the channels are not all compressed with the same gpu codec.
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

        /// \brief Read a region of the channels `indices` into one output each.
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
                        "compressed::image::get_decompressed: expected a buffer for each of the {} channels, got {}",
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

        /// \brief Create the levels of an image that is about to be compressed on the gpu.
        ///
        /// \param resolved   How the image is compressed.
        /// \param width      The width of the image.
        /// \param height     The height of the image.
        /// \param names      The names of the channels, which decide how each of them is reduced.
        /// \param metadata   The metadata of the image, which lists the channels of its cryptomattes.
        /// \param nchannels  The number of channels.
        /// \param chunk_rows The rows of a chunk, by default those that fit the chunk size.
        ///
        /// \return A nullptr if there are no levels to build or if they have to be built on the host.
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

        /// \brief Set the levels of every channel, either from `levels` or by building them on the host.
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
                        "compressed::image::get_decompressed: expected a buffer for each of the {} channels, got {}",
                        m_channels.size(),
                        count));
            }
        }

        /// Check that a channel can be added to the image.
        ///
        /// \throws std::invalid_argument if its size is not that of the image or its tile, block or chunk size is not
        ///         that of the other channels.
        void validate_channel(const NAMESPACE_COMPRESSED_IMAGE::channel<T>& channel, const std::string_view name) const
        {
            if (channel.width() != m_width || channel.height() != m_height)
            {
                throw std::invalid_argument(
                    std::format(
                        "Cannot add channel '{}' with a size of {}x{} to an image with a size of {}x{}.",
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
                        "Cannot add channel '{}' with a tile size of {}x{} to an image with a tile size of {}x{}. All"
                        " channels must have the same tile size, which is 0x0 without tiles.",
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
                        "Cannot add channel '{}' with a block size of {:L} and a chunk size of {:L} bytes to an image"
                        " with sizes of {:L} and {:L}. All channels must have the same sizes.",
                        name,
                        channel.block_bytes(),
                        channel.chunk_bytes(),
                        m_channels.front().block_bytes(),
                        m_channels.front().chunk_bytes()));
            }
        }

        /// Check that there are either no names or one per channel.
        ///
        /// \throws std::invalid_argument if the number of names does not match.
        ///
        /// \return The names.
        static std::vector<std::string> validate_channel_names(
            std::vector<std::string> names,
            const size_t num_channels)
        {
            if (!names.empty() && names.size() != num_channels)
            {
                throw std::invalid_argument(
                    std::format(
                        "Expected either no names or one for each of the {} channels, got {} names.",
                        num_channels,
                        names.size()));
            }
            return names;
        }

        /// The bytes a band of one channel takes in memory, including the padding of its tiles.
        static size_t slot_bytes(
            const size_t band_size_aligned,
            const size_t width,
            const detail::resolved_params& resolved)
        {
            if (resolved.tile_width == 0)
            {
                return band_size_aligned;
            }
            const size_t padded = (width + resolved.tile_width - 1) / resolved.tile_width * resolved.tile_width;
            const size_t th = resolved.tile_height;
            const size_t rows = (band_size_aligned / (width * sizeof(T)) + th - 1) / th * th;
            return rows * padded * sizeof(T);
        }

#ifdef COMPRESSED_IMAGE_OIIO_AVAILABLE
        /// \brief Convert pixels from the formats of the file to T.
        ///
        /// OpenImageIO can also do this while reading, but only on a single thread.
        ///
        /// \param native  The interleaved pixels.
        /// \param formats The format of each channel in `native`.
        /// \param outputs The first element to write for each channel.
        /// \param stride  The number of elements between two pixels of a channel in `outputs`.
        static void convert_native(
            std::span<const std::byte> native,
            std::span<const OIIO::TypeDesc> formats,
            std::span<T* const> outputs,
            const size_t stride);
#endif // COMPRESSED_IMAGE_OIIO_AVAILABLE

        struct ring_buffer_slot
        {
            /// The band of each channel. With tiles it holds the padded tiles one after another.
            std::vector<util::default_init_vector<T>> deinterleaved_buffer;

            /// Resize the ring buffer slots.
            ///
            /// \note These are not page-locked as doing so takes longer than what it saves for the upload.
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

        /// The number of threads that each read, deinterleave and compress a band at a time.
        static constexpr size_t s_readers = 2;
        /// The bytes to read per call to OpenImageIO. OpenEXR only decodes the scanlines of one call in parallel, so
        /// this has to be large enough to use all threads.
        static constexpr size_t s_sub_band_bytes = size_t{32} << 20;
        /// The bytes to compress per call to a gpu codec.
        static constexpr size_t s_gpu_band_bytes = size_t{32} << 20;

        /// \brief The number of chunk rows to read and compress at once.
        ///
        /// Every call to a gpu codec has a fixed cost, so they compress several rows. The cpu codecs compress a single
        /// one.
        ///
        /// \param codec            The compression codec.
        /// \param chunk_row_bytes  The bytes of a row of chunks over all channels.
        /// \param total_chunk_rows The number of chunk rows of the image.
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
        /// The channels in the order of `m_channel_names`.
        std::vector<NAMESPACE_COMPRESSED_IMAGE::channel<T>> m_channels{};

        /// Arbitrary user metadata, not authored or managed by us, it's up to the caller to handle what goes in and
        /// comes out
        json_ordered m_metadata{};

        /// The names of the channels, empty if they have none.
        std::vector<std::string> m_channel_names{};

        /// \brief Compress the channels with a cpu codec.
        ///
        /// If `params::cross_channel` is set, the chunks of R and B (or X and Z) are stored as the difference to G (or
        /// Y) where that makes them smaller. This is not supported for tiles.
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
            // Decide which chunks to store as a difference while the parents are being compressed.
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
            // The tasks write into `pays`, so also wait for them if an exception is thrown.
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
                // The estimates can only be used if the parent was split into the same chunks.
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

        /// \brief Let the channels of a colour group know each other, so chunks that are modified later can still be
        /// predicted from them (see `channel::m_siblings`).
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
#ifdef COMPRESSED_IMAGE_OIIO_AVAILABLE

        /// \brief Read an image from one or more inputs that are opened on the same file.
        static image read_inputs(
            std::vector<std::unique_ptr<OIIO::ImageInput>> inputs,
            const read_options& options,
            const params& compression);

        /// \brief Read a contiguous channel sequence from the passed inputs
        ///
        /// OpenImageIO can only read contiguous channels at once, which is a lot faster than reading one channel at a
        /// time.
        ///
        /// Each slot of the ring buffer has a thread that reads, deinterleaves and compresses the next band until none
        /// are left.
        ///
        /// \param inputs The opened OpenImageIO ImageInputs, all on the same file and subimage.
        /// \param subimage The subimage to read
        /// \param chbegin The start channel to read
        /// \param chend The end channel to read
        /// \param resolved The parameters to compress with
        /// \param ring_buffer The buffers for the bands
        /// \param scanlines_per_chunk The number of scanlines per chunk
        /// \param chunks_per_band The number of chunk rows per band
        /// \param schunks The schunk to write each channel to
        /// \param postprocess If set, called for each band before it is compressed, see `read_options`
        /// \param levels If set, the levels to build while compressing with a gpu codec
        /// \param first_channel The index of channel `chbegin` within the image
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
