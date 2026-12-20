#pragma once

#include <array>
#include <cstring>
#include <atomic>
#include <mutex>
#include <thread>
#include <algorithm>
#include <numeric>
#include <execution>
#include <vector>
#include <span>
#include <memory>
#include <unordered_set>
#include <optional>
#include <limits>
#include <tuple>
#include <filesystem>
#include <chrono>
#include <functional>
#include <iostream>

#include <blosc2.h>
#include <nlohmann/json.hpp>

#ifdef COMPRESSED_IMAGE_OIIO_AVAILABLE
#include <OpenImageIO/imageio.h>
#include <OpenImageIO/filesystem.h>
#endif

#include "macros.h"
#include "blosc2/schunk.h"
#include "blosc2/lazyschunk.h"
#include "constants.h"
#include "channel.h"
#include "json_alias.h"
#include "image_algo.h"
#include "detail/oiio_util.h"
#include "detail/scoped_timer.h"

#include <BS_thread_pool.hpp>

namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace detail
    {
        /// The level reduction of each channel, from the image alone (no user input), in this order:
        /// cryptomatte ID / coverage ranks `<name>NN.*` of every `cryptomatte/<key>/name` = <name> in the metadata
        /// take the top-left pixel (all ranks of a layer share it, so ID and coverage stay paired) and the preview
        /// `<name>.*` the mean; a name component in the OpenEXR ID names (id, objectid, materialid, particleid,
        /// instanceid, optionally suffixed 0/1), a channel named Z / ZBack, or a layer named z / depth / zdepth take the
        /// top-left pixel; everything else (beauty, alpha, normals, position, AOVs) the mean.
        ///
        /// ponytail: the source file's UINT channel type is not known after the read converts it; pass it in if
        /// uint ID channels with other names turn up.
        inline std::vector<enums::reduction> classify_reductions(
            const std::vector<std::string>& names,
            const json_ordered& metadata,
            const size_t count
        )
        {
            auto lower = [](std::string text)
            {
                std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                return text;
            };
            std::vector<std::string> crypto_layers;
            if (metadata.is_object())
            {
                for (const auto& [key, value] : metadata.items())
                {
                    if (key.starts_with("cryptomatte/") && key.ends_with("/name") && value.is_string()
                        && std::count(key.begin(), key.end(), '/') == 2)
                    {
                        crypto_layers.push_back(value.get<std::string>());
                    }
                }
            }
            const std::array<std::string_view, 5> id_names = {"id", "objectid", "materialid", "particleid", "instanceid"};
            std::vector<enums::reduction> result(count, enums::reduction::box);
            for (size_t idx = 0; idx < std::min(count, names.size()); ++idx)
            {
                const std::string& name = names[idx];
                bool nearest = false;
                bool preview = false;
                for (const auto& layer : crypto_layers)
                {
                    if (name.size() > layer.size() + 3 && name.starts_with(layer) && std::isdigit(static_cast<unsigned char>(name[layer.size()]))
                        && std::isdigit(static_cast<unsigned char>(name[layer.size() + 1])) && name[layer.size() + 2] == '.')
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
                        parts.push_back(lowered.substr(begin, end == std::string::npos ? std::string::npos : end - begin));
                    }
                    nearest = lowered == "z" || lowered == "zback";
                    for (size_t part = 0; part < parts.size(); ++part)
                    {
                        std::string_view word = parts[part];
                        if (word.size() > 1 && (word.back() == '0' || word.back() == '1'))
                        {
                            word.remove_suffix(1);
                        }
                        if (std::find(id_names.begin(), id_names.end(), word) != id_names.end()
                            || std::find(id_names.begin(), id_names.end(), std::string_view(parts[part])) != id_names.end())
                        {
                            nearest = true;
                        }
                        if (part + 1 < parts.size() && (parts[part] == "z" || parts[part] == "depth" || parts[part] == "zdepth"))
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
    template <typename T>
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

    /// Compressed Image representation with easy access to different channels. Internally functions very similar to an NDArray
    /// with the important distinction that the number of dimensions is fixed to be 3-Dimensional (width, height, channels).
    /// They are laid out in scanline order with each channel being its own distinct object which may have any size.
    ///
    /// The image is stored in a non-resizable fashion so whatever the resolution was going into it, is what the image will be.
    /// To rescale or refit the image a new `image` has to be constructed.
    ///
    /// The data is compressed in-memory, and we store it as part of a blosc2 super-chunk, which is essentially a 3d array of
    /// super-chunk -> chunk -> block. Where having the block size fit into L1 cache and the Chunk size into L3 cache is desirable
    /// as each block can be handled by a single cpu core while the chunk fits well within shared L3 memory.
    template <typename T>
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
            std::optional<cudaStream_t> stream = std::nullopt
        )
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
                compression, enums::codec::lz4_gpu, detail::layout_hint{width, height, channels.size(), sizeof(T)}
            );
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
                     m_channel_names
                 ))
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
        /// compressed::image<uint8_t> my_image(channels, 1920, 1080, {"r", "g", "b"}, {.codec = compressed::enums::codec::zstd});
        /// \endcode
        ///
        /// \param channels A vector of spans containing the image channels (each channel is a 2D array of pixel data).
        ///					on construction these will be compressed thus the data can be safely freed after this function.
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
            const params& compression = {}
        )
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
                            channels[idx].size()
                        )
                    );
                }
            }

            // Resolved once, so a missing gpu warns once rather than once per channel.
            const auto resolved = detail::resolve_params(
                compression, enums::codec::lz4, detail::layout_hint{width, height, channels.size(), sizeof(T)}
            );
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
                         m_channel_names
                     ))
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
            const params& compression = {}
        )
            : image(
                std::vector<std::span<const T>>(channels.begin(), channels.end()),
                width,
                height,
                std::move(channel_names),
                compression
            )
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
            std::vector<std::string> channel_names = {}
        )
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
            const params& compression = {}
        )
        {
            // One input per reader thread: an ImageInput decodes one call at a time, and the line blocks of one call
            // leave OpenEXR's pool idle at its tail (Monza zips half: one input 950-1030 ms, two 860-880).
            std::vector<std::unique_ptr<OIIO::ImageInput>> inputs;
            for (size_t idx = 0; idx < s_readers; ++idx)
            {
                inputs.push_back(detail::open_input(filepath));
            }
            return image<T>::read_inputs(std::move(inputs), options, compression);
        }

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
            const params& compression = {}
        )
        {
            if (!input_ptr)
            {
                throw std::invalid_argument("compressed::image::read: the image input is null.");
            }
            std::vector<std::unique_ptr<OIIO::ImageInput>> inputs;
            inputs.push_back(std::move(input_ptr));
            return image<T>::read_inputs(std::move(inputs), options, compression);
        }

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
            const params& compression = {}
        )
        {
            _COMPRESSED_PROFILE_FUNCTION();

            // The IOMemReader must outlive every use of the ImageInput, so it lives in this scope and
            // the delegated read() (which consumes the input fully) completes before we return.
            // IOMemReader only reads from the buffer; the const_cast keeps this compatible with
            // OpenImageIO versions whose constructor takes a non-const void*.
            OIIO::Filesystem::IOMemReader memreader(
                const_cast<void*>(static_cast<const void*>(buffer.data())), buffer.size());
            OIIO::Filesystem::IOProxy* proxy = &memreader;

            OIIO::ImageSpec config;
            config.attribute("oiio:ioproxy", OIIO::TypeDesc::PTR, &proxy);

            const std::string name_hint = "buffer." + format;
            auto input_ptr = OIIO::ImageInput::open(name_hint, &config);
            if (!input_ptr)
            {
                throw std::runtime_error(
                    std::format("Unable to decode in-memory image (format hint '{}'): {}",
                                format, OIIO::geterror()));
            }
            return image<T>::read(std::move(input_ptr), options, compression);
        }

        ///@}

        /// \name Metadata
        ///@{

        /// \brief Read the metadata from the openimageio pointer into a json representation
        /// \return The metadata encoded as json. This does not recursively parse jsons!
        static json_ordered read_oiio_metadata(const OIIO::ImageSpec& spec)
        {
            return detail::param_value::to_json(spec.extra_attribs);
        }

        /// \brief Read the metadata from the file into a json representation
        ///
        /// \throws std::filesystem::filesystem_error if the file does not exist, std::runtime_error if it cannot be
        ///         opened.
        ///
        /// \return The metadata encoded as json. This does not recursively parse jsons!
        static json_ordered read_oiio_metadata(const std::filesystem::path& filepath)
        {
            return detail::param_value::to_json(detail::open_input(filepath)->spec().extra_attribs);
        }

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
        void write(const std::filesystem::path& filepath) const
        {
            _COMPRESSED_PROFILE_FUNCTION();

            if (m_channels.empty())
            {
                throw std::runtime_error(
                    std::format("Unable to write image to '{}': the image has no channels.", detail::utf8_path(filepath)));
            }

            constexpr OIIO::TypeDesc type = enums::get_type_desc<T>();
            static_assert(type != OIIO::TypeDesc::UNKNOWN, "OpenImageIO cannot write this element type");

            auto out = OIIO::ImageOutput::create(detail::utf8_path(filepath));
            if (!out)
            {
                throw std::runtime_error(
                    std::format("Unable to create an image writer for '{}': {}",
                                detail::utf8_path(filepath), OIIO::geterror()));
            }

            const int width = static_cast<int>(this->width());
            const int height = static_cast<int>(this->height());
            const int nchannels = static_cast<int>(this->num_channels());

            OIIO::ImageSpec spec(width, height, nchannels, type);
            if (!m_channel_names.empty())
            {
                spec.channelnames = m_channel_names;
            }
            detail::param_value::from_json(spec, m_metadata);

            if (!out->open(detail::utf8_path(filepath), spec))
            {
                throw std::runtime_error(
                    std::format("Unable to open '{}' for writing: {}", detail::utf8_path(filepath), out->geterror()));
            }

            // Stream band by band: each band of whole rows is region-read from every channel, interleaved and written.
            // Bands of whole chunk (or tile) rows keep the region reads on their direct path for scanline chunks.
            const size_t row_elems = static_cast<size_t>(width) * static_cast<size_t>(nchannels);
            const size_t unit_rows = m_channels.front().band_unit_rows();
            const size_t band_rows = std::max(unit_rows, s_sub_band_bytes / std::max<size_t>(1, row_elems * sizeof(T)) / unit_rows * unit_rows);
            std::vector<std::vector<T>> per_channel(static_cast<size_t>(nchannels));
            std::vector<T> band;
            for (size_t y = 0; y < this->height(); y += band_rows)
            {
                const region area{.x = 0, .y = y, .width = this->width(), .height = std::min(band_rows, this->height() - y)};
                std::vector<std::span<const T>> views;
                for (size_t c = 0; c < per_channel.size(); ++c)
                {
                    per_channel[c].resize(area.size());
                    m_channels[c].get_decompressed(area, std::span<T>(per_channel[c]));
                    views.emplace_back(per_channel[c]);
                }
                band.resize(area.size() * views.size());
                image_algo::interleave(std::span<T>(band), views);
                if (!out->write_scanlines(static_cast<int>(y), static_cast<int>(y + area.height), 0, type, band.data()))
                {
                    throw std::runtime_error(
                        std::format("Failed to write scanlines to '{}': {}", detail::utf8_path(filepath), out->geterror()));
                }
            }

            if (!out->close())
            {
                throw std::runtime_error(
                    std::format("Failed to finalize '{}': {}", detail::utf8_path(filepath), out->geterror()));
            }
        }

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
        void add_channel(NAMESPACE_COMPRESSED_IMAGE::channel<T> _channel,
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
                        m_channel_names.empty() ? "have no name" : "have a name too"
                    )
                );
            }
            if (name)
            {
                m_channel_names.push_back(std::move(*name));
            }
            m_channels.push_back(std::move(_channel));
        }

        /// Adds a channel to the image.
        ///
        /// This method moves the provided channel into the image's internal storage, compressing it and adding it to the list of channels.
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
        /// \param name (Optional) Channel name of the channel to be inserted. If no channel names are set this argument is ignored.
        /// \param compression How to compress. An unset codec takes the image's codec and level (lz4 for an image
        ///                    without channels); unset block / chunk / tile sizes take the image's, which every
        ///                    channel shares.
        void add_channel(
            std::span<const T> data,
            size_t width,
            size_t height,
            std::optional<std::string> name = std::nullopt,
            params compression = {}
        )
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
            this->add_channel(NAMESPACE_COMPRESSED_IMAGE::channel<T>(data, width, height, compression), std::move(name));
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

        auto begin() noexcept { return m_channels.begin(); }
        auto begin() const noexcept { return m_channels.begin(); }
        auto end() noexcept { return m_channels.end(); }
        auto end() const noexcept { return m_channels.end(); }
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
        template <typename... Args>
            requires (std::conjunction_v<std::is_constructible<std::string, Args>...>)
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
        template <typename... Args>
            requires (std::conjunction_v<std::is_convertible<Args, size_t>...>)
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
                            stream
                        );
                    },
                    compressor
                );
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
                [&](auto& channel) { channel.resize(m_width * m_height); }
            );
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
            const auto resolved = detail::resolve_params(m_channels.front().compression_params(), m_channels.front().codec());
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
                    const size_t level_width = NAMESPACE_COMPRESSED_IMAGE::channel<T>::level_size(m_width, shifts[level]);
                    const size_t level_height = NAMESPACE_COMPRESSED_IMAGE::channel<T>::level_size(m_height, shifts[level]);
                    auto schunks = detail::compress_gpu<T>(std::span<const std::span<const T>>(inputs), level_width, resolved);
                    for (size_t idx = first; idx < last; ++idx)
                    {
                        m_channels[idx].m_levels.emplace_back(schunk_var<T>(std::move(schunks[idx - first])), level_width, level_height, resolved.as_params());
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
                std::span<const NAMESPACE_COMPRESSED_IMAGE::channel<T>* const>(levels), scaled, outputs, std::nullopt
            );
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

        /// Names of the channels stored on the image, are stored in the same order as the logical indices. So if the channelnames
        /// are { "B", "G", "R" } accessing channel "R" would be index 2.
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
                        "Invalid number of arguments received for setting channelnames. Expected vector size to be exactly {} but instead got {}",
                        m_channels.size(),
                        _channel_names.size()
                    ).c_str()
                );
            }
            m_channel_names = _channel_names;
        }

        ///@}

        /// \name Metadata
        ///@{

        /// Arbitrary user metadata, not authored or managed by image class, it's up to the caller to handle what goes in and comes out
        void metadata(const json_ordered& _metadata) noexcept
        {
            m_metadata = _metadata;
        }

        /// Arbitrary user metadata, not authored or managed by the image class, it's up to the caller to handle what goes in and comes out
        json_ordered& metadata() noexcept
        {
            return m_metadata;
        }

        /// Arbitrary user metadata, not authored or managed by image class, it's up to the caller to handle what goes in and comes out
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
                        " unsupported."
                    );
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
                        " unsupported."
                    );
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
                            output.size()
                        )
                    );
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
                            outputs_zeroed
                        );
                    },
                    compressor
                );
                return;
            }

            const bool all_cpu = std::all_of(
                m_channels.begin(),
                m_channels.end(),
                [](const auto& channel) { return channel.is_regular_cpu(); }
            );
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
                    const auto* parent = std::get<detail::schunk<T>>(*m_channels[idx].m_schunk).cpu_chunk_at(chunk_idx)->parent.get();
                    for (size_t other = 0; parent && other < m_channels.size(); ++other)
                    {
                        const auto& schunk = std::get<detail::schunk<T>>(*m_channels[other].m_schunk);
                        if (other != idx && chunk_idx < schunk.num_chunks() && schunk.cpu_chunk_at(chunk_idx)->bytes_id() == parent
                            && schunk.chunk_elements(chunk_idx) == m_channels[idx].chunk_elems(chunk_idx))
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
                    }
                );
                // The additions in pieces of 64K elements, so few large chunks still spread over the cores.
                constexpr size_t piece = size_t{1} << 16;
                std::vector<std::tuple<T*, const T*, size_t>> pieces;
                for (const auto& [idx, chunk_idx, span, parent] : tasks)
                {
                    for (size_t offset = 0; parent && offset < span.size(); offset += piece)
                    {
                        pieces.emplace_back(span.data() + offset, parent + offset, std::min(piece, span.size() - offset));
                    }
                }
                std::for_each(
                    std::execution::par,
                    pieces.begin(),
                    pieces.end(),
                    [](const auto& p) { blosc2::detail::colour_backward(std::get<0>(p), std::get<1>(p), std::get<2>(p)); }
                );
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
        template <typename Span, typename View>
        bool batched_gpu_chunks(std::span<const Span> outputs,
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
                if (m_channels[idx].m_codec != m_channels.front().m_codec || !m_channels[idx].gpu_chunks(channel_chunks))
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
        template <typename Out>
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
                        outputs.size()
                    )
                );
            }
            std::vector<const NAMESPACE_COMPRESSED_IMAGE::channel<T>*> channels;
            for (size_t k = 0; k < indices.size(); ++k)
            {
                if (indices[k] >= m_channels.size())
                {
                    throw std::out_of_range(
                        std::format("compressed::image::get_decompressed: no channel {}", indices[k])
                    );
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
                [&](const auto* channel) { return channel->m_codec == channels.front()->m_codec; }
            );
            if (one_codec)
            {
                NAMESPACE_COMPRESSED_IMAGE::channel<T>::read_region(
                    std::span<const NAMESPACE_COMPRESSED_IMAGE::channel<T>* const>(channels), area, outputs, stream
                );
                return;
            }
            for (size_t k = 0; k < channels.size(); ++k)
            {
                NAMESPACE_COMPRESSED_IMAGE::channel<T>::read_region(
                    std::span<const NAMESPACE_COMPRESSED_IMAGE::channel<T>* const>(&channels[k], 1),
                    area,
                    outputs.subspan(k, 1),
                    stream
                );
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
            std::optional<size_t> chunk_rows = std::nullopt
        )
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
                width, height, *chunk_rows, resolved, detail::classify_reductions(names, metadata, nchannels)
            );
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
                        level_params.as_params()
                    );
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
                        count
                    )
                );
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
                        m_height
                    )
                );
            }
            if (!m_channels.empty() && (channel.tile_width() != m_channels.front().tile_width()
                || channel.tile_height() != m_channels.front().tile_height()))
            {
                throw std::invalid_argument(
                    std::format(
                        "Cannot add channel '{}': its tiles of {} x {} differ from the image's {} x {} (0 x 0: runs of"
                        " scanlines), which every channel shares.",
                        name,
                        channel.tile_width(),
                        channel.tile_height(),
                        m_channels.front().tile_width(),
                        m_channels.front().tile_height()
                    )
                );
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
                        m_channels.front().chunk_bytes()
                    )
                );
            }
        }

        /// `names` if it is empty or holds one name per channel.
        ///
        /// \throws std::invalid_argument otherwise.
        static std::vector<std::string> validate_channel_names(std::vector<std::string> names, const size_t num_channels)
        {
            if (!names.empty() && names.size() != num_channels)
            {
                throw std::invalid_argument(
                    std::format(
                        "Expected no channel names or one per channel ({}), got {} names.",
                        num_channels,
                        names.size()
                    )
                );
            }
            return names;
        }

        /// Bytes per channel of a ring slot: a band, which tiled storage holds tile-major with its padding columns.
        static size_t slot_bytes(const size_t band_size_aligned, const size_t width, const detail::resolved_params& resolved)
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
            const size_t stride
        )
        {
            _COMPRESSED_PROFILE_FUNCTION();
            std::vector<size_t> offsets;
            size_t pixel_bytes = 0;
            for (const auto& format : formats)
            {
                offsets.push_back(pixel_bytes);
                pixel_bytes += format.size();
            }
            const size_t pixels = native.size() / pixel_bytes;
            // Pixel blocks small enough to stay in L2 while every channel gathers from them: one task per channel
            // would stream the whole sub-band from memory once per channel (Monza, 32 channels: slower than OIIO).
            constexpr size_t block = 4096;
            const auto tasks = std::views::iota(size_t{0}, (pixels + block - 1) / block);
            std::for_each(
                std::execution::par,
                tasks.begin(),
                tasks.end(),
                [&](const size_t task)
                {
                    const size_t first = task * block;
                    const size_t count = std::min(block, pixels - first);
                    util::default_init_vector<std::byte> packed(count * sizeof(double));
                    util::default_init_vector<T> converted(stride == 1 ? 0 : count);
                    for (size_t channel = 0; channel < formats.size(); ++channel)
                    {
                        const size_t elem = formats[channel].size();
                        const std::byte* src = native.data() + first * pixel_bytes + offsets[channel];

                        // Gather the channel's values (fixed-size copies, so they compile to plain loads and stores).
                        auto gather = [&]<size_t N>()
                        {
                            for (size_t idx = 0; idx < count; ++idx)
                            {
                                std::memcpy(packed.data() + idx * N, src + idx * pixel_bytes, N);
                            }
                        };
                        if (elem == 2)
                        {
                            gather.template operator()<2>();
                        }
                        else if (elem == 4)
                        {
                            gather.template operator()<4>();
                        }
                        else
                        {
                            packed.resize(count * elem);
                            for (size_t idx = 0; idx < count; ++idx)
                            {
                                std::memcpy(packed.data() + idx * elem, src + idx * pixel_bytes, elem);
                            }
                        }

                        T* dst = outputs[channel] + first * stride;
                        T* converted_ptr = stride == 1 ? dst : converted.data();
                        if (!OIIO::convert_pixel_values(
                            formats[channel], packed.data(), enums::get_type_desc<T>(), converted_ptr, static_cast<int>(count)))
                        {
                            throw std::runtime_error(
                                std::format("Cannot convert channel format {} to {}", formats[channel].c_str(),
                                            enums::get_type_desc<T>().c_str())
                            );
                        }
                        if (stride != 1)
                        {
                            for (size_t idx = 0; idx < count; ++idx)
                            {
                                dst[idx * stride] = converted[idx];
                            }
                        }
                    }
                }
            );
        }
#endif // COMPRESSED_IMAGE_OIIO_AVAILABLE

        struct ring_buffer_slot
        {
            /// Planar band per channel; tile-major (chunk order, padded) with tiled storage.
            std::vector<util::default_init_vector<T>> deinterleaved_buffer;

            /// Resize the ring buffer slots.
            ///
            /// The buffers are deliberately not page-locked: registering them costs more per read (50-130 ms for
            /// 64 MB) than the pageable host-to-device copies it would speed up.
            static void resize(std::vector<ring_buffer_slot>& buffers,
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
        /// Bytes per read_scanlines / read_tiles call. OpenEXR decodes the line blocks of one call in parallel, so small
        /// calls starve its thread pool: 8 MB (4 zip blocks of an 8000-wide RGBA float image) made a read ~50% slower
        /// than a plain OIIO read of the whole image, 32 MB is faster than it (Blue_Lagoon float, lz4: 695 -> 380 ms).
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

        /// Arbitrary user metadata, not authored or managed by us, it's up to the caller to handle what goes in and comes out
        json_ordered m_metadata{};

        /// Optional set of channelnames to associate to the channels. If not specified sensible defaults are chosen. For example,
        /// if 3 channels are provided we default to { "R", "G", "B" }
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
            // The colour estimates (`blosc2::detail::colour_pays`, single-threaded per chunk) of every child chunk go to
            // the shared pool first and run while the parents compress: made one after another between the children's
            // parallel compressions they left the pool idle (photo_srgb: -10% construct time without them).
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
            std::optional<decltype(blosc2::detail::thread_pool().submit_loop(size_t{0}, size_t{1}, [](size_t) {}))> pending;
            if (!estimates.empty())
            {
                auto probe = detail::create_compression_context<T>(resolved.codec, 1, resolved.level, resolved.block_bytes, 0, width);
                blosc2_cparams cparams;
                blosc2_ctx_get_cparams(std::get<cpu_compression_context>(probe).compression_ctx.get(), &cparams);
                const size_t estimate_width = blosc2::detail::is_adaptive(cparams) ? blosc2::detail::context_width(cparams) : 0;
                const int compcode = cparams.compcode;
                pending.emplace(blosc2::detail::thread_pool().submit_loop(size_t{0}, estimates.size(), [&, estimate_width, compcode](const size_t e)
                {
                    const auto [idx, first] = estimates[e];
                    const size_t count = std::min(chunk_elems, channels[idx].size() - first);
                    const auto parent = channels[static_cast<size_t>(parent_of[idx])];
                    pays[e] = parent.size() == channels[idx].size()
                        && blosc2::detail::colour_pays(channels[idx].data() + first, parent.data() + first, count, estimate_width, compcode);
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
                ~estimates_guard() { wait(); }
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
                    resolved.codec, parent.m_num_threads, resolved.level, resolved.block_bytes, 0, width);
                auto& cpu_context = std::get<cpu_compression_context>(context).compression_ctx;
                detail::schunk<T> schunk(resolved.block_bytes, parent_schunk->chunk_bytes());
                schunk.resize(parent_schunk->num_chunks());
                // The up-front estimates hold only if the parent was cut into the same chunks; otherwise estimate here.
                const auto first_estimate = std::find_if(estimates.begin(), estimates.end(),
                                                         [idx](const auto& e) { return e[0] == idx; });
                const bool same_chunks = parent_schunk->chunk_elements() == chunk_elems
                    && first_estimate != estimates.end()
                    && static_cast<size_t>(std::count_if(estimates.begin(), estimates.end(), [idx](const auto& e) { return e[0] == idx; }))
                        == parent_schunk->num_chunks();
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
                        m_channels[members[(c + 1) % 3]].m_schunk, m_channels[members[(c + 2) % 3]].m_schunk};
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
            const params& compression
        )
        {
            _COMPRESSED_PROFILE_FUNCTION();
            static_assert(
                enums::get_type_desc<T>() != OIIO::TypeDesc::UNKNOWN,
                "OpenImageIO cannot read into this element type"
            );
            std::unique_ptr<OIIO::ImageInput>& input_ptr = inputs.front();
            if (!options.channel_names.empty() && !options.channel_indices.empty())
            {
                throw std::invalid_argument(
                    "compressed::image::read: pass either channel_names or channel_indices, not both."
                );
            }
            // Seek to the right subimage before getting the spec.
            for (const auto& input : inputs)
            {
                if (!input->seek_subimage(options.subimage, 0))
                {
                    throw std::out_of_range(
                        std::format(
                            "File does not have a subimage {}, cannot seek to it",
                            options.subimage
                        )
                    );
                }
            }
            const OIIO::ImageSpec& spec = input_ptr->spec();

            std::vector<std::string> channel_names = options.channel_names;
            for (const int index : options.channel_indices)
            {
                channel_names.push_back(spec.channelnames.at(index));
            }
            if (channel_names.empty())
            {
                channel_names = spec.channelnames;
            }
            // Resolved once up front: every band below is compressed with the codec (and tiles) that actually run.
            const auto resolved = detail::resolve_params(
                compression,
                enums::codec::lz4,
                detail::layout_hint{
                    static_cast<size_t>(spec.width), static_cast<size_t>(spec.height), channel_names.size(), sizeof(T)
                }
            );

            // Align the chunk size to the scanlines and tiles (if applicable), this makes our life considerably
            // easier and allows us to not deal with partial scanlines.
            // With tiled storage chunk_size_aligned is not a chunk but the unit a band is made of: whole rows of our
            // tiles (and of the file's tiles, which read_tiles needs), cut into tiles when the band is compressed.
            const bool tiled = resolved.tile_width != 0;
            size_t chunk_size_aligned = 0;
            if (tiled)
            {
                const size_t unit_rows = spec.tile_height != 0
                                             ? std::lcm(resolved.tile_height, static_cast<size_t>(spec.tile_height))
                                             : resolved.tile_height;
                chunk_size_aligned = unit_rows * static_cast<size_t>(spec.width) * sizeof(T);
            }
            else if (spec.tile_height != 0)
            {
                chunk_size_aligned = util::align_chunk_to_tile_bytes<T>(
                    spec.width,
                    spec.tile_height,
                    resolved.chunk_bytes
                );
            }
            else
            {
                chunk_size_aligned = util::align_chunk_to_scanlines_bytes<T>(spec.width, resolved.chunk_bytes);
            }
            // A chunk never needs to be larger than the (tile-row padded) image itself; without this clamp small images
            // still allocate (and on gpu, pin) full-size ring buffers for every channel and slot.
            const size_t image_rows = spec.tile_height != 0
                                          ? (static_cast<size_t>(spec.height) + spec.tile_height - 1) / spec.tile_height
                                          * spec.tile_height
                                          : static_cast<size_t>(spec.height);
            chunk_size_aligned = std::min(chunk_size_aligned, image_rows * spec.width * sizeof(T));

            // Get a std::vector containing a begin-end pair for all contiguous channels in our channel names.
            // So if we pass 'R', 'B' and 'A' in a rgba image we would get the following
            // { {0 - 1}, {2 - 4} }
            // This allows us to both maximize performance by handling as many channels in one go as we can while also
            // minimizing memory footprint by only ever allocating as much as we need for the max amount of contiguous
            // channels we can encounter.
            std::vector<NAMESPACE_COMPRESSED_IMAGE::channel<T>> channels;
            auto channel_ranges_contiguous = detail::get_contiguous_channels(input_ptr, channel_names);
            size_t max_num_channels = 0;
            for (const auto& [chbegin, chend] : channel_ranges_contiguous)
            {
                if (static_cast<size_t>(chend) - chbegin > max_num_channels)
                {
                    max_num_channels = static_cast<size_t>(chend) - chbegin;
                }
            }

            // One band buffer per reader thread (never more than there are bands).
            const size_t max_chunk_size = chunk_size_aligned * max_num_channels;
            const size_t total_chunk_rows = (image_rows * spec.width * sizeof(T) + chunk_size_aligned - 1) /
                chunk_size_aligned;
            const size_t chunks_per_band = band_chunk_rows(resolved.codec, max_chunk_size, total_chunk_rows);
            const size_t band_size_aligned = chunk_size_aligned * chunks_per_band;
            ring_buffer_t ring_buffer(
                std::min(s_readers, (total_chunk_rows + chunks_per_band - 1) / chunks_per_band)
            );
            ring_buffer_slot::resize(
                ring_buffer,
                max_num_channels,
                max_chunk_size,
                slot_bytes(band_size_aligned, static_cast<size_t>(spec.width), resolved)
            );

            // Read and compress the channel pairs in chunks
            // -----------------------------------------------------------------------------------
            // -----------------------------------------------------------------------------------

            // The channel names the image is constructed with, in the file's order: the user may pass them in any
            // order, such as 'A', 'G', 'R'.
            std::vector<std::string> new_channelnames{};

            // Keeps the process-wide scratch pool alive for the whole read, so the bands reuse its buffers.
            [[maybe_unused]] const auto scratch_pool = detail::scratch_pool_registry::get_or_create_for_channel();

            // Gpu levels are reduced inside the bands' compression, so their reductions are needed up front: the
            // channels in the order the image stores them, and the metadata (cryptomatte names).
            const json_ordered metadata = NAMESPACE_COMPRESSED_IMAGE::image<T>::read_oiio_metadata(spec);
            std::vector<std::string> stored_names;
            for (const auto& [chbegin, chend] : channel_ranges_contiguous)
            {
                for (int channel_idx = chbegin; channel_idx < chend; ++channel_idx)
                {
                    stored_names.push_back(spec.channelnames.at(channel_idx));
                }
            }
            auto levels = make_gpu_levels(
                resolved,
                static_cast<size_t>(spec.width),
                static_cast<size_t>(spec.height),
                stored_names,
                metadata,
                stored_names.size(),
                chunk_size_aligned / (static_cast<size_t>(spec.width) * sizeof(T))
            );

            // Iterate all the pair and extract them, refitting the buffers as needed.
            // This is where the actual work of reading start.
            for (auto [chbegin, chend] : channel_ranges_contiguous)
            {
                // Calculate some preliminary data for computing how many scanlines to extract in one go.
                int nchannels = chend - chbegin;
                const size_t bytes_per_scanline = static_cast<size_t>(spec.width) * nchannels * sizeof(T);
                const size_t chunk_size_all = chunk_size_aligned * nchannels;
                const size_t scanlines_per_chunk = chunk_size_all / bytes_per_scanline;
                std::vector<detail::schunk<T>> schunks;
                const detail::tile_grid grid{
                    .width = static_cast<size_t>(spec.width),
                    .height = static_cast<size_t>(spec.height),
                    .tile_width = resolved.tile_width,
                    .tile_height = resolved.tile_height
                };
                for ([[maybe_unused]] auto _ : std::views::iota(0, nchannels))
                {
                    auto schunk = tiled
                        ? detail::schunk<T>(resolved.block_bytes, grid.tile_elems() * sizeof(T))
                        : detail::schunk<T>(resolved.block_bytes, chunk_size_aligned);
                    size_t total_chunks = tiled
                        ? grid.count()
                        : (spec.height + scanlines_per_chunk - 1) / scanlines_per_chunk;
                    schunk.resize(total_chunks);

                    schunks.push_back(std::move(schunk));
                }

                // Pass the managed ring buffer into our streaming implementation
                if (spec.tile_height != 0)
                {
                    image<T>::template read_contiguous_channels_impl<true>(
                        inputs,
                        options.subimage,
                        chbegin,
                        chend,
                        resolved,
                        ring_buffer,
                        scanlines_per_chunk,
                        chunks_per_band,
                        schunks,
                        options.postprocess,
                        levels.get(),
                        channels.size()
                    );
                }
                else
                {
                    image<T>::template read_contiguous_channels_impl<false>(
                        inputs,
                        options.subimage,
                        chbegin,
                        chend,
                        resolved,
                        ring_buffer,
                        scanlines_per_chunk,
                        chunks_per_band,
                        schunks,
                        options.postprocess,
                        levels.get(),
                        channels.size()
                    );
                }

                for (const auto channel_idx : std::views::iota(0, nchannels))
                {
                    _COMPRESSED_PROFILE_SCOPE("generate channels");
                    channels.push_back(
                        NAMESPACE_COMPRESSED_IMAGE::channel<T>(
                            std::move(schunks[channel_idx]),
                            spec.width,
                            spec.height,
                            resolved.as_params()
                        )
                    );
                }

                for (auto channel_idx : std::views::iota(chbegin, chend))
                {
                    new_channelnames.push_back(spec.channelnames.at(channel_idx));
                }
            }

            auto img = NAMESPACE_COMPRESSED_IMAGE::image<T>(
                std::move(channels),
                spec.width,
                spec.height,
                new_channelnames
            );
            img.metadata(metadata);
            img.link_colour_groups(resolved);
            img.finish_levels(resolved, levels.get());
            return img;
        }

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
        template <bool read_tiles>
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
            const size_t first_channel
        )
        {
            _COMPRESSED_PROFILE_FUNCTION();

            const int nchannels = chend - chbegin;
            assert(inputs.front()->current_subimage() == subimage);
            const OIIO::ImageSpec& spec = inputs.front()->spec();
            const auto typedesc = enums::get_type_desc<T>();

            // Ensure this function is called with at least 1 channel to read.
            if (nchannels < 1)
            {
                throw std::runtime_error(
                    std::format(
                        "read_contiguous_channels_impl: passed number of channels is less than one. This should not happen. Got {}",
                        nchannels
                    )
                );
            }

            // Each band is read in sub-bands of s_sub_band_bytes that are deinterleaved straight into the slot's planar
            // channel buffers, so the only interleaved copy is this small buffer instead of a band-sized one per ring
            // slot. All channels are still read in one call, so compressed files are decoded once.
            const size_t row_elems = static_cast<size_t>(spec.width) * static_cast<size_t>(nchannels);
            const size_t row_step = read_tiles ? static_cast<size_t>(std::max(1, spec.tile_height)) : size_t{1};
            size_t rows_per_read = std::max<size_t>(1, s_sub_band_bytes / (row_elems * sizeof(T)));
            rows_per_read = std::max(row_step, rows_per_read / row_step * row_step);
            const size_t scanlines_per_band = scanlines_per_chunk * chunks_per_band;
            rows_per_read = std::min(rows_per_read, std::max(row_step, scanlines_per_band));

            // Colour groups among the channels read together (cross-channel prediction).
            std::vector<std::array<size_t, 3>> colour_groups;
            std::vector<size_t> layer_references;
            if (resolved.cross_channel)
            {
                const std::vector<std::string> names(
                    spec.channelnames.begin() + chbegin, spec.channelnames.begin() + chend);
                colour_groups = detail::colour_groups(names);
                if (enums::is_gpu_codec(resolved.codec) && resolved.predict_layers)
                {
                    layer_references = detail::layer_references(names, colour_groups);
                }
            }

            const size_t channel_width = static_cast<size_t>(spec.width);
            const size_t image_rows = static_cast<size_t>(spec.height);
            const size_t band_count = (image_rows + scanlines_per_band - 1) / scanlines_per_band;
            const bool tiled = resolved.tile_width != 0;
            // Only the last band can have fewer chunks, so band b starts at chunk b * full_band_chunks.
            const size_t full_band_chunks = tiled
                                                ? detail::tile_grid{
                                                      .width = channel_width,
                                                      .height = scanlines_per_band,
                                                      .tile_width = resolved.tile_width,
                                                      .tile_height = resolved.tile_height
                                                  }.count()
                                                : chunks_per_band;
            const size_t row_width = tiled ? resolved.tile_width : channel_width;

            // Where a channel is stored in another format than T the bands are read as stored and converted by
            // convert_native, not by OIIO. Only for compressed files: there the conversion overlaps decoding (full
            // frames -25..-45%); on uncompressed mosaics (1024, mixed half/float) it was +25..+70% slower than OIIO.
            // ponytail: the uncompressed loss is a per-read overhead not understood yet (freeing the 44 MB native buffer
            // alone took 11 ms); small compressed files are unmeasured and may see it too.
            std::vector<OIIO::TypeDesc> native_formats;
            size_t native_pixel_bytes = 0;
            for (int channel_idx = chbegin; channel_idx < chend; ++channel_idx)
            {
                native_formats.push_back(spec.channelformat(channel_idx));
                native_pixel_bytes += native_formats.back().size();
            }
            const bool convert = spec.get_string_attribute("compression", "none") != "none" && std::ranges::any_of(
                native_formats, [&](const OIIO::TypeDesc& format) { return format != typedesc; });
            const OIIO::TypeDesc read_format = convert ? OIIO::TypeDesc(OIIO::TypeDesc::UNKNOWN) : typedesc;

            // Compress the band in `slot` (`band_rows` rows) into the chunks from `first_chunk` on.
            auto compress_band = [&](ring_buffer_slot& slot, const size_t band_rows, const size_t first_chunk)
            {
                _COMPRESSED_PROFILE_SCOPE("compress band");
                // With tiles the band's rows are cut into tiles (chunk order) before they are compressed.
                const detail::tile_grid band_tiles{
                    .width = channel_width,
                    .height = band_rows,
                    .tile_width = resolved.tile_width,
                    .tile_height = resolved.tile_height
                };
                const size_t chunk_elements = tiled ? band_tiles.tile_elems() : scanlines_per_chunk * channel_width;
                const size_t read_elements = tiled ? band_tiles.count() * chunk_elements : band_rows * channel_width;
                const size_t band_chunks = (read_elements + chunk_elements - 1) / chunk_elements;

                // ponytail: with tiles the postprocess sees the band tile-major (fine for per-pixel conversions, which
                // is what it is for); call it per sub-band before the scatter if a caller ever needs scanline order.
                std::vector<std::span<T>> channel_spans;
                channel_spans.reserve(nchannels);
                for (auto channel_idx : std::views::iota(0, nchannels))
                {
                    auto channel_span = std::span<T>(slot.deinterleaved_buffer[channel_idx].data(), read_elements);
                    if (tiled)
                    {
                        detail::pad_tiles<T>(
                            channel_span, channel_width, band_rows, resolved.tile_width, resolved.tile_height
                        );
                    }
                    if (postprocess)
                    {
                        postprocess(chbegin + channel_idx, channel_span);
                    }
                    channel_spans.push_back(channel_span);
                }

                if (enums::is_gpu_codec(resolved.codec))
                {
                    // All channels of the band in batched nvcomp calls: one scratch buffer and one sync per call
                    // instead of per channel, and enough blocks to actually fill the gpu.
                    // Reader threads start on device 0, so the device is the resolved one, not the current.
                    const auto context = cuda::make_compression_context<T>(
                        resolved.codec,
                        resolved.gpu_device,
                        resolved.block_bytes,
                        row_width
                    );
                    // Every chunk of every channel in the band, channel-major.
                    std::vector<std::span<const T>> inputs_spans;
                    inputs_spans.reserve(channel_spans.size() * band_chunks);
                    for (const auto& channel_span : channel_spans)
                    {
                        for (size_t offset = 0; offset < read_elements; offset += chunk_elements)
                        {
                            inputs_spans.push_back(
                                channel_span.subspan(offset, std::min(chunk_elements, read_elements - offset))
                            );
                        }
                    }
                    cuda::batch_tap tap;
                    if (levels)
                    {
                        tap = [&](const std::span<const size_t> indices, const std::span<const std::byte* const> device_chunks)
                        {
                            std::vector<typename detail::gpu_levels<T>::chunk_ref> refs;
                            for (size_t k = 0; k < indices.size(); ++k)
                            {
                                const size_t idx = indices[k];
                                refs.push_back({
                                    first_channel + idx / band_chunks,
                                    first_chunk + idx % band_chunks,
                                    device_chunks[k],
                                    device_chunks[k] == nullptr ? inputs_spans[idx][0] : T{}
                                });
                            }
                            levels->reduce(refs);
                        };
                    }
                    std::vector<size_t> first_chunks;
                    for (auto channel_idx : std::views::iota(0, nchannels))
                    {
                        first_chunks.push_back(static_cast<size_t>(channel_idx) * band_chunks);
                    }
                    const auto groups = detail::chunk_groups(colour_groups, first_chunks, band_chunks, layer_references);
                    std::vector<cuda::compressed_chunk<T>> chunks;
                    auto compressor = cuda::make_compressor<T>(resolved.codec);
                    std::visit(
                        [&](auto& _compressor)
                        {
                            chunks = _compressor.compress_batch(
                                std::span<const std::span<const T>>(inputs_spans),
                                context,
                                0,
                                std::nullopt,
                                groups,
                                tap
                            );
                        },
                        compressor
                    );
                    for (auto channel_idx : std::views::iota(0, nchannels))
                    {
                        for (size_t band_chunk = 0; band_chunk < band_chunks; ++band_chunk)
                        {
                            schunks[channel_idx].set_chunk(
                                std::move(chunks[static_cast<size_t>(channel_idx) * band_chunks + band_chunk]),
                                first_chunk + band_chunk
                            );
                        }
                    }
                    return;
                }

                // One context per band, reused for every channel: a blosc2 context with nthreads > 1 starts (and on
                // free joins) its own thread pool, so one context per channel per chunk paid that every time. The
                // threads are split across the readers that compress concurrently instead of each claiming the
                // whole machine.
                auto context = detail::create_compression_context<T>(
                    resolved.codec,
                    std::max<size_t>(1, std::thread::hardware_concurrency() / ring_buffer.size()),
                    resolved.level,
                    resolved.block_bytes,
                    0,
                    row_width
                );
                auto& cpu_context = std::get<cpu_compression_context>(context).compression_ctx;
                // Colour groups: members 0 and 2 (R, B / X, Z) may store their difference to member 1, compressed first.
                std::vector<int> parent_of(static_cast<size_t>(nchannels), -1);
                for (const auto& members : colour_groups)
                {
                    parent_of[members[0]] = static_cast<int>(members[1]);
                    parent_of[members[2]] = static_cast<int>(members[1]);
                }
                for (const bool children : {false, true})
                {
                    for (auto channel_idx : std::views::iota(0, nchannels))
                    {
                        const int parent = parent_of[static_cast<size_t>(channel_idx)];
                        if ((parent >= 0) != children)
                        {
                            continue;
                        }
                        for (size_t band_chunk = 0; band_chunk < band_chunks; ++band_chunk)
                        {
                            const size_t offset = band_chunk * chunk_elements;
                            const size_t count = std::min(chunk_elements, read_elements - offset);
                            const auto values = channel_spans[channel_idx].subspan(offset, count);
                            if (children)
                            {
                                schunks[channel_idx].set_chunk_from_parent(
                                    cpu_context,
                                    values,
                                    channel_spans[static_cast<size_t>(parent)].subspan(offset, count),
                                    schunks[static_cast<size_t>(parent)],
                                    first_chunk + band_chunk
                                );
                                continue;
                            }
                            schunks[channel_idx].set_chunk(cpu_context, values, first_chunk + band_chunk, false /* validate_chunk_sizes */);
                        }
                    }
                }
            };

            std::atomic<size_t> next_band{0};
            std::atomic<bool> failed{false};
            // An ImageInput decodes one call at a time; readers sharing an input take turns.
            std::vector<std::mutex> input_mutexes(inputs.size());

            auto reader = [&](const size_t reader_idx)
            {
                ring_buffer_slot& slot = ring_buffer[reader_idx];
                OIIO::ImageInput& input = *inputs[reader_idx % inputs.size()];
                std::mutex& input_mutex = input_mutexes[reader_idx % inputs.size()];
                util::default_init_vector<T> sub_band(rows_per_read * row_elems);
                util::default_init_vector<std::byte> native_band(
                    convert ? rows_per_read * channel_width * native_pixel_bytes : 0);
                try
                {
                    for (size_t band = next_band++; band < band_count && !failed; band = next_band++)
                    {
                        _COMPRESSED_PROFILE_SCOPE("Read Scanlines/Tiles and compress");
                        const size_t band_row = band * scanlines_per_band;
                        const size_t band_rows = std::min(scanlines_per_band, image_rows - band_row);
                        for (size_t row = 0; row < band_rows; row += rows_per_read)
                        {
                            const size_t rows = std::min(rows_per_read, band_rows - row);
                            const int y0 = spec.y + static_cast<int>(band_row + row);
                            const int y1 = y0 + static_cast<int>(rows);
                            auto sub = std::span<T>(sub_band.data(), rows * row_elems);
                            void* read_target = convert ? static_cast<void*>(native_band.data()) : sub.data();

                            bool read_successful = false;
                            {
                                const std::lock_guard lock(input_mutex);
                                if constexpr (read_tiles)
                                {
                                    _COMPRESSED_PROFILE_SCOPE("read tiles");
                                    read_successful = input.read_tiles(
                                        subimage, 0, spec.x, spec.x + spec.width, y0, y1, 0, 1, chbegin, chend, read_format,
                                        read_target
                                    );
                                }
                                else
                                {
                                    _COMPRESSED_PROFILE_SCOPE("read scanlines");
                                    read_successful = input.read_scanlines(
                                        subimage, 0, y0, y1, 0, chbegin, chend, read_format, read_target
                                    );
                                }
                            }
                            if (!read_successful)
                            {
                                throw std::runtime_error(
                                    std::format(
                                        "OIIO read failure when reading scanlines {}-{} for channels {}-{}: '{}'",
                                        y0,
                                        y1,
                                        chbegin,
                                        chend,
                                        input.geterror()
                                    )
                                );
                            }

                            _COMPRESSED_PROFILE_SCOPE("deinterleave");
                            if (convert)
                            {
                                // Scanlines convert straight into the planes; tiles into the interleaved sub-band,
                                // which deinterleave_tiles then scatters.
                                std::vector<T*> outputs;
                                for (int idx = 0; idx < nchannels; ++idx)
                                {
                                    outputs.push_back(
                                        tiled ? sub.data() + idx : slot.deinterleaved_buffer[idx].data() + row * channel_width
                                    );
                                }
                                convert_native(
                                    std::span<const std::byte>(native_band.data(), rows * channel_width * native_pixel_bytes),
                                    native_formats,
                                    outputs,
                                    tiled ? static_cast<size_t>(nchannels) : size_t{1}
                                );
                                if (!tiled)
                                {
                                    continue;
                                }
                            }
                            if (tiled)
                            {
                                std::vector<T*> planes;
                                for (int idx = 0; idx < nchannels; ++idx)
                                {
                                    planes.push_back(slot.deinterleaved_buffer[idx].data());
                                }
                                detail::deinterleave_tiles<T>(
                                    std::span<const T>(sub), static_cast<size_t>(nchannels), channel_width, row,
                                    resolved.tile_width, resolved.tile_height, std::span<T* const>(planes)
                                );
                            }
                            else
                            {
                                std::vector<std::span<T>> planar_views;
                                for (int idx = 0; idx < nchannels; ++idx)
                                {
                                    planar_views.emplace_back(
                                        slot.deinterleaved_buffer[idx].data() + row * channel_width, rows * channel_width
                                    );
                                }
                                image_algo::deinterleave(std::span<const T>(sub), planar_views);
                            }
                        }
                        compress_band(slot, band_rows, band * full_band_chunks);
                    }
                }
                catch (...)
                {
                    failed = true;
                    throw;
                }
            };

            // The compression runs on these threads too, on cudaStreamPerThread: one stable stream per reader.
            BS::thread_pool thread_pool(ring_buffer.size());
            std::vector<std::future<void>> futures;
            for (size_t reader_idx = 0; reader_idx < ring_buffer.size(); ++reader_idx)
            {
                futures.push_back(thread_pool.submit_task([&reader, reader_idx]() { reader(reader_idx); }));
            }
            std::exception_ptr error;
            for (auto& future : futures)
            {
                try
                {
                    future.get();
                }
                catch (const std::exception& e)
                {
                    get_logger()->error(std::format("Exception caught from a reader thread: {}", e.what()));
                    if (!error)
                    {
                        error = std::current_exception();
                    }
                }
            }
            if (error)
            {
                std::rethrow_exception(error);
            }

            // Now that all threads have safely populated the vectors, validate the sizes
            for (auto& schunk : schunks)
            {
                schunk.validate_chunk_sizes();
            }
        }


#endif // COMPRESSED_IMAGE_OIIO_AVAILABLE
    };
} // NAMESPACE_COMPRESSED_IMAGE
