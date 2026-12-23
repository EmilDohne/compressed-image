#pragma once

#include <OpenImageIO/imageio.h>
#include <bit>
#include <filesystem>
#include <py_img_util/image.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl/filesystem.h>
#include <span>
#include <variant>
#include <vector>

#include "compressed/image.h"
#include "dynamic_channel.h"
#include "pybind11_json/pybind11_json.hpp"
#include "util/dtype_util.h"
#include "util/variant_t.h"


namespace py = pybind11;

namespace compressed_py
{

    /// Dynamic, variant-based wrapper around a compressed::image allowing us to bind only a single type
    /// to python exposing the data in a more pythonic dynamic fashion that is more akin to a np.ndarray
    struct dynamic_image : public base_variant_class<compressed::image>
    {
        using base_variant_class::base_variant_class; // inherit constructors

        /// Bumped by remove_channel / extract_channel, which invalidate the channel handles (see dynamic_channel).
        std::shared_ptr<size_t> m_generation = std::make_shared<size_t>(0);

        /// A handle to the channel at `index` that stays valid until the next remove_channel / extract_channel.
        ///
        /// \throws std::out_of_range if there is no such channel.
        std::shared_ptr<dynamic_channel> channel_handle(size_t index) const
        {
            return std::visit(
                [&](const auto& img_ptr)
                {
                    using T = typename std::decay_t<decltype(*img_ptr)>::value_type;
                    img_ptr->channel(index);
                    return std::make_shared<dynamic_channel>(
                        std::shared_ptr<compressed::channel<T>>{},
                        dynamic_channel::image_slot{m_ClassVariant, index, m_generation, *m_generation});
                },
                m_ClassVariant);
        }

        /// The compressed size of all channels; chunks that share their bytes count once.
        size_t compressed_bytes() const
        {
            return std::visit([](const auto& img_ptr) { return img_ptr->compressed_bytes(); }, m_ClassVariant);
        }

        /// The index of the channel called `name`. Every lookup by name goes through here, so an unknown name is a
        /// KeyError (like a dict) everywhere, while a bad index stays an IndexError.
        ///
        /// \throws py::key_error if there is none.
        size_t index_of(const std::string_view name) const
        {
            try
            {
                return std::visit([&](const auto& img_ptr) { return img_ptr->channel_index(name); }, m_ClassVariant);
            }
            catch (const std::out_of_range&)
            {
                throw py::key_error(std::string(name));
            }
        }

        dynamic_image(
            const py::object& dtype_,
            std::vector<py::array> channels,
            size_t width,
            size_t height,
            std::vector<std::string> channel_names = {},
            std::optional<compressed::enums::codec> codec = std::nullopt,
            std::optional<uint8_t> level = std::nullopt,
            std::optional<size_t> block_bytes = std::nullopt,
            std::optional<size_t> chunk_bytes = std::nullopt,
            compressed::enums::levels levels = compressed::enums::levels::none,
            std::optional<bool> cross_channel = std::nullopt,
            bool predict_layers = false)
        {
            // This allows to take e.g. np.uint8 or 'uint8' as dtype rather than only allowing for an instantiated
            // numpy.dtype
            auto dtype = py::dtype::from_args(dtype_);
            dispatch_by_dtype(
                dtype,
                [&](auto tag) -> void
                {
                    using T = decltype(tag);
                    static_assert(np_bitdepth<T>, "Unsupported type passed to full");

                    // A channel that needs a dtype or layout conversion is only owned by its converted array, so every
                    // array has to outlive the compression below.
                    std::vector<py::array_t<T>> typed_arrays;
                    typed_arrays.reserve(channels.size());
                    std::vector<std::span<const T>> data_span;
                    for (auto& channel : channels)
                    {
                        auto& typed_array = typed_arrays.emplace_back(channel.cast<py::array_t<T>>());
                        data_span.push_back(
                            py_img_util::from_py_array(py_img_util::tag::view{}, typed_array, width, height));
                    }

                    // Compress without the GIL. Declared after the converted arrays, so it is destroyed first: the GIL
                    // is back before their references are dropped, unwinding included.
                    py::gil_scoped_release release;

                    auto image = std::make_shared<compressed::image<T>>(
                        data_span,
                        width,
                        height,
                        channel_names,
                        compressed::params{
                            .codec = codec,
                            .level = level,
                            .block_bytes = block_bytes,
                            .chunk_bytes = chunk_bytes,
                            .levels = levels,
                            .cross_channel = cross_channel,
                            .predict_layers = predict_layers});
                    base_variant_class::m_ClassVariant = image;
                });
        }

        static std::shared_ptr<dynamic_image> read(
            const py::object& dtype_,
            const std::filesystem::path& filepath,
            int subimage = 0,
            std::optional<std::vector<std::string>> channel_names = std::nullopt,
            std::optional<std::vector<int>> channel_indices = std::nullopt,
            std::optional<compressed::enums::codec> codec = std::nullopt,
            std::optional<uint8_t> level = std::nullopt,
            std::optional<size_t> block_bytes = std::nullopt,
            std::optional<size_t> chunk_bytes = std::nullopt,
            compressed::enums::levels levels = compressed::enums::levels::none,
            std::optional<bool> cross_channel = std::nullopt,
            bool predict_layers = false)
        {
            // This allows to take e.g. np.uint8 or 'uint8' as dtype rather than only allowing for an instantiated
            // numpy.dtype
            auto dtype = py::dtype::from_args(dtype_);
            return dispatch_by_dtype(
                dtype,
                [&](auto tag) -> std::shared_ptr<dynamic_image>
                {
                    using T = decltype(tag);
                    static_assert(np_bitdepth<T>, "Unsupported type passed to read");

                    py::gil_scoped_release release;
                    auto image = compressed::image<T>::read(
                        filepath,
                        {.subimage = subimage,
                         .channel_names = channel_names.value_or(std::vector<std::string>{}),
                         .channel_indices = channel_indices.value_or(std::vector<int>{})},
                        {.codec = codec,
                         .level = level,
                         .block_bytes = block_bytes,
                         .chunk_bytes = chunk_bytes,
                         .levels = levels,
                         .cross_channel = cross_channel,
                         .predict_layers = predict_layers});
                    return std::make_shared<dynamic_image>(std::make_shared<compressed::image<T>>(std::move(image)));
                });
        }

        static std::shared_ptr<dynamic_image> read_from_memory(
            const py::object& dtype_,
            py::bytes data,
            std::string format,
            int subimage = 0,
            std::optional<std::vector<std::string>> channel_names = std::nullopt,
            std::optional<std::vector<int>> channel_indices = std::nullopt,
            std::optional<compressed::enums::codec> codec = std::nullopt,
            std::optional<uint8_t> level = std::nullopt,
            std::optional<size_t> block_bytes = std::nullopt,
            std::optional<size_t> chunk_bytes = std::nullopt,
            compressed::enums::levels levels = compressed::enums::levels::none,
            std::optional<bool> cross_channel = std::nullopt,
            bool predict_layers = false)
        {
            auto dtype = py::dtype::from_args(dtype_);

            // Copy the bytes into storage that outlives the (fully-consuming) read below.
            std::string storage = data.cast<std::string>();
            std::span<const std::byte> buffer(reinterpret_cast<const std::byte*>(storage.data()), storage.size());

            return dispatch_by_dtype(
                dtype,
                [&](auto tag) -> std::shared_ptr<dynamic_image>
                {
                    using T = decltype(tag);
                    static_assert(np_bitdepth<T>, "Unsupported type passed to read_from_memory");

                    py::gil_scoped_release release;
                    auto image = compressed::image<T>::read_from_memory(
                        buffer,
                        format,
                        {.subimage = subimage,
                         .channel_names = channel_names.value_or(std::vector<std::string>{}),
                         .channel_indices = channel_indices.value_or(std::vector<int>{})},
                        {.codec = codec,
                         .level = level,
                         .block_bytes = block_bytes,
                         .chunk_bytes = chunk_bytes,
                         .levels = levels,
                         .cross_channel = cross_channel,
                         .predict_layers = predict_layers});
                    return std::make_shared<dynamic_image>(std::make_shared<compressed::image<T>>(std::move(image)));
                });
        }

        static py::dtype dtype_from_file(const std::filesystem::path& filepath)
        {
            auto input_ptr = compressed::detail::open_input(filepath);

            return from_type_desc(input_ptr->spec().format);
        }

        // E.g. exr files may have multiple subtypes per-image, this will return all of those dtypes, the indices can be
        // used
        static std::vector<py::dtype> dtypes_from_file(const std::filesystem::path& filepath)
        {
            auto input_ptr = compressed::detail::open_input(filepath);

            if (input_ptr->spec().channelformats.size() > 0 && input_ptr->spec().nchannels > 0)
            {
                auto formats = input_ptr->spec().channelformats;
                std::vector<py::dtype> out_formats;
                for (auto format : formats)
                {
                    out_formats.push_back(from_type_desc(format));
                }
                return out_formats;
            }
            return {from_type_desc(input_ptr->spec().format)};
        }

        void add_channel(
            py::array data,
            size_t width,
            size_t height,
            std::optional<std::string> name = std::nullopt,
            std::optional<compressed::enums::codec> codec = std::nullopt,
            std::optional<uint8_t> level = std::nullopt,
            std::optional<size_t> block_bytes = std::nullopt,
            std::optional<size_t> chunk_bytes = std::nullopt)
        {
            std::visit(
                [&](auto&& img_ptr)
                {
                    using T = typename std::decay_t<decltype(*img_ptr)>::value_type;

                    if (!py::isinstance<py::array_t<T>>(data))
                    {
                        throw py::type_error("Array must have dtype matching image element type.");
                    }
                    // Validate dimensions
                    if (data.ndim() != 2)
                    {
                        throw std::invalid_argument("Array must be 2-dimensional.");
                    }

                    py::array_t<T> typed_array = data.cast<py::array_t<T>>();
                    // image::add_channel inherits the image's block/chunk size when these are None.
                    img_ptr->add_channel(
                        py_img_util::from_py_array(py_img_util::tag::view{}, typed_array, width, height),
                        width,
                        height,
                        name,
                        compressed::params{
                            .codec = codec,
                            .level = level,
                            .block_bytes = block_bytes,
                            .chunk_bytes = chunk_bytes});
                },
                base_variant_class::m_ClassVariant);
        }

        /// Add a cheap copy of an existing channel to the image. This copies only the compressed
        /// bytes (no decompress/recompress) and requires the channel dtype to match the image dtype.
        /// Combined with `extract_channel` this is how channels are moved between images.
        void add_channel(std::shared_ptr<dynamic_channel> channel, std::optional<std::string> name = std::nullopt)
        {
            std::visit(
                [&](auto&& img_ptr)
                {
                    using T = typename std::decay_t<decltype(*img_ptr)>::value_type;

                    std::visit(
                        [&](auto&& src_ch_ptr)
                        {
                            using U = typename std::decay_t<decltype(*src_ch_ptr)>::value_type;
                            if constexpr (std::is_same_v<T, U>)
                            {
                                img_ptr->add_channel(src_ch_ptr->clone(), name);
                            }
                            else
                            {
                                throw py::type_error("Channel dtype does not match the image dtype; cannot add it.");
                            }
                        },
                        channel->variant());
                },
                base_variant_class::m_ClassVariant);
        }

        /// The index `index_or_name` names: a KeyError for an unknown name (see `index_of`).
        size_t resolve_index(const std::variant<size_t, std::string>& index_or_name) const
        {
            return std::holds_alternative<size_t>(index_or_name) ? std::get<size_t>(index_or_name)
                                                                 : this->index_of(std::get<std::string>(index_or_name));
        }

        void remove_channel(std::variant<size_t, std::string> index_or_name)
        {
            const size_t index = this->resolve_index(index_or_name);
            ++*m_generation;
            // The C++ implementation keeps the channel names in sync (or leaves an unnamed image unnamed) and raises
            // IndexError (std::out_of_range) for an index past the end.
            std::visit([&](auto&& img_ptr) { img_ptr->remove_channel(index); }, base_variant_class::m_ClassVariant);
        }

        std::shared_ptr<dynamic_channel> extract_channel(std::variant<size_t, std::string> index_or_name)
        {
            const size_t index = this->resolve_index(index_or_name);
            ++*m_generation;
            return std::visit(
                [&](auto&& img_ptr) -> std::shared_ptr<dynamic_channel>
                {
                    using T = typename std::decay_t<decltype(*img_ptr)>::value_type;

                    compressed::channel<T> extracted = img_ptr->extract_channel(index);

                    auto channel_ptr = std::make_shared<compressed::channel<T>>(std::move(extracted));
                    return std::make_shared<dynamic_channel>(channel_ptr);
                },
                base_variant_class::m_ClassVariant);
        }

        void print_statistics()
        {
            std::visit([](auto&& img_ptr) { img_ptr->print_statistics(); }, base_variant_class::m_ClassVariant);
        }

        void write(const std::filesystem::path& filepath) const
        {
            py::gil_scoped_release release;
            std::visit([&](auto&& img_ptr) { img_ptr->write(filepath); }, base_variant_class::m_ClassVariant);
        }

        double compression_ratio() const noexcept
        {
            return std::visit(
                [](auto&& img_ptr) { return img_ptr->compression_ratio(); },
                base_variant_class::m_ClassVariant);
        }

        std::shared_ptr<dynamic_channel> channel(size_t index)
        {
            return this->channel_handle(index);
        }

        std::shared_ptr<dynamic_channel> channel(const std::string_view name)
        {
            return this->channel_handle(this->index_of(name));
        }

        std::vector<std::shared_ptr<dynamic_channel>> channels()
        {
            std::vector<std::shared_ptr<dynamic_channel>> out_channels;
            for (size_t index = 0; index < this->num_channels(); ++index)
            {
                out_channels.push_back(this->channel_handle(index));
            }
            return out_channels;
        }

        /// Retrieve a subset of channels by their logical indices, in the requested order.
        std::vector<std::shared_ptr<dynamic_channel>> channels(std::vector<size_t> indices)
        {
            std::vector<std::shared_ptr<dynamic_channel>> out_channels;
            for (const auto index : indices)
            {
                out_channels.push_back(this->channel_handle(index));
            }
            return out_channels;
        }

        /// Retrieve a subset of channels by their names, in the requested order.
        std::vector<std::shared_ptr<dynamic_channel>> channels(std::vector<std::string> names)
        {
            std::vector<std::shared_ptr<dynamic_channel>> out_channels;
            for (const auto& name : names)
            {
                out_channels.push_back(this->channel_handle(this->index_of(name)));
            }
            return out_channels;
        }

        /// Construct an image from CUDA arrays (one 2D (height, width) array per channel, same dtype and shape).
        static std::shared_ptr<dynamic_image> from_cuda(
            const std::vector<py::object>& arrays,
            std::vector<std::string> channel_names,
            std::optional<compressed::enums::codec> codec,
            std::optional<uint8_t> level,
            std::optional<size_t> block_bytes,
            std::optional<size_t> chunk_bytes,
            std::optional<bool> cross_channel,
            bool predict_layers)
        {
            if (arrays.empty())
            {
                throw py::value_error("Image.from_cuda: expected at least one array");
            }
            std::vector<cuda_array> cuda;
            for (const auto& array : arrays)
            {
                cuda.push_back(parse_cuda_array(array, false, "Image.from_cuda"));
            }
            const auto [width, height] = cuda.front().width_height("Image.from_cuda");
            for (const auto& c : cuda)
            {
                if (c.typestr != cuda.front().typestr || c.shape != cuda.front().shape)
                {
                    throw py::value_error("Image.from_cuda: all arrays must share one dtype and shape");
                }
            }
            // Order after every producer stream the arrays name, then run on our own stream.
            for (const auto& c : cuda)
            {
                if (c.stream)
                {
                    compressed::cuda::cuda_api::instance().stream_wait_stream(cudaStreamPerThread, *c.stream);
                }
            }
            return dispatch_by_typestr(
                cuda.front().typestr,
                [&](auto tag) -> std::shared_ptr<dynamic_image>
                {
                    using T = decltype(tag);
                    std::vector<compressed::cuda::device_span<const T>> spans;
                    for (const auto& c : cuda)
                    {
                        spans.push_back(c.template span<const T>());
                    }
                    py::gil_scoped_release release;
                    auto image = std::make_shared<compressed::image<T>>(
                        spans,
                        width,
                        height,
                        channel_names,
                        compressed::params{
                            .codec = codec,
                            .level = level,
                            .block_bytes = block_bytes,
                            .chunk_bytes = chunk_bytes,
                            .cross_channel = cross_channel,
                            .predict_layers = predict_layers});
                    return std::make_shared<dynamic_image>(std::move(image));
                });
        }

        /// Decompress every channel, or `region` of it, into its numpy or CUDA array (one per channel, in channel
        /// order, all of one kind).
        void decompress_into(const std::vector<py::object>& outs, const py_region& region) const
        {
            const bool host = !outs.empty() && is_host_array(outs.front());
            for (const auto& out : outs)
            {
                if (is_host_array(out) != host)
                {
                    throw py::type_error("Image.decompress_into: the arrays must be all numpy or all CUDA arrays");
                }
            }
            if (host)
            {
                std::visit(
                    [&](auto&& image_ptr)
                    {
                        using T = typename std::decay_t<decltype(*image_ptr)>::value_type;
                        if (outs.size() != image_ptr->num_channels())
                        {
                            throw py::value_error(
                                std::format(
                                    "Image.decompress_into: expected {} arrays (one per channel), got {}",
                                    image_ptr->num_channels(),
                                    outs.size()));
                        }
                        const size_t count =
                            region ? to_region(*region).size() : image_ptr->width() * image_ptr->height();
                        std::vector<std::span<T>> spans;
                        for (const auto& out : outs)
                        {
                            spans.push_back(host_array_span<T>(out, count, "Image.decompress_into"));
                        }
                        py::gil_scoped_release release;
                        if (region)
                        {
                            image_ptr->get_decompressed(to_region(*region), std::span<const std::span<T>>(spans));
                        }
                        else
                        {
                            image_ptr->get_decompressed(std::span<const std::span<T>>(spans));
                        }
                    },
                    base_variant_class::m_ClassVariant);
                return;
            }

            std::vector<cuda_array> cuda;
            for (const auto& out : outs)
            {
                cuda.push_back(parse_cuda_array(out, true, "Image.decompress_into"));
            }
            std::visit(
                [&](auto&& image_ptr)
                {
                    using T = typename std::decay_t<decltype(*image_ptr)>::value_type;
                    if (cuda.size() != image_ptr->num_channels())
                    {
                        throw py::value_error(
                            std::format(
                                "Image.decompress_into: expected {} arrays (one per channel), got {}",
                                image_ptr->num_channels(),
                                cuda.size()));
                    }
                    const size_t count = region ? to_region(*region).size() : image_ptr->width() * image_ptr->height();
                    std::vector<compressed::cuda::device_span<T>> spans;
                    std::optional<cudaStream_t> stream = cuda.empty() ? std::nullopt : cuda.front().stream;
                    for (const auto& c : cuda)
                    {
                        if (c.typestr.substr(1) != typestr_of<T>())
                        {
                            throw py::type_error(
                                std::format(
                                    "Image.decompress_into: output dtype '{}' does not match the image's '{}'",
                                    c.typestr,
                                    typestr_of<T>()));
                        }
                        if (c.size() != count)
                        {
                            throw py::value_error(
                                std::format(
                                    "Image.decompress_into: expected {} elements per array, got {}",
                                    count,
                                    c.size()));
                        }
                        spans.push_back(c.template span<T>());
                        if (c.stream != stream)
                        {
                            stream.reset(); // several streams: order after all of them and run synchronously
                        }
                    }
                    if (!stream)
                    {
                        for (const auto& c : cuda)
                        {
                            if (c.stream)
                            {
                                compressed::cuda::cuda_api::instance().stream_wait_stream(
                                    cudaStreamPerThread,
                                    *c.stream);
                            }
                        }
                    }
                    py::gil_scoped_release release;
                    if (region)
                    {
                        image_ptr->get_decompressed(
                            to_region(*region),
                            std::span<const compressed::cuda::device_span<T>>(spans),
                            stream);
                    }
                    else
                    {
                        image_ptr->get_decompressed(std::span<const compressed::cuda::device_span<T>>(spans), stream);
                    }
                },
                base_variant_class::m_ClassVariant);
        }

        /// Every channel (or the logical indices `channels`), or `region` of it, as new 2D (height, width) numpy
        /// arrays.
        std::vector<py::array> get_decompressed(
            const py_region& region,
            const std::optional<std::vector<size_t>>& channels,
            const size_t scale)
        {
            if (scale == 0 || !std::has_single_bit(scale))
            {
                throw py::value_error(std::format("scale must be a power of two, got {}", scale));
            }
            const auto shift = static_cast<size_t>(std::countr_zero(scale));
            return std::visit(
                [&](auto&& image_ptr)
                {
                    using T = typename std::decay_t<decltype(*image_ptr)>::value_type;
                    const auto full =
                        region ? to_region(*region)
                               : compressed::region{.width = image_ptr->width(), .height = image_ptr->height()};
                    if (shift > 0)
                    {
                        const size_t count = channels ? channels->size() : image_ptr->num_channels();
                        const auto scaled =
                            compressed::channel<T>::level_size(full.x + full.width, shift) - (full.x >> shift);
                        const auto scaled_h =
                            compressed::channel<T>::level_size(full.y + full.height, shift) - (full.y >> shift);
                        std::vector<py::array> out;
                        std::vector<std::span<T>> spans;
                        for (size_t idx = 0; idx < count; ++idx)
                        {
                            py::array_t<T> array(
                                {full.height == 0 ? size_t{0} : scaled_h, full.width == 0 ? size_t{0} : scaled});
                            spans.emplace_back(array.mutable_data(), static_cast<size_t>(array.size()));
                            out.push_back(std::move(array));
                        }
                        {
                            py::gil_scoped_release release;
                            if (channels)
                            {
                                for (size_t idx = 0; idx < count; ++idx)
                                {
                                    image_ptr->channel(channels->at(idx)).get_decompressed(full, shift, spans[idx]);
                                }
                            }
                            else
                            {
                                image_ptr->get_decompressed(full, shift, std::span<const std::span<T>>(spans));
                            }
                        }
                        return out;
                    }
                    const auto area = full;
                    // numpy leaves new arrays uninitialized, so the decoder is the first to touch the memory; one call
                    // for every channel lets gpu codecs batch the whole image.
                    std::vector<py::array> out;
                    std::vector<std::span<T>> spans;
                    const size_t count = channels ? channels->size() : image_ptr->num_channels();
                    for (size_t idx = 0; idx < count; ++idx)
                    {
                        py::array_t<T> array({area.height, area.width});
                        spans.emplace_back(array.mutable_data(), area.size());
                        out.push_back(std::move(array));
                    }
                    {
                        py::gil_scoped_release release;
                        if (channels)
                        {
                            // Only these channels are decompressed (the whole channel when `region` is None).
                            image_ptr->get_decompressed(
                                area,
                                std::span<const size_t>(*channels),
                                std::span<const std::span<T>>(spans));
                        }
                        else if (region)
                        {
                            image_ptr->get_decompressed(area, std::span<const std::span<T>>(spans));
                        }
                        else
                        {
                            image_ptr->get_decompressed(std::span<const std::span<T>>(spans));
                        }
                    }
                    return out;
                },
                base_variant_class::m_ClassVariant);
        }


        void build_levels(const compressed::enums::levels mode)
        {
            std::visit(
                [&](auto&& img_ptr)
                {
                    py::gil_scoped_release release;
                    img_ptr->build_levels(mode);
                },
                base_variant_class::m_ClassVariant);
        }

        /// The shifts of the stored levels (of the first channel), ascending.
        std::vector<size_t> level_scales() const
        {
            return std::visit(
                [&](auto&& img_ptr)
                {
                    std::vector<size_t> scales;
                    if (img_ptr->num_channels() > 0)
                    {
                        for (const size_t shift : img_ptr->channel(0).level_shifts())
                        {
                            scales.push_back(size_t{1} << shift);
                        }
                    }
                    return scales;
                },
                base_variant_class::m_ClassVariant);
        }

        size_t channel_index(const std::string& channelname) const
        {
            return this->index_of(channelname);
        }

        std::vector<std::string> channel_names() const
        {
            return std::visit(
                [&](auto&& img_ptr) { return img_ptr->channel_names(); },
                base_variant_class::m_ClassVariant);
        }

        void channel_names(std::vector<std::string> _channelnames)
        {
            std::visit(
                [&](auto&& img_ptr) { img_ptr->channel_names(_channelnames); },
                base_variant_class::m_ClassVariant);
        }

        /// Returns the shape of the image as (nchannels, height, width).
        std::tuple<size_t, size_t, size_t> shape() const noexcept
        {
            return std::make_tuple(this->num_channels(), this->height(), this->width());
        }

        size_t width() const noexcept
        {
            return std::visit([](auto&& img_ptr) { return img_ptr->width(); }, base_variant_class::m_ClassVariant);
        }

        size_t height() const noexcept
        {
            return std::visit([](auto&& img_ptr) { return img_ptr->height(); }, base_variant_class::m_ClassVariant);
        }

        size_t num_channels() const noexcept
        {
            return std::visit(
                [](auto&& img_ptr) { return img_ptr->num_channels(); },
                base_variant_class::m_ClassVariant);
        }

        void update_nthreads(size_t nthreads)
        {
            std::visit([&](auto&& img_ptr) { img_ptr->update_nthreads(nthreads); }, base_variant_class::m_ClassVariant);
        }

        size_t block_bytes() const
        {
            return std::visit(
                [](auto&& img_ptr) { return img_ptr->block_bytes(); },
                base_variant_class::m_ClassVariant);
        }

        size_t chunk_bytes() const
        {
            return std::visit(
                [](auto&& img_ptr) { return img_ptr->chunk_bytes(); },
                base_variant_class::m_ClassVariant);
        }

        void set_metadata(const nlohmann::json& _metadata) noexcept
        {
            std::visit([&](auto&& img_ptr) { img_ptr->metadata(_metadata); }, base_variant_class::m_ClassVariant);
        }

        nlohmann::json get_metadata() noexcept
        {
            return std::visit([](auto&& img_ptr) { return img_ptr->metadata(); }, base_variant_class::m_ClassVariant);
        }
    };

} // namespace compressed_py
