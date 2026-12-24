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
#include "util/dtype_util.h"
#include "util/metadata.h"
#include "util/postprocess.h"
#include "util/variant_t.h"


namespace py = pybind11;

namespace compressed_py
{

    /// \brief A compressed::image of any type, which python sees as a single class similar to np.ndarray.
    struct dynamic_image : public base_variant_class<compressed::image>
    {
        using base_variant_class::base_variant_class;

        /// \brief A handle to the channel at `index` that is valid until a channel is removed or extracted.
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
                        dynamic_channel::image_slot{
                            this->m_class_variant,
                            index,
                            this->m_generation,
                            *this->m_generation});
                },
                this->m_class_variant);
        }

        /// \brief The compressed size of all channels. Chunks that share their bytes only count once.
        size_t compressed_bytes() const
        {
            return std::visit([](const auto& img_ptr) { return img_ptr->compressed_bytes(); }, this->m_class_variant);
        }

        /// \brief The index of the channel called `name`.
        ///
        /// \throws py::key_error if there is no such channel.
        size_t index_of(const std::string_view name) const
        {
            try
            {
                return std::visit(
                    [&](const auto& img_ptr) { return img_ptr->channel_index(name); },
                    this->m_class_variant);
            }
            catch (const std::out_of_range&)
            {
                throw py::key_error(std::string(name));
            }
        }

        dynamic_image(
            const py::object& _dtype,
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
            // Accept np.uint8 or 'uint8' as well as an instance of numpy.dtype.
            auto dtype = py::dtype::from_args(_dtype);
            dispatch_by_dtype(
                dtype,
                [&](auto tag) -> void
                {
                    using T = decltype(tag);
                    static_assert(np_bitdepth<T>, "Unsupported type passed to the constructor");

                    // The spans refer to these arrays, which are copies if the channel had to be converted.
                    std::vector<py::array_t<T>> typed_arrays;
                    typed_arrays.reserve(channels.size());
                    std::vector<std::span<const T>> data_span;
                    for (auto& channel : channels)
                    {
                        auto& typed_array = typed_arrays.emplace_back(channel.cast<py::array_t<T>>());
                        data_span.push_back(
                            py_img_util::from_py_array(py_img_util::tag::view{}, typed_array, width, height));
                    }

                    // Declared after the converted arrays, so the GIL is acquired again before these are released.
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
                    this->m_class_variant = image;
                });
        }

        static std::shared_ptr<dynamic_image> read(
            const py::object& _dtype,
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
            bool predict_layers = false,
            std::optional<py::function> postprocess = std::nullopt)
        {
            // Accept np.uint8 or 'uint8' as well as an instance of numpy.dtype.
            auto dtype = py::dtype::from_args(_dtype);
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
                         .channel_indices = channel_indices.value_or(std::vector<int>{}),
                         .postprocess = make_postprocess<T>(postprocess)},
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
            const py::object& _dtype,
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
            bool predict_layers = false,
            std::optional<py::function> postprocess = std::nullopt)
        {
            auto dtype = py::dtype::from_args(_dtype);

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
                         .channel_indices = channel_indices.value_or(std::vector<int>{}),
                         .postprocess = make_postprocess<T>(postprocess)},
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

        /// \brief The dtype of the image at `filepath`.
        static py::dtype dtype_from_file(const std::filesystem::path& filepath)
        {
            auto input_ptr = compressed::detail::open_input(filepath);

            return from_type_desc(input_ptr->spec().format);
        }

        /// \brief The dtype of each channel of the image at `filepath`, or a single one if all of them have the same.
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

        /// \brief Compress `data` and add it as a channel.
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
                    if (data.ndim() != 2)
                    {
                        throw std::invalid_argument("Array must be 2-dimensional.");
                    }

                    py::array_t<T> typed_array = data.cast<py::array_t<T>>();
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
                this->m_class_variant);
        }

        /// \brief Add a copy of a channel with the same dtype to the image. This only copies the compressed bytes.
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
                                throw py::type_error("Channel dtype does not match the image dtype.");
                            }
                        },
                        channel->variant());
                },
                this->m_class_variant);
        }

        /// \brief The index of the channel with the given index or name.
        ///
        /// \throws py::key_error if there is no channel of that name.
        size_t resolve_index(const std::variant<size_t, std::string>& index_or_name) const
        {
            return std::holds_alternative<size_t>(index_or_name) ? std::get<size_t>(index_or_name)
                                                                 : this->index_of(std::get<std::string>(index_or_name));
        }

        void remove_channel(std::variant<size_t, std::string> index_or_name)
        {
            const size_t index = this->resolve_index(index_or_name);
            ++*this->m_generation;
            std::visit([&](auto&& img_ptr) { img_ptr->remove_channel(index); }, this->m_class_variant);
        }

        std::shared_ptr<dynamic_channel> extract_channel(std::variant<size_t, std::string> index_or_name)
        {
            const size_t index = this->resolve_index(index_or_name);
            ++*this->m_generation;
            return std::visit(
                [&](auto&& img_ptr) -> std::shared_ptr<dynamic_channel>
                {
                    using T = typename std::decay_t<decltype(*img_ptr)>::value_type;

                    compressed::channel<T> extracted = img_ptr->extract_channel(index);

                    auto channel_ptr = std::make_shared<compressed::channel<T>>(std::move(extracted));
                    return std::make_shared<dynamic_channel>(channel_ptr);
                },
                this->m_class_variant);
        }

        void print_statistics()
        {
            this->store_metadata();
            std::visit([](auto&& img_ptr) { img_ptr->print_statistics(); }, this->m_class_variant);
        }

        void write(const std::filesystem::path& filepath) const
        {
            this->store_metadata();
            py::gil_scoped_release release;
            std::visit([&](auto&& img_ptr) { img_ptr->write(filepath); }, this->m_class_variant);
        }

        double compression_ratio() const noexcept
        {
            return std::visit([](auto&& img_ptr) { return img_ptr->compression_ratio(); }, this->m_class_variant);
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

        /// \brief The channels at `indices`, in this order.
        std::vector<std::shared_ptr<dynamic_channel>> channels(std::vector<size_t> indices)
        {
            std::vector<std::shared_ptr<dynamic_channel>> out_channels;
            for (const auto index : indices)
            {
                out_channels.push_back(this->channel_handle(index));
            }
            return out_channels;
        }

        /// \brief The channels called `names`, in this order.
        std::vector<std::shared_ptr<dynamic_channel>> channels(std::vector<std::string> names)
        {
            std::vector<std::shared_ptr<dynamic_channel>> out_channels;
            for (const auto& name : names)
            {
                out_channels.push_back(this->channel_handle(this->index_of(name)));
            }
            return out_channels;
        }

        /// \brief Compress an image from one 2D (height, width) CUDA array per channel, all with the same dtype and
        /// shape.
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
            // Wait for the streams of all arrays, as these may still be written to.
            for (const auto& c : cuda)
            {
                if (c.stream)
                {
                    compressed::cuda::stream_wait_stream(cudaStreamPerThread, *c.stream);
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

        /// \brief Decompress every channel, or `region` of it, into one numpy or CUDA array per channel.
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
                    this->m_class_variant);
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
                            stream.reset(); // Run synchronously if the arrays use different streams.
                        }
                    }
                    if (!stream)
                    {
                        for (const auto& c : cuda)
                        {
                            if (c.stream)
                            {
                                compressed::cuda::stream_wait_stream(cudaStreamPerThread, *c.stream);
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
                this->m_class_variant);
        }

        /// \brief Decompress every channel, or those at the indices `channels`, into new 2D (height, width) numpy
        /// arrays.
        ///
        /// \param region The region to decompress, or the whole image if not set.
        /// \param channels The indices of the channels, or all of them if not set.
        /// \param scale The power of two to downsample by.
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
                    // The elements are uninitialized here.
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
                this->m_class_variant);
        }

        /// \brief Store downsampled levels of every channel.
        void build_levels(const compressed::enums::levels mode)
        {
            // The metadata lists the channels of the cryptomattes, which are downsampled in a different way.
            this->store_metadata();
            std::visit(
                [&](auto&& img_ptr)
                {
                    py::gil_scoped_release release;
                    img_ptr->build_levels(mode);
                },
                this->m_class_variant);
        }

        /// \brief The scales of the stored levels in ascending order.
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
                this->m_class_variant);
        }

        size_t channel_index(const std::string& channelname) const
        {
            return this->index_of(channelname);
        }

        std::vector<std::string> channel_names() const
        {
            return std::visit([&](auto&& img_ptr) { return img_ptr->channel_names(); }, this->m_class_variant);
        }

        void channel_names(std::vector<std::string> _channel_names)
        {
            std::visit([&](auto&& img_ptr) { img_ptr->channel_names(_channel_names); }, this->m_class_variant);
        }

        /// \brief The shape of the image as (nchannels, height, width).
        std::tuple<size_t, size_t, size_t> shape() const noexcept
        {
            return std::make_tuple(this->num_channels(), this->height(), this->width());
        }

        size_t width() const noexcept
        {
            return std::visit([](auto&& img_ptr) { return img_ptr->width(); }, this->m_class_variant);
        }

        size_t height() const noexcept
        {
            return std::visit([](auto&& img_ptr) { return img_ptr->height(); }, this->m_class_variant);
        }

        size_t num_channels() const noexcept
        {
            return std::visit([](auto&& img_ptr) { return img_ptr->num_channels(); }, this->m_class_variant);
        }

        void update_nthreads(size_t nthreads)
        {
            std::visit([&](auto&& img_ptr) { img_ptr->update_nthreads(nthreads); }, this->m_class_variant);
        }

        size_t block_bytes() const
        {
            return std::visit([](auto&& img_ptr) { return img_ptr->block_bytes(); }, this->m_class_variant);
        }

        size_t chunk_bytes() const
        {
            return std::visit([](auto&& img_ptr) { return img_ptr->chunk_bytes(); }, this->m_class_variant);
        }

        /// \brief The metadata as a dict that python can modify in place. This is the same dict every time.
        py::dict metadata()
        {
            if (!m_metadata)
            {
                const auto& stored = this->stored_metadata();
                m_metadata = stored.is_object() ? py::dict(to_python(stored)) : py::dict();
            }
            return *m_metadata;
        }

        /// \brief Replace the metadata with a copy of `_metadata`.
        void set_metadata(const py::dict& _metadata)
        {
            this->stored_metadata() = metadata_to_json(_metadata);
            m_metadata.reset();
        }

        /// \brief A copy of the metadata.
        py::object get_metadata()
        {
            return to_python(metadata_to_json(this->metadata()));
        }

    private:
        /// \brief The metadata of the C++ image, which does not have the changes python made to `m_metadata`.
        compressed::json_ordered& stored_metadata() const
        {
            return std::visit(
                [](auto&& img_ptr) -> compressed::json_ordered& { return img_ptr->metadata(); },
                this->m_class_variant);
        }

        /// \brief Store the changes python made to `m_metadata` in the C++ image.
        void store_metadata() const
        {
            if (m_metadata)
            {
                this->stored_metadata() = metadata_to_json(*m_metadata);
            }
        }

        /// The metadata as python sees it, nullopt until python accesses it.
        std::optional<py::dict> m_metadata{};
        /// Incremented when a channel is removed or extracted, which invalidates the handles to all channels.
        std::shared_ptr<size_t> m_generation = std::make_shared<size_t>(0);
    };

} // namespace compressed_py
