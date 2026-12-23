#pragma once

#include <py_img_util/image.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <variant>
#include <vector>

#include "compressed/channel.h"
#include "compressed/image.h"
#include "compressed/util.h"
#include "util/cuda_array.h"
#include "util/npy_half.h"
#include "util/variant_t.h"

namespace py = pybind11;

namespace compressed_py
{
    /// A region as Python passes it: `(x, y, width, height)`, or None for the whole image.
    using py_region = std::optional<std::tuple<size_t, size_t, size_t, size_t>>;

    inline compressed::region to_region(const std::tuple<size_t, size_t, size_t, size_t>& area)
    {
        const auto [x, y, width, height] = area;
        return compressed::region{.x = x, .y = y, .width = width, .height = height};
    }

    /// Dynamic, variant-based wrapper around a compressed::channel allowing us to bind only a single type
    /// to python exposing the data in a more pythonic dynamic fashion that is more akin to a np.ndarray
    struct dynamic_channel : public base_variant_class<compressed::channel>
    {
        using base_variant_class::base_variant_class; // inherit constructors

        /// Where a channel handle taken from an image points: the image and the channel's index in it. The handle
        /// resolves the channel on every call, so it survives `add_channel` (which may move the image's channels),
        /// and raises once `generation` moved past `expected`, i.e. after a remove_channel / extract_channel.
        /// ponytail: a remove invalidates every handle into the image, not only the affected ones; and mutating an
        /// image from another thread while a handle uses it stays undefined.
        struct image_slot
        {
            variant_t<compressed::image> image;
            size_t index = 0;
            std::shared_ptr<const size_t> generation;
            size_t expected = 0;
        };

        /// A handle to an image's channel; `typed` only carries the dtype (a null pointer of the channel's type).
        dynamic_channel(variant_t<compressed::channel> typed, image_slot slot)
            : base_variant_class(std::move(typed))
            , m_slot(std::move(slot))
        {
        }

        /// The channel this refers to: its own, or the image's channel for a handle taken from an image.
        ///
        /// \throws std::runtime_error if the image removed or extracted a channel since the handle was taken.
        variant_t<compressed::channel> variant() const
        {
            if (!m_slot)
            {
                return m_ClassVariant;
            }
            if (*m_slot->generation != m_slot->expected)
            {
                throw std::runtime_error(
                    "This channel handle was invalidated by remove_channel / extract_channel on its image; get the "
                    "channel from the image again.");
            }
            return std::visit(
                [&](const auto& image_ptr) -> variant_t<compressed::channel>
                {
                    using T = typename std::decay_t<decltype(*image_ptr)>::value_type;
                    return std::shared_ptr<compressed::channel<T>>(image_ptr, &image_ptr->channel(m_slot->index));
                },
                m_slot->image);
        }

        dynamic_channel(
            py::array data,
            size_t width,
            size_t height,
            std::optional<compressed::enums::codec> codec = std::nullopt,
            std::optional<uint8_t> level = std::nullopt,
            std::optional<size_t> block_bytes = std::nullopt,
            std::optional<size_t> chunk_bytes = std::nullopt)
        {
            dispatch_by_dtype(
                data.dtype(),
                [&](auto tag)
                {
                    using T = decltype(tag);
                    static_assert(np_bitdepth<T>, "Unsupported type passed to full");

                    py::array_t<T> typed_array = data.cast<py::array_t<T>>();
                    const auto view = py_img_util::from_py_array(py_img_util::tag::view{}, typed_array, width, height);

                    // Compress without the GIL. Declared after the converted arrays, so it is destroyed first: the GIL
                    // is back before their references are dropped, unwinding included.
                    py::gil_scoped_release release;
                    base_variant_class::m_ClassVariant = std::make_shared<compressed::channel<T>>(
                        view,
                        width,
                        height,
                        compressed::params{
                            .codec = codec,
                            .level = level,
                            .block_bytes = block_bytes,
                            .chunk_bytes = chunk_bytes});
                });
        }

        static std::shared_ptr<dynamic_channel> full(
            const py::object& dtype_,
            size_t width,
            size_t height,
            py::object fill_value,
            std::optional<compressed::enums::codec> codec = std::nullopt,
            std::optional<uint8_t> level = std::nullopt,
            std::optional<size_t> block_bytes = std::nullopt,
            std::optional<size_t> chunk_bytes = std::nullopt)
        {
            // This allows to take e.g. np.uint8 or 'uint8' as dtype rather than only allowing for an instantiated
            // numpy.dtype
            auto dtype = py::dtype::from_args(dtype_);
            return dispatch_by_dtype(
                dtype,
                [&](auto tag) -> std::shared_ptr<dynamic_channel>
                {
                    using T = decltype(tag);
                    static_assert(np_bitdepth<T>, "Unsupported type passed to full");

                    T value{};
                    try
                    {
                        // Attempt to cast the fill_value to the correct target type
                        value = fill_value.cast<T>();
                    }
                    catch (const py::cast_error&)
                    {
                        throw py::type_error("Could not convert fill_value to the target dtype.");
                    }

                    auto channel = std::make_shared<compressed::channel<T>>(compressed::channel<T>::full(
                        width,
                        height,
                        value,
                        compressed::params{
                            .codec = codec,
                            .level = level,
                            .block_bytes = block_bytes,
                            .chunk_bytes = chunk_bytes}));
                    return std::make_shared<dynamic_channel>(channel);
                });
        }

        static std::shared_ptr<dynamic_channel> full_like(const dynamic_channel& other, py::object fill_value)
        {
            return std::visit(
                [&](auto&& ch_ptr)
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;
                    T value{};
                    try
                    {
                        // Attempt to cast the fill_value to the correct target type
                        value = fill_value.cast<T>();
                    }
                    catch (const py::cast_error&)
                    {
                        throw py::type_error("Could not convert fill_value to the target dtype.");
                    }

                    auto channel =
                        std::make_shared<compressed::channel<T>>(compressed::channel<T>::full_like(*ch_ptr, value));
                    return std::make_shared<dynamic_channel>(channel);
                },
                other.variant());
        }

        static std::shared_ptr<dynamic_channel> zeros(
            const py::object& dtype_,
            size_t width,
            size_t height,
            std::optional<compressed::enums::codec> codec = std::nullopt,
            std::optional<uint8_t> level = std::nullopt,
            std::optional<size_t> block_bytes = std::nullopt,
            std::optional<size_t> chunk_bytes = std::nullopt)
        {
            // This allows to take e.g. np.uint8 or 'uint8' as dtype rather than only allowing for an instantiated
            // numpy.dtype
            auto dtype = py::dtype::from_args(dtype_);
            return dispatch_by_dtype(
                dtype,
                [&](auto tag) -> std::shared_ptr<dynamic_channel>
                {
                    using T = decltype(tag);
                    static_assert(np_bitdepth<T>, "Unsupported type passed to zeros");

                    auto channel = std::make_shared<compressed::channel<T>>(compressed::channel<T>::zeros(
                        width,
                        height,
                        compressed::params{
                            .codec = codec,
                            .level = level,
                            .block_bytes = block_bytes,
                            .chunk_bytes = chunk_bytes}));
                    return std::make_shared<dynamic_channel>(channel);
                });
        }

        static std::shared_ptr<dynamic_channel> zeros_like(const std::shared_ptr<dynamic_channel>& other)
        {
            return std::visit(
                [](auto&& ch_ptr)
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;
                    auto channel =
                        std::make_shared<compressed::channel<T>>(compressed::channel<T>::zeros_like(*ch_ptr));
                    return std::make_shared<dynamic_channel>(channel);
                },
                other->variant());
        }

        /// Create an independent, cheap deep copy of this channel (copies compressed bytes only).
        std::shared_ptr<dynamic_channel> copy() const
        {
            return std::visit(
                [](auto&& ch_ptr)
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;
                    auto channel = std::make_shared<compressed::channel<T>>(ch_ptr->clone());
                    return std::make_shared<dynamic_channel>(channel);
                },
                variant());
        }

        /// Returns the shape of the channel as (height, width).
        std::tuple<size_t, size_t> shape() const
        {
            return std::visit(
                [](auto&& ch_ptr) { return std::make_tuple(ch_ptr->height(), ch_ptr->width()); },
                variant());
        }

        size_t width() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->width(); }, variant());
        }

        size_t height() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->height(); }, variant());
        }

        /// Returns the size in bytes of the compressed data.
        size_t compressed_bytes() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->compressed_bytes(); }, variant());
        }

        /// Returns the size in elements of the uncompressed data.
        size_t uncompressed_bytes() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->uncompressed_bytes(); }, variant());
        }

        /// Returns the number of chunks in the compressed channel.
        size_t num_chunks() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->num_chunks(); }, variant());
        }

        /// `(tile_width, tile_height)` if the chunks are tiles, else None (runs of whole scanlines).
        std::optional<std::pair<size_t, size_t>> tile() const
        {
            return std::visit(
                [](auto&& ch_ptr) -> std::optional<std::pair<size_t, size_t>>
                {
                    if (!ch_ptr->tiled())
                    {
                        return std::nullopt;
                    }
                    return std::pair{ch_ptr->tile_width(), ch_ptr->tile_height()};
                },
                variant());
        }

        /// Returns the block size used for compression.
        size_t block_bytes() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->block_bytes(); }, variant());
        }

        /// Returns the chunk size used for compression.
        size_t chunk_bytes() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->chunk_bytes(); }, variant());
        }

        size_t chunk_elems() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->chunk_elems(); }, variant());
        }

        /// Returns the size of a specific chunk by index.
        /// \param chunk_index Index of the chunk to query.
        size_t chunk_bytes(size_t chunk_index) const
        {
            return std::visit([&](auto&& ch_ptr) { return ch_ptr->chunk_bytes(chunk_index); }, variant());
        }

        size_t chunk_elems(size_t chunk_index) const
        {
            return std::visit([&](auto&& ch_ptr) { return ch_ptr->chunk_elems(chunk_index); }, variant());
        }

        // Fill the passed array with the chunk data.
        void get_chunk(size_t chunk_idx, py::array& array) const
        {
            std::visit(
                [&](auto&& ch_ptr) -> void
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;

                    // Validate dtype
                    if (!py::isinstance<py::array_t<T>>(array))
                    {
                        throw py::type_error("Array must have dtype matching channel element type.");
                    }

                    // Validate dimensions and layout: the chunk is written contiguously into the array's buffer.
                    if (array.ndim() != 1)
                    {
                        throw std::invalid_argument("Array must be 1-dimensional.");
                    }
                    if (!(array.flags() & py::array::c_style))
                    {
                        throw std::invalid_argument("Array must be C-contiguous.");
                    }

                    // Validate size
                    if (array.shape(0) != static_cast<py::ssize_t>(ch_ptr->chunk_elems(chunk_idx)))
                    {
                        throw std::invalid_argument("Array length does not match number of chunk elements.");
                    }

                    // Get a mutable span and fill it
                    auto buf = static_cast<T*>(array.mutable_data());
                    std::span<T> buffer(buf, ch_ptr->chunk_elems(chunk_idx));

                    ch_ptr->get_chunk(chunk_idx, buffer);
                },
                variant());
        }

        /// Copies decompressed chunk data into the provided buffer.
        /// \param chunk_idx Index of the chunk to retrieve.
        py::array get_chunk(size_t chunk_idx) const
        {
            return std::visit(
                [&](auto&& ch_ptr) -> py::array
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;
                    compressed::util::default_init_vector<T> buffer(this->chunk_elems(chunk_idx));
                    ch_ptr->get_chunk(chunk_idx, std::span<T>(buffer));

                    // Use the size, ptr overload of array_t. Since array_t is an extension of py::array we can
                    // implicitly cast back down.
                    return py::array_t<T>(static_cast<py::ssize_t>(buffer.size()), buffer.data());
                },
                variant());
        }

        void set_chunk(size_t chunk_idx, py::array array)
        {
            std::visit(
                [&](auto&& ch_ptr)
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;

                    // Request buffer info
                    py::buffer_info info = array.request();
                    if (info.ndim != 1)
                    {
                        throw py::value_error("set_chunk requires a 1D numpy array");
                    }

                    if (!info.item_type_is_equivalent_to<T>())
                    {
                        throw py::type_error(
                            std::format(
                                "set_chunk requires numpy array of struct type '{}', instead got '{}'",
                                std::string(py::format_descriptor<T>::format()),
                                std::string(info.format)));
                    }

                    // The chunk is read contiguously from the buffer, so a strided view (e.g. `a[::2]`) would be
                    // misread.
                    if (!(array.flags() & py::array::c_style))
                    {
                        throw py::value_error("set_chunk requires a C-contiguous numpy array");
                    }

                    std::span<T> buffer(static_cast<T*>(info.ptr), info.size);

                    ch_ptr->set_chunk(chunk_idx, buffer);
                },
                variant());
        }

        /// Compress a channel straight from a CUDA array (__cuda_array_interface__: CuPy, PyTorch, Numba).
        static std::shared_ptr<dynamic_channel> from_cuda(
            const py::object& array,
            std::optional<size_t> width,
            std::optional<size_t> height,
            std::optional<compressed::enums::codec> codec,
            std::optional<uint8_t> level,
            std::optional<size_t> block_bytes,
            std::optional<size_t> chunk_bytes)
        {
            const auto cuda = parse_cuda_array(array, false, "Channel.from_cuda");
            size_t w = 0;
            size_t h = 0;
            if (cuda.shape.size() == 2)
            {
                std::tie(w, h) = cuda.width_height("Channel.from_cuda");
                if ((width && *width != w) || (height && *height != h))
                {
                    throw py::value_error("Channel.from_cuda: width/height do not match the array shape");
                }
            }
            else if (width && height)
            {
                w = *width;
                h = *height;
            }
            else
            {
                throw py::value_error("Channel.from_cuda: pass a 2D (height, width) array, or width and height");
            }
            return dispatch_by_typestr(
                cuda.typestr,
                [&](auto tag) -> std::shared_ptr<dynamic_channel>
                {
                    using T = decltype(tag);
                    py::gil_scoped_release release;
                    auto channel = std::make_shared<compressed::channel<T>>(
                        cuda.template span<const T>(),
                        w,
                        h,
                        compressed::params{
                            .codec = codec,
                            .level = level,
                            .block_bytes = block_bytes,
                            .chunk_bytes = chunk_bytes},
                        cuda.stream);
                    return std::make_shared<dynamic_channel>(std::move(channel));
                });
        }

        /// Decompress the channel, or `region` of it, into a numpy or CUDA array of the same dtype and size.
        void decompress_into(const py::object& out, const py_region& region) const
        {
            if (is_host_array(out))
            {
                std::visit(
                    [&](auto&& ch_ptr)
                    {
                        using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;
                        if (!region)
                        {
                            const auto span =
                                host_array_span<T>(out, ch_ptr->width() * ch_ptr->height(), "Channel.decompress_into");
                            py::gil_scoped_release release;
                            ch_ptr->get_decompressed(span);
                            return;
                        }
                        const auto area = to_region(*region);
                        const auto span = host_array_span<T>(out, area.size(), "Channel.decompress_into");
                        py::gil_scoped_release release;
                        ch_ptr->get_decompressed(area, span);
                    },
                    variant());
                return;
            }
            const auto cuda = parse_cuda_array(out, true, "Channel.decompress_into");
            std::visit(
                [&](auto&& ch_ptr)
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;
                    if (cuda.typestr.substr(1) != typestr_of<T>())
                    {
                        throw py::type_error(
                            std::format(
                                "Channel.decompress_into: the output dtype '{}' does not match the channel's '{}'",
                                cuda.typestr,
                                typestr_of<T>()));
                    }
                    const size_t expected = region ? to_region(*region).size() : ch_ptr->width() * ch_ptr->height();
                    if (cuda.size() != expected)
                    {
                        throw py::value_error(
                            std::format(
                                "Channel.decompress_into: expected {} elements, got {}",
                                expected,
                                cuda.size()));
                    }
                    py::gil_scoped_release release;
                    if (region)
                    {
                        ch_ptr->get_decompressed(to_region(*region), cuda.template span<T>(), cuda.stream);
                    }
                    else
                    {
                        ch_ptr->get_decompressed(cuda.template span<T>(), cuda.stream);
                    }
                },
                variant());
        }

        /// The channel, or `region` of it, as a new 2D (height, width) numpy array.
        py::array get_decompressed(const py_region& region) const
        {
            return std::visit(
                [&](auto&& ch_ptr) -> py::array
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;
                    const auto area = region ? to_region(*region)
                                             : compressed::region{.width = ch_ptr->width(), .height = ch_ptr->height()};
                    // numpy leaves new arrays uninitialized, so the decoder is the first to touch the memory.
                    py::array_t<T> result({area.height, area.width});
                    const auto span = std::span<T>(result.mutable_data(), area.size());
                    {
                        py::gil_scoped_release release;
                        if (region)
                        {
                            ch_ptr->get_decompressed(area, span);
                        }
                        else
                        {
                            ch_ptr->get_decompressed(span);
                        }
                    }
                    return result;
                },
                variant());
        }

        void update_nthreads(size_t nthreads)
        {
            std::visit([=](auto&& ch_ptr) { ch_ptr->update_nthreads(nthreads); }, variant());
        }

        compressed::enums::codec codec() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->codec(); }, variant());
        }

        size_t level() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->level(); }, variant());
        }

    private:
        std::optional<image_slot> m_slot;
    };


} // namespace compressed_py
