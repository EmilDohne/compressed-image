#pragma once

#include <py_img_util/image.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <variant>
#include <vector>

#include "chunk_iterator.h"
#include "compressed/channel.h"
#include "compressed/image.h"
#include "compressed/util.h"
#include "util/cuda_array.h"
#include "util/npy_half.h"
#include "util/variant_t.h"

namespace py = pybind11;

namespace compressed_py
{
    /// \brief A region as `(x, y, width, height)`, or None for the whole image.
    using py_region = std::optional<std::tuple<size_t, size_t, size_t, size_t>>;

    inline compressed::region to_region(const std::tuple<size_t, size_t, size_t, size_t>& area)
    {
        const auto [x, y, width, height] = area;
        return compressed::region{.x = x, .y = y, .width = width, .height = height};
    }

    /// \brief A compressed::channel of any type, which python sees as a single class similar to np.ndarray.
    struct dynamic_channel : public base_variant_class<compressed::channel>
    {
        using base_variant_class::base_variant_class;

        /// \brief The channel of an image that a handle refers to.
        ///
        /// The channel is looked up on every call, as `add_channel` may move the channels of the image.
        ///
        /// \note Removing or extracting any channel of the image invalidates all of its handles. Handles must not be
        ///       used while another thread modifies the image.
        struct image_slot
        {
            variant_t<compressed::image> image;
            size_t index = 0;
            /// Incremented when a channel is removed from the image or extracted.
            std::shared_ptr<const size_t> generation;
            /// The value of `generation` when the handle was created.
            size_t expected = 0;
        };

        /// \brief Create a handle to the channel of an image.
        ///
        /// \param typed A null pointer of the channel's type, which is only used for the dtype.
        /// \param slot The channel to refer to.
        dynamic_channel(variant_t<compressed::channel> typed, image_slot slot)
            : base_variant_class(std::move(typed))
            , m_slot(std::move(slot))
        {
        }

        /// \brief The channel this holds, or the one of the image if this is a handle.
        ///
        /// \throws std::runtime_error if the image removed or extracted a channel since the handle was created.
        variant_t<compressed::channel> variant() const
        {
            if (!m_slot)
            {
                return this->m_class_variant;
            }
            if (*m_slot->generation != m_slot->expected)
            {
                throw std::runtime_error(
                    "This channel handle was invalidated by remove_channel or extract_channel on its image, get the "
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
                    static_assert(np_bitdepth<T>, "Unsupported type passed to the constructor");

                    py::array_t<T> typed_array = data.cast<py::array_t<T>>();
                    const auto view = py_img_util::from_py_array(py_img_util::tag::view{}, typed_array, width, height);

                    // Declared after the converted arrays, so the GIL is acquired again before these are released.
                    py::gil_scoped_release release;
                    this->m_class_variant = std::make_shared<compressed::channel<T>>(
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
            const py::object& _dtype,
            size_t width,
            size_t height,
            py::object fill_value,
            std::optional<compressed::enums::codec> codec = std::nullopt,
            std::optional<uint8_t> level = std::nullopt,
            std::optional<size_t> block_bytes = std::nullopt,
            std::optional<size_t> chunk_bytes = std::nullopt)
        {
            // Accept np.uint8 or 'uint8' as well as an instance of numpy.dtype.
            auto dtype = py::dtype::from_args(_dtype);
            return dispatch_by_dtype(
                dtype,
                [&](auto tag) -> std::shared_ptr<dynamic_channel>
                {
                    using T = decltype(tag);
                    static_assert(np_bitdepth<T>, "Unsupported type passed to full");

                    T value{};
                    try
                    {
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
            const py::object& _dtype,
            size_t width,
            size_t height,
            std::optional<compressed::enums::codec> codec = std::nullopt,
            std::optional<uint8_t> level = std::nullopt,
            std::optional<size_t> block_bytes = std::nullopt,
            std::optional<size_t> chunk_bytes = std::nullopt)
        {
            // Accept np.uint8 or 'uint8' as well as an instance of numpy.dtype.
            auto dtype = py::dtype::from_args(_dtype);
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

        /// \brief An independent copy of this channel. This only copies the compressed bytes.
        std::shared_ptr<dynamic_channel> copy() const
        {
            return std::visit(
                [](auto&& ch_ptr)
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;
                    auto channel = std::make_shared<compressed::channel<T>>(ch_ptr->clone());
                    return std::make_shared<dynamic_channel>(channel);
                },
                this->variant());
        }

        /// \brief The shape of the channel as (height, width).
        std::tuple<size_t, size_t> shape() const
        {
            return std::visit(
                [](auto&& ch_ptr) { return std::make_tuple(ch_ptr->height(), ch_ptr->width()); },
                this->variant());
        }

        size_t width() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->width(); }, this->variant());
        }

        size_t height() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->height(); }, this->variant());
        }

        /// \brief The size of the compressed data in bytes.
        size_t compressed_bytes() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->compressed_bytes(); }, this->variant());
        }

        /// \brief The size of the uncompressed data in bytes.
        size_t uncompressed_bytes() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->uncompressed_bytes(); }, this->variant());
        }

        /// \brief The number of chunks of the channel.
        size_t num_chunks() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->num_chunks(); }, this->variant());
        }

        /// \brief `(tile_width, tile_height)` if the chunks are tiles, or None if they are consecutive scanlines.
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
                this->variant());
        }

        /// \brief The block size used for compression in bytes.
        size_t block_bytes() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->block_bytes(); }, this->variant());
        }

        /// \brief The chunk size used for compression in bytes.
        size_t chunk_bytes() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->chunk_bytes(); }, this->variant());
        }

        /// \brief The number of elements in a chunk.
        size_t chunk_elems() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->chunk_elems(); }, this->variant());
        }

        /// \brief The size of the chunk at `chunk_index` in bytes.
        size_t chunk_bytes(size_t chunk_index) const
        {
            return std::visit([&](auto&& ch_ptr) { return ch_ptr->chunk_bytes(chunk_index); }, this->variant());
        }

        /// \brief The number of elements in the chunk at `chunk_index`.
        size_t chunk_elems(size_t chunk_index) const
        {
            return std::visit([&](auto&& ch_ptr) { return ch_ptr->chunk_elems(chunk_index); }, this->variant());
        }

        /// \brief Decompress the chunk at `chunk_idx` into `array`.
        void get_chunk(size_t chunk_idx, py::array& array) const
        {
            std::visit(
                [&](auto&& ch_ptr) -> void
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;

                    if (!py::isinstance<py::array_t<T>>(array))
                    {
                        throw py::type_error("Array must have dtype matching channel element type.");
                    }

                    // The chunk is written to the array's buffer without gaps.
                    if (array.ndim() != 1)
                    {
                        throw std::invalid_argument("Array must be 1-dimensional.");
                    }
                    if (!(array.flags() & py::array::c_style))
                    {
                        throw std::invalid_argument("Array must be C-contiguous.");
                    }

                    if (array.shape(0) != static_cast<py::ssize_t>(ch_ptr->chunk_elems(chunk_idx)))
                    {
                        throw std::invalid_argument("Array length does not match number of chunk elements.");
                    }

                    auto buf = static_cast<T*>(array.mutable_data());
                    std::span<T> buffer(buf, ch_ptr->chunk_elems(chunk_idx));

                    ch_ptr->get_chunk(chunk_idx, buffer);
                },
                this->variant());
        }

        /// \brief Decompress the chunk at `chunk_idx` into a new array.
        py::array get_chunk(size_t chunk_idx) const
        {
            return std::visit(
                [&](auto&& ch_ptr) -> py::array
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;
                    compressed::util::default_init_vector<T> buffer(this->chunk_elems(chunk_idx));
                    ch_ptr->get_chunk(chunk_idx, std::span<T>(buffer));

                    return py::array_t<T>(static_cast<py::ssize_t>(buffer.size()), buffer.data());
                },
                this->variant());
        }

        /// \brief Iterate over the chunks, which are compressed again if `writable` is true.
        std::shared_ptr<chunk_iterator> iter_chunks(const bool writable) const
        {
            return std::visit(
                [&](auto&& ch_ptr) -> std::shared_ptr<chunk_iterator>
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;
                    if (writable)
                    {
                        return std::make_shared<typed_chunk_iterator<T>>(ch_ptr->begin(), ch_ptr->end());
                    }
                    return std::make_shared<typed_chunk_iterator<const T>>(ch_ptr->cbegin(), ch_ptr->cend());
                },
                this->variant());
        }

        /// \brief Replace the chunk at `chunk_idx` with the elements of `array`.
        void set_chunk(size_t chunk_idx, py::array array)
        {
            std::visit(
                [&](auto&& ch_ptr)
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;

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

                    // The chunk is read from the buffer without gaps, which rules out views such as `a[::2]`.
                    if (!(array.flags() & py::array::c_style))
                    {
                        throw py::value_error("set_chunk requires a C-contiguous numpy array");
                    }

                    std::span<T> buffer(static_cast<T*>(info.ptr), info.size);

                    ch_ptr->set_chunk(chunk_idx, buffer);
                },
                this->variant());
        }

        /// \brief Compress a channel from a CUDA array, such as those of CuPy, PyTorch and Numba.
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

        /// \brief Decompress the channel, or `region` of it, into a numpy or CUDA array of the same dtype and size.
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
                    this->variant());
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
                this->variant());
        }

        /// \brief Decompress the channel, or `region` of it, into a new 2D (height, width) numpy array.
        py::array get_decompressed(const py_region& region) const
        {
            return std::visit(
                [&](auto&& ch_ptr) -> py::array
                {
                    using T = typename std::decay_t<decltype(*ch_ptr)>::value_type;
                    const auto area = region ? to_region(*region)
                                             : compressed::region{.width = ch_ptr->width(), .height = ch_ptr->height()};
                    // The elements are uninitialized here.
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
                this->variant());
        }

        void update_nthreads(size_t nthreads)
        {
            std::visit([=](auto&& ch_ptr) { ch_ptr->update_nthreads(nthreads); }, this->variant());
        }

        compressed::enums::codec codec() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->codec(); }, this->variant());
        }

        size_t level() const
        {
            return std::visit([](auto&& ch_ptr) { return ch_ptr->level(); }, this->variant());
        }

    private:
        std::optional<image_slot> m_slot;
    };


} // namespace compressed_py
