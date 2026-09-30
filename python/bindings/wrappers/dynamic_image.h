#pragma once

#include <vector>
#include <variant>
#include <span>

#include "util/variant_t.h"
#include "util/dtype_util.h"
#include "compressed/image.h"
#include "dynamic_channel.h"

#include <OpenImageIO/imageio.h>
#include "pybind11_json/pybind11_json.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <py_img_util/image.h>


namespace py = pybind11;

namespace compressed_py
{

	/// Dynamic, variant-based wrapper around a compressed::image allowing us to bind only a single type
	/// to python exposing the data in a more pythonic dynamic fashion that is more akin to a np.ndarray
	struct dynamic_image : public base_variant_class<compressed::image>
	{
		using base_variant_class::base_variant_class; // inherit constructors

		dynamic_image(
			const py::object& dtype_,
			std::vector<py::array> channels,
			size_t width,
			size_t height,
			std::vector<std::string> channel_names = {},
			compressed::enums::codec compression_codec = compressed::enums::codec::lz4,
			std::optional<size_t> compression_level = std::nullopt,
			std::optional<size_t> block_size = std::nullopt,
			std::optional<size_t> chunk_size = std::nullopt
		)
		{
			// This allows to take e.g. np.uint8 or 'uint8' as dtype rather than only allowing for an instantiated 
			// numpy.dtype
			auto dtype = py::dtype::from_args(dtype_);
			dispatch_by_dtype(dtype, [&](auto tag) -> void
				{
					using T = decltype(tag);
					static_assert(np_bitdepth<T>, "Unsupported type passed to full");

					std::vector<std::span<const T>> data_span;
					for (auto& channel : channels)
					{
						py::array_t<T> typed_array = channel.cast<py::array_t<T>>();
						data_span.push_back(py_img_util::from_py_array(py_img_util::tag::view{}, typed_array, width, height));
					}

					auto image = std::make_shared<compressed::image<T>>(
						data_span,
						width,
						height,
						channel_names,
						compression_codec,
						compression_level,
						block_size,
						chunk_size
					);
					base_variant_class::m_ClassVariant = image;
				});
		}

		static std::shared_ptr<dynamic_image> read(
			const py::object& dtype_,
			std::string filepath,
			int subimage,
			compressed::enums::codec compression_codec = compressed::enums::codec::lz4,
			std::optional<size_t> compression_level = std::nullopt,
			std::optional<size_t> block_size = std::nullopt,
			std::optional<size_t> chunk_size = std::nullopt
		)
		{
			// This allows to take e.g. np.uint8 or 'uint8' as dtype rather than only allowing for an instantiated 
			// numpy.dtype
			auto dtype = py::dtype::from_args(dtype_);
			return dispatch_by_dtype(dtype, [&](auto tag) -> std::shared_ptr<dynamic_image>
				{
					using T = decltype(tag);
					static_assert(np_bitdepth<T>, "Unsupported type passed to read");

					auto image_ptr = std::make_shared<compressed::image<T>>(
						compressed::image<T>::read(filepath, subimage, compression_codec, compression_level, block_size, chunk_size)
					);
					return std::make_shared<dynamic_image>(std::move(image_ptr));
				});
		}

		static std::shared_ptr<dynamic_image> read(
			const py::object& dtype_,
			std::string filepath,
			int subimage,
			std::vector<int> channel_indices,
			compressed::enums::codec compression_codec = compressed::enums::codec::lz4,
			std::optional<size_t> compression_level = std::nullopt,
			std::optional<size_t> block_size = std::nullopt,
			std::optional<size_t> chunk_size = std::nullopt
		)
		{
			// This allows to take e.g. np.uint8 or 'uint8' as dtype rather than only allowing for an instantiated 
			// numpy.dtype
			auto dtype = py::dtype::from_args(dtype_);
			return dispatch_by_dtype(dtype, [&](auto tag) -> std::shared_ptr<dynamic_image>
				{
					using T = decltype(tag);
					static_assert(np_bitdepth<T>, "Unsupported type passed to read");

					// Initialize the OIIO primitives
					auto input_ptr = OIIO::ImageInput::open(filepath);
					if (!input_ptr)
					{
						throw std::invalid_argument(std::format("File {} does not exist on disk", filepath));
					}

					auto image = compressed::image<T>::read(std::move(input_ptr), channel_indices, subimage, compression_codec, compression_level, block_size, chunk_size);
					auto image_ptr = std::make_shared<compressed::image<T>>(std::move(image));
					return std::make_shared<dynamic_image>(variant_t<compressed::image>(image_ptr));
				});
		}

		static std::shared_ptr<dynamic_image> read(
			const py::object& dtype_,
			std::string filepath,
			int subimage,
			std::vector<std::string> channel_names,
			compressed::enums::codec compression_codec = compressed::enums::codec::lz4,
			std::optional<size_t> compression_level = std::nullopt,
			std::optional<size_t> block_size = std::nullopt,
			std::optional<size_t> chunk_size = std::nullopt
		)
		{
			// This allows to take e.g. np.uint8 or 'uint8' as dtype rather than only allowing for an instantiated 
			// numpy.dtype
			auto dtype = py::dtype::from_args(dtype_);
			return dispatch_by_dtype(dtype, [&](auto tag) -> std::shared_ptr<dynamic_image>
				{
					using T = decltype(tag);
					static_assert(np_bitdepth<T>, "Unsupported type passed to read");

					// Initialize the OIIO primitives
					auto input_ptr = OIIO::ImageInput::open(filepath);
					if (!input_ptr)
					{
						throw std::invalid_argument(std::format("File {} does not exist on disk", filepath));
					}

					auto image = compressed::image<T>::read(std::move(input_ptr), channel_names, subimage, compression_codec, compression_level, block_size, chunk_size);
					auto image_ptr = std::make_shared<compressed::image<T>>(std::move(image));
					return std::make_shared<dynamic_image>(variant_t<compressed::image>(image_ptr));
				});
		}

		static std::shared_ptr<dynamic_image> read_from_memory(
			const py::object& dtype_,
			py::bytes data,
			std::string format,
			int subimage = 0,
			std::vector<std::string> channel_names = {},
			compressed::enums::codec compression_codec = compressed::enums::codec::lz4,
			std::optional<size_t> compression_level = std::nullopt,
			std::optional<size_t> block_size = std::nullopt,
			std::optional<size_t> chunk_size = std::nullopt
		)
		{
			auto dtype = py::dtype::from_args(dtype_);

			// Copy the bytes into storage that outlives the (fully-consuming) read below.
			std::string storage = data.cast<std::string>();
			std::span<const std::byte> buffer(
				reinterpret_cast<const std::byte*>(storage.data()), storage.size());

			return dispatch_by_dtype(dtype, [&](auto tag) -> std::shared_ptr<dynamic_image>
				{
					using T = decltype(tag);
					static_assert(np_bitdepth<T>, "Unsupported type passed to read_from_memory");

					auto image = compressed::image<T>::read_from_memory(
						buffer, format, channel_names, subimage,
						compression_codec, compression_level, block_size, chunk_size);
					auto image_ptr = std::make_shared<compressed::image<T>>(std::move(image));
					return std::make_shared<dynamic_image>(image_ptr);
				});
		}

		static py::dtype dtype_from_file(std::string filepath)
		{
			auto input_ptr = OIIO::ImageInput::open(filepath);
			if (!input_ptr)
			{
				throw std::invalid_argument(std::format("File {} does not exist on disk", filepath));
			}

			return from_type_desc(input_ptr->spec().format);
		}

		// E.g. exr files may have multiple subtypes per-image, this will return all of those dtypes, the indices can be
		// used 
		static std::vector<py::dtype> dtypes_from_file(std::string filepath)
		{
			auto input_ptr = OIIO::ImageInput::open(filepath);
			if (!input_ptr)
			{
				throw std::invalid_argument(std::format("File {} does not exist on disk", filepath));
			}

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
			return { from_type_desc(input_ptr->spec().format) };
		}

		void add_channel(
			py::array data,
			size_t width,
			size_t height,
			std::optional<std::string> name = std::nullopt,
			compressed::enums::codec compression_codec = compressed::enums::codec::lz4,
			std::optional<uint8_t> compression_level = std::nullopt,
			std::optional<size_t> block_size = std::nullopt,
            std::optional<size_t> chunk_size = std::nullopt
		)
		{
			std::visit([&](auto&& img_ptr)
				{
					using T = typename std::decay_t<decltype(*img_ptr)>::value_type;

					if (!py::isinstance<py::array_t<T>>(data))
					{
						throw std::invalid_argument("Array must have dtype matching image element type.");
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
						compression_codec,
						compression_level,
						block_size,
						chunk_size
					);
				}, base_variant_class::m_ClassVariant
			);
		}

		/// Add a cheap copy of an existing channel to the image. This copies only the compressed
		/// bytes (no decompress/recompress) and requires the channel dtype to match the image dtype.
		/// Combined with `extract_channel` this is how channels are moved between images.
		void add_channel(std::shared_ptr<dynamic_channel> channel, std::optional<std::string> name = std::nullopt)
		{
			std::visit([&](auto&& img_ptr)
				{
					using T = typename std::decay_t<decltype(*img_ptr)>::value_type;

					std::visit([&](auto&& src_ch_ptr)
						{
							using U = typename std::decay_t<decltype(*src_ch_ptr)>::value_type;
							if constexpr (std::is_same_v<T, U>)
							{
								img_ptr->add_channel(src_ch_ptr->clone(), name);
							}
							else
							{
								throw std::invalid_argument(
									"Channel dtype does not match the image dtype; cannot add it.");
							}
						}, channel->variant());
				}, base_variant_class::m_ClassVariant
			);
		}

		void remove_channel(std::variant<size_t, std::string> index_or_name)
		{
			std::visit([&](auto&& img_ptr)
				{

					if (std::holds_alternative<size_t>(index_or_name))
					{
						auto idx = std::get<size_t>(index_or_name);
						if (idx > img_ptr->num_channels())
						{
							throw std::invalid_argument(
								std::format(
									"Unable to remove channel with index {} as it does not exist on the image.",
									idx
								)
							);
						}

						auto& channels = img_ptr->channels();
						channels.erase(channels.begin() + idx);

						// Update the channel names as well
						auto channel_names = img_ptr->channelnames();
						channel_names.erase(channel_names.begin() + idx);
						img_ptr->channelnames(std::move(channel_names));
					}
					else
					{
						auto name = std::get<std::string>(index_or_name);
						// This will throw if the name doesn't exist
						auto idx = img_ptr->get_channel_offset(name);

						auto& channels = img_ptr->channels();
						channels.erase(channels.begin() + idx);

						// Update the channel names as well
						auto channel_names = img_ptr->channelnames();
						channel_names.erase(channel_names.begin() + idx);
						img_ptr->channelnames(std::move(channel_names));
					}

				}, base_variant_class::m_ClassVariant
			);
		}

		std::shared_ptr<dynamic_channel> extract_channel(std::variant<size_t, std::string> index_or_name)
		{
			return std::visit([&](auto&& img_ptr) -> std::shared_ptr<dynamic_channel>
				{
					using T = typename std::decay_t<decltype(*img_ptr)>::value_type;

					compressed::channel<T> extracted = std::holds_alternative<size_t>(index_or_name)
						? img_ptr->extract_channel(std::get<size_t>(index_or_name))
						: img_ptr->extract_channel(std::get<std::string>(index_or_name));

					auto channel_ptr = std::make_shared<compressed::channel<T>>(std::move(extracted));
					return std::make_shared<dynamic_channel>(channel_ptr);
				}, base_variant_class::m_ClassVariant
			);
		}

		void print_statistics()
		{
			std::visit([](auto&& img_ptr)
				{
					img_ptr->print_statistics();
				}, base_variant_class::m_ClassVariant
			);
		}

		void write(const std::string& filepath) const
		{
			std::visit([&](auto&& img_ptr)
				{
					img_ptr->write(filepath);
				}, base_variant_class::m_ClassVariant
			);
		}

		double compression_ratio() const noexcept
		{
			return std::visit([](auto&& img_ptr)
				{
					return img_ptr->compression_ratio();
				}, base_variant_class::m_ClassVariant
			);
		}

		std::shared_ptr<dynamic_channel> channel(size_t index)
		{
			return std::visit([&](auto&& img_ptr)
				{
					using T = typename std::decay_t<decltype(*img_ptr)>::value_type;

					auto& ch = img_ptr->channel(index);
					auto aliasing_ptr = std::shared_ptr<compressed::channel<T>>(img_ptr, &ch);
					return std::make_shared<dynamic_channel>(aliasing_ptr);
				}, base_variant_class::m_ClassVariant
			);
		}

		std::shared_ptr<dynamic_channel> channel(const std::string_view name)
		{
			return std::visit([&](auto&& img_ptr)
				{
					using T = typename std::decay_t<decltype(*img_ptr)>::value_type;

					// Here we alias 
					auto& ch = img_ptr->channel(name);
					auto aliasing_ptr = std::shared_ptr<compressed::channel<T>>(img_ptr, &ch);
					return std::make_shared<dynamic_channel>(aliasing_ptr);
				}, base_variant_class::m_ClassVariant
			);
		}

		std::vector<std::shared_ptr<dynamic_channel>> channels()
		{
			return std::visit([](auto&& img_ptr)
				{
					using T = typename std::decay_t<decltype(*img_ptr)>::value_type;

					auto& channels = img_ptr->channels();
					std::vector<std::shared_ptr<dynamic_channel>> out_channels;

					for (auto& channel : channels)
					{
						auto aliasing_ptr = std::shared_ptr<compressed::channel<T>>(img_ptr, &channel);
						out_channels.push_back(std::make_shared<dynamic_channel>(aliasing_ptr));
					}

					return out_channels;
				}, base_variant_class::m_ClassVariant
			);
		}

		/// Retrieve a subset of channels by their logical indices, in the requested order.
		std::vector<std::shared_ptr<dynamic_channel>> channels(std::vector<size_t> indices)
		{
			return std::visit([&](auto&& img_ptr)
				{
					using T = typename std::decay_t<decltype(*img_ptr)>::value_type;

					std::vector<std::shared_ptr<dynamic_channel>> out_channels;
					for (auto index : indices)
					{
						auto& channel = img_ptr->channel(index);
						auto aliasing_ptr = std::shared_ptr<compressed::channel<T>>(img_ptr, &channel);
						out_channels.push_back(std::make_shared<dynamic_channel>(aliasing_ptr));
					}
					return out_channels;
				}, base_variant_class::m_ClassVariant
			);
		}

		/// Retrieve a subset of channels by their names, in the requested order.
		std::vector<std::shared_ptr<dynamic_channel>> channels(std::vector<std::string> names)
		{
			return std::visit([&](auto&& img_ptr)
				{
					using T = typename std::decay_t<decltype(*img_ptr)>::value_type;

					std::vector<std::shared_ptr<dynamic_channel>> out_channels;
					for (const auto& name : names)
					{
						auto& channel = img_ptr->channel(name);
						auto aliasing_ptr = std::shared_ptr<compressed::channel<T>>(img_ptr, &channel);
						out_channels.push_back(std::make_shared<dynamic_channel>(aliasing_ptr));
					}
					return out_channels;
				}, base_variant_class::m_ClassVariant
			);
		}

		/// Construct an image from CUDA arrays (one 2D (height, width) array per channel, same dtype and shape).
		static std::shared_ptr<dynamic_image> from_cuda(
			const std::vector<py::object>& arrays,
			std::vector<std::string> channel_names,
			compressed::enums::codec compression_codec,
			std::optional<size_t> compression_level,
			std::optional<size_t> block_size,
			std::optional<size_t> chunk_size
		)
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
			return dispatch_by_typestr(cuda.front().typestr, [&](auto tag) -> std::shared_ptr<dynamic_image>
				{
					using T = decltype(tag);
					std::vector<compressed::cuda::device_span<const T>> spans;
					for (const auto& c : cuda)
					{
						spans.push_back(c.template span<const T>());
					}
					py::gil_scoped_release release;
					auto image = std::make_shared<compressed::image<T>>(
						spans, width, height, channel_names, compression_codec, compression_level, block_size, chunk_size
					);
					return std::make_shared<dynamic_image>(std::move(image));
				});
		}

		/// Decompress every channel into its numpy or CUDA array (one per channel, in channel order, all of one kind).
		void decompress_into(const std::vector<py::object>& outs) const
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
				std::visit([&](auto&& image_ptr)
					{
						using T = typename std::decay_t<decltype(*image_ptr)>::value_type;
						if (outs.size() != image_ptr->num_channels())
						{
							throw py::value_error(
								std::format("Image.decompress_into: expected {} arrays (one per channel), got {}",
									image_ptr->num_channels(), outs.size())
							);
						}
						std::vector<std::span<T>> spans;
						for (const auto& out : outs)
						{
							spans.push_back(host_array_span<T>(out, image_ptr->width() * image_ptr->height(), "Image.decompress_into"));
						}
						py::gil_scoped_release release;
						image_ptr->get_decompressed(std::span<const std::span<T>>(spans));
					}, base_variant_class::m_ClassVariant);
				return;
			}

			std::vector<cuda_array> cuda;
			for (const auto& out : outs)
			{
				cuda.push_back(parse_cuda_array(out, true, "Image.decompress_into"));
			}
			std::visit([&](auto&& image_ptr)
				{
					using T = typename std::decay_t<decltype(*image_ptr)>::value_type;
					if (cuda.size() != image_ptr->num_channels())
					{
						throw py::value_error(
							std::format("Image.decompress_into: expected {} arrays (one per channel), got {}",
								image_ptr->num_channels(), cuda.size())
						);
					}
					std::vector<compressed::cuda::device_span<T>> spans;
					std::optional<cudaStream_t> stream = cuda.front().stream;
					for (const auto& c : cuda)
					{
						if (c.typestr.substr(1) != typestr_of<T>())
						{
							throw py::type_error(
								std::format("Image.decompress_into: output dtype '{}' does not match the image's '{}'",
									c.typestr, typestr_of<T>())
							);
						}
						if (c.size() != image_ptr->width() * image_ptr->height())
						{
							throw py::value_error(
								std::format("Image.decompress_into: expected {} elements per array, got {}",
									image_ptr->width() * image_ptr->height(), c.size())
							);
						}
						spans.push_back(c.template span<T>());
						if (c.stream != stream)
						{
							stream.reset();  // several streams: order after all of them and run synchronously
						}
					}
					if (!stream)
					{
						for (const auto& c : cuda)
						{
							if (c.stream)
							{
								compressed::cuda::cuda_api::instance().stream_wait_stream(cudaStreamPerThread, *c.stream);
							}
						}
					}
					py::gil_scoped_release release;
					image_ptr->get_decompressed(std::span<const compressed::cuda::device_span<T>>(spans), stream);
				}, base_variant_class::m_ClassVariant);
		}

		std::vector<py::array> get_decompressed()
		{
			return std::visit([](auto&& image_ptr)
				{
					using T = typename std::decay_t<decltype(*image_ptr)>::value_type;
					// numpy leaves new arrays uninitialized, so the decoder is the first to touch the memory; one call for
					// every channel lets gpu codecs batch the whole image.
					std::vector<py::array> out;
					std::vector<std::span<T>> spans;
					for (size_t idx = 0; idx < image_ptr->num_channels(); ++idx)
					{
						py::array_t<T> array({ image_ptr->height(), image_ptr->width() });
						spans.emplace_back(array.mutable_data(), image_ptr->width() * image_ptr->height());
						out.push_back(std::move(array));
					}
					{
						py::gil_scoped_release release;
						image_ptr->get_decompressed(std::span<const std::span<T>>(spans));
					}
					return out;
				}, base_variant_class::m_ClassVariant);
		}


		size_t get_channel_index(std::string channelname)
		{
			return std::visit([&](auto&& img_ptr)
				{
					return img_ptr->get_channel_offset(channelname);
				}, base_variant_class::m_ClassVariant
			);
		}

		std::vector<std::string> channel_names() const
		{
			return std::visit([&](auto&& img_ptr)
				{
					return img_ptr->channelnames();
				}, base_variant_class::m_ClassVariant
			);
		}

		void channel_names(std::vector<std::string> _channelnames)
		{
			std::visit([&](auto&& img_ptr)
				{
					img_ptr->channelnames(_channelnames);
				}, base_variant_class::m_ClassVariant
			);
		}

		/// Returns the shape of the image as (nchannels, height, width).
		std::tuple<size_t, size_t, size_t> shape() const noexcept
		{
			return std::make_tuple(this->num_channels(), this->height(), this->width());
		}

		size_t width() const noexcept
		{
			return std::visit([](auto&& img_ptr)
				{
					return img_ptr->width();
				}, base_variant_class::m_ClassVariant
			);
		}

		size_t height() const noexcept
		{
			return std::visit([](auto&& img_ptr)
				{
					return img_ptr->height();
				}, base_variant_class::m_ClassVariant
			);
		}

		size_t num_channels() const noexcept
		{
			return std::visit([](auto&& img_ptr)
				{
					return img_ptr->num_channels();
				}, base_variant_class::m_ClassVariant
			);
		}

		void update_nthreads(size_t nthreads)
		{
			std::visit([&](auto&& img_ptr)
				{
					img_ptr->update_nthreads(nthreads);
				}, base_variant_class::m_ClassVariant
			);
		}

		size_t block_size() const
		{
			return std::visit([](auto&& img_ptr)
			{
				return img_ptr->block_size();
			}, base_variant_class::m_ClassVariant
			);
		}

		size_t chunk_size() const
		{
			return std::visit([](auto&& img_ptr)
				{
					return img_ptr->chunk_size();
				}, base_variant_class::m_ClassVariant
			);
		}

		void set_metadata(const nlohmann::json& _metadata) noexcept
		{
			std::visit([&](auto&& img_ptr)
				{
					img_ptr->metadata(_metadata);
				}, base_variant_class::m_ClassVariant
			);
		}

		nlohmann::json get_metadata() noexcept
		{
			return std::visit([](auto&& img_ptr)
				{
					return img_ptr->metadata();
				}, base_variant_class::m_ClassVariant
			);
		}

	};

} // compressed_py