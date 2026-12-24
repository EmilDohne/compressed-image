#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "wrappers/dynamic_channel.h"
#include "wrappers/dynamic_image.h"

namespace py = pybind11;

namespace compressed_py
{

    /// \brief Bind the `Image` class.
    inline void bind_compressed_image(py::module_& m)
    {
        py::class_<compressed_py::dynamic_image, std::shared_ptr<compressed_py::dynamic_image>>(m, "Image", R"doc(
A dynamically-typed compressed image composed of multiple channels, supporting
interaction with numpy arrays and efficient memory/storage via lazy compression.

Supports the following np.dtypes as fill values:
    - np.float16
    - np.float32
    - np.uint8
    - np.int8
    - np.uint16
    - np.int16
    - np.uint32
    - np.int32

The channels are stored as compressed buffers allowing for efficient traversal and decompression.
        )doc")
            .def(
                py::init<
                    const py::object&,
                    std::vector<py::array>,
                    size_t,
                    size_t,
                    std::vector<std::string>,
                    std::optional<compressed::enums::codec>,
                    std::optional<uint8_t>,
                    std::optional<size_t>,
                    std::optional<size_t>,
                    compressed::enums::levels,
                    std::optional<bool>,
                    bool>(),
                py::arg("dtype"),
                py::arg("channels"),
                py::arg("width"),
                py::arg("height"),
                py::arg("channel_names") = std::vector<std::string>{},
                py::kw_only(),
                py::arg("codec") = py::none(),
                py::arg("level") = py::none(),
                py::arg("block_bytes") = py::none(),
                py::arg("chunk_bytes") = py::none(),
                py::arg("levels") = compressed::enums::levels::none,
                py::arg("cross_channel") = py::none(),
                py::arg("predict_layers") = false,
                R"doc(
Construct a compressed image from a list of numpy arrays, converting the arrays
into compressed_image.Channel instances. The compression settings can be controlled with 
the `codec`, `level`, `block_bytes`, `chunk_bytes` parameters.

:param dtype: The dtype of the image data.
:param channels: List of 2D numpy arrays representing image channels. These should have
                 the shape (height, width) storing the image data in scanline order.
:param width: Width of the image.
:param height: Height of the image.
:param channel_names: Optional list of channel names to assign.
:param codec: Compression codec, defaults to lz4 which is a good compromise 
                          between compression ratio and speed usually achieving between 5-10x
                          compression ratios.
:param level: Compression level (0-9, only used by cpu codecs). None (default) uses the
                          codec's tuned default, see `get_codec_defaults` (4 for zstd, 9 otherwise).
:param block_bytes: The block size used internally in the 3d containers. None (default) uses the codec's
                   tuned default (16-128KB), see `get_codec_defaults`. The blocks are not transparent
                   to the user of the API, the lowest level that can be accessed is `chunks`.
:param chunk_bytes: Chunk size used internally (next level after blocks). None (default) uses the codec's
                   tuned default (1-4MB for gpu codecs, 16MB for cpu codecs), see `get_codec_defaults`.

                   This value should be:
                   
                   - **Small enough** to allow efficient partial extraction (e.g., for region-of-interest).
                   - **Large enough** to saturate available cores when divided by `block_bytes`.
                   
                   These defaults are tuned for good performance on a wide range of systems.
:param levels: Downsampled levels to build while compressing, for fast reads with ``get_decompressed(scale=...)``.
                   ``Levels.sparse`` stores 4x, 16x, 64x ... (about 7% more bytes). The default is ``Levels.none``, see
                   also `build_levels`.
:param cross_channel: See `read`.
:param predict_layers: See `read`.
            )doc")
            .def_static(
                "read",
                &compressed_py::dynamic_image::read,
                py::arg("dtype"),
                py::arg("filepath"),
                py::kw_only(),
                py::arg("subimage") = 0,
                py::arg("channel_names") = py::none(),
                py::arg("channel_indices") = py::none(),
                py::arg("codec") = py::none(),
                py::arg("level") = py::none(),
                py::arg("block_bytes") = py::none(),
                py::arg("chunk_bytes") = py::none(),
                py::arg("levels") = compressed::enums::levels::none,
                py::arg("cross_channel") = py::none(),
                py::arg("predict_layers") = false,
                py::arg("postprocess") = py::none(),
                R"doc(
Reads the specified image from disk, converting into the passed dtype and compressing on the fly.
This method is much more memory efficient and faster than doing this step yourself (reading
and then passing read data to compressed_image.Image) as it reads in chunks and compressed on
the fly.

If multiple subimages are to be read it is recommended to split this into several compressed_image.Image for the
above mentioned reasons.

This method automatically populates the metadata that can be accessed through `self.metadata`
with the image metadata.

:param dtype: The data type to read as, this doesn't have to correspond to the data type of the
              image as we will convert to the data on read. If you wish to find out the data type
              of an image without having to read it you can use the Image.dtype_from_file method.
:param filepath: The path to the image file, this must be in a format supported by OpenImageIO.
:param subimage: The subimage within the image to read. Only relevant for a couple of formats such
                 as tiff or exr. If you need to find out how to read the subimage information from
                 an image please refer to the docs for OpenImageIO.
:param channel_names: The names of the channels to read, in any order (the image keeps the file's order). None
                      (default) reads every channel. Exclusive with `channel_indices`.
:param channel_indices: The indices of the channels to read. Exclusive with `channel_names`.
:param codec: Compression codec, defaults to lz4 which is a good compromise
                          between compression ratio and speed usually achieving between 5-10x
                          compression ratios.
:param level: Compression level (0-9, only used by cpu codecs). None (default) uses the
                          codec's tuned default, see `get_codec_defaults` (4 for zstd, 9 otherwise).
:param block_bytes: The block size used internally in the 3d containers. None (default) uses the codec's
                   tuned default (16-128KB), see `get_codec_defaults`. The blocks are not transparent
                   to the user of the API, the lowest level that can be accessed is `chunks`.
:param chunk_bytes: Chunk size used internally (next level after blocks). None (default) uses the codec's
                   tuned default (1-4MB for gpu codecs, 16MB for cpu codecs), see `get_codec_defaults`.

                   This value should be:

                   - **Small enough** to allow efficient partial extraction (e.g., for region-of-interest).
                   - **Large enough** to saturate available cores when divided by `block_bytes`.

                   These defaults are tuned for good performance on a wide range of systems.
:param levels: Downsampled levels to build while compressing, for fast reads with ``get_decompressed(scale=...)``.
                   ``Levels.sparse`` stores 4x, 16x, 64x ... (about 7% more bytes). The default is ``Levels.none``, see
                   also `build_levels`.
:param cross_channel: Predict the R, G, B (or X, Y, Z) channels of a layer from each other where that compresses
                      better, chosen per chunk. Decompressing such a channel on its own also decompresses the channels it
                      is predicted from. For cpu codecs this only applies to untiled images from host memory or files.
                      None (default) enables this for all codecs except cascaded_gpu.
:param predict_layers: Also predict the R, G, B channels of every other layer (render pass) from those of the beauty
                       where that compresses better, chosen per chunk. Decompressing such a channel on its own also
                       decompresses its beauty channel. This needs a gpu codec and cross_channel, and chunks that are
                       modified later do not use it. The default is False.
:param postprocess: A function that modifies the pixels before they are compressed, e.g. to convert their colors. It is
                    called with the index of the channel in the file and a 1D array of whole scanlines of that channel.
                    It is called multiple times for each channel, with different scanlines each time.

                    The array has to be modified in place (e.g. ``pixels *= 2``) and is only valid during the call. Use
                    ``pixels.copy()`` to keep it.

                    The function runs on worker threads, and can be called from two of them at the same time. Exceptions
                    it raises are passed on by this method.
            )doc")

            .def_static(
                "read_from_memory",
                &compressed_py::dynamic_image::read_from_memory,
                py::arg("dtype"),
                py::arg("data"),
                py::arg("format"),
                py::kw_only(),
                py::arg("subimage") = 0,
                py::arg("channel_names") = py::none(),
                py::arg("channel_indices") = py::none(),
                py::arg("codec") = py::none(),
                py::arg("level") = py::none(),
                py::arg("block_bytes") = py::none(),
                py::arg("chunk_bytes") = py::none(),
                py::arg("levels") = compressed::enums::levels::none,
                py::arg("cross_channel") = py::none(),
                py::arg("predict_layers") = false,
                py::arg("postprocess") = py::none(),
                R"doc(
Read an image from an in-memory encoded image buffer (e.g. the bytes of an .exr/.png file), decoding
it via OpenImageIO without touching the filesystem. This is the in-memory counterpart to `read`.

:param dtype: The data type to read as (the pixel data is converted to this on read).
:param data: The encoded image bytes.
:param format: Format/extension hint used to pick the OpenImageIO reader, e.g. "exr" or "png".
:param subimage: The subimage within the image to read.
:param channel_names: The names of the channels to read. None (default) reads every channel of the subimage.
:param channel_indices: The indices of the channels to read. Exclusive with `channel_names`.
:param codec: Compression codec (default: lz4).
:param level: Compression level (default: None, the codec's tuned default).
:param block_bytes: Block size for compression (the codec's tuned default if None).
:param chunk_bytes: Chunk size for compression (the codec's tuned default if None).
:param levels: Downsampled levels to build while compressing, see `read`.
:param cross_channel: See `read`.
:param predict_layers: See `read`.
:param postprocess: A function that modifies the pixels before they are compressed, see `read`.
:returns: The decoded, compressed image.
            )doc")

            .def_static(
                "dtype_from_file",
                &compressed_py::dynamic_image::dtype_from_file,
                py::arg("filepath"),
                R"doc(
Extract the dtype from a given image file without having to read the whole image. This is the
recommended method for extracting the files' dtype from an image.

:returns: The dtype of the image at the given filepath.
            )doc")

            .def_static(
                "dtypes_from_file",
                &compressed_py::dynamic_image::dtypes_from_file,
                py::arg("filepath"),
                R"doc(
Extract all the dtypes from a given image file without having to read the whole image. This is the 
recommended method for extracting the files' dtype from an image. This will either extract a list of all dtypes
of the image with each entry corresponding to a channel or a list of a single value with the dtype for
the whole image if the image does not have per-channel dtypes.

So in an image with these channels

["R", "G", "B", "A", "Z"]

it might be like this:

[np.float16, np.float16, np.float16, np.float16, np.float32]

:returns: The dtypes of the image at the given filepath.
            )doc")

            .def(
                "add_channel",
                py::overload_cast<
                    py::array,
                    size_t,
                    size_t,
                    std::optional<std::string>,
                    std::optional<compressed::enums::codec>,
                    std::optional<uint8_t>,
                    std::optional<size_t>,
                    std::optional<size_t>>(&compressed_py::dynamic_image::add_channel),
                py::arg("data"),
                py::arg("width"),
                py::arg("height"),
                py::arg("name") = std::nullopt,
                py::kw_only(),
                py::arg("codec") = py::none(),
                py::arg("level") = py::none(),
                py::arg("block_bytes") = py::none(),
                py::arg("chunk_bytes") = py::none(),
                R"doc(
Add a channel to the image from the given uncompressed data. Compresses it and stores it in `self.channels`.

:param data: The image data to add as the channel, this needs to both have the same dtype as `self.dtype`
             as well as having to have the shape of `(height, width)`.
:param width: The width of the channel, must be the same as the rest of the image.
:param height: The height of the channel, must be the same as the rest of the image.
:param codec: Compression codec, defaults to lz4 which is a good compromise 
                          between compression ratio and speed usually achieving between 5-10x
                          compression ratios.
:param level: Compression level (0-9, only used by cpu codecs). None (default) uses the
                          codec's tuned default, see `get_codec_defaults` (4 for zstd, 9 otherwise).
:param block_bytes: The block size used internally. None (default) uses the image's block size (the codec's
                   tuned default if the image has no channels yet).
:param chunk_bytes: Chunk size used internally. None (default) uses the image's chunk size (the codec's tuned
                   default if the image has no channels yet). All channels of an image must share one chunk size.
            )doc")

            .def(
                "add_channel",
                py::overload_cast<std::shared_ptr<compressed_py::dynamic_channel>, std::optional<std::string>>(
                    &compressed_py::dynamic_image::add_channel),
                py::arg("channel"),
                py::arg("name") = std::nullopt,
                R"doc(
Add an existing compressed_image.Channel to the image. A cheap copy of the channel is stored (only
the compressed bytes are copied), so the source channel remains valid and independent.

The channel's dtype must match the image's dtype, and its dimensions must match the rest of the image.
Together with `extract_channel` this is the recommended way to move a channel from one image to another:

.. code-block:: python

    dst.add_channel(src.extract_channel("R"), name="R")   # move R from src to dst
    dst.add_channel(src.channel("G").copy(), name="G")     # copy G, leaving src intact

:param channel: The channel to add. Must match the image dtype and dimensions.
:param name: Optional name for the channel.
            )doc")

            .def(
                "remove_channel",
                &compressed_py::dynamic_image::remove_channel,
                py::arg("name_or_index"),
                R"doc(
Remove the channel by name or index.
            )doc")

            .def(
                "__getitem__",
                [](std::shared_ptr<compressed_py::dynamic_image>& self, std::variant<std::string, size_t> key)
                {
                    if (std::holds_alternative<size_t>(key))
                    {
                        return self->channel(std::get<size_t>(key));
                    }
                    return self->channel(std::get<std::string>(key));
                },
                py::arg("key"),
                R"doc(
Retrieve a channel by name or index.

:raises KeyError: for an unknown channel name.
:raises IndexError: for an index out of range.
            )doc")

            .def(
                "__contains__",
                [](const std::shared_ptr<compressed_py::dynamic_image>& self, const std::string& name)
                {
                    const auto names = self->channel_names();
                    return std::ranges::find(names, name) != names.end();
                },
                py::arg("name"),
                R"doc(
Whether the image has a channel of this name.
            )doc")

            .def("__len__", [](std::shared_ptr<compressed_py::dynamic_image>& self) { return self->num_channels(); })

            .def(
                "channel",
                py::overload_cast<size_t>(&compressed_py::dynamic_image::channel),
                py::arg("index"),
                R"doc(
Retrieve a channel by its logical index

:param index: The index of the channel, must be valid

:returns: The channel, this may be modified in-place and will be updated on the containing image.
            )doc")

            .def(
                "channel",
                py::overload_cast<const std::string_view>(&compressed_py::dynamic_image::channel),
                py::arg("name"),
                R"doc(
Retrieve a channel by its name

:param name: The name of the channel, must be valid

:returns: The channel, this may be modified in-place and will be updated on the containing image.
            )doc")

            .def(
                "compressed_bytes",
                &compressed_py::dynamic_image::compressed_bytes,
                R"doc(
The compressed size of all channels in bytes. Chunks that share their compressed bytes (identical channels) count
once, so this can be less than the sum over the channels.
            )doc")

            .def(
                "channels",
                py::overload_cast<>(&compressed_py::dynamic_image::channels),
                R"doc(
Retrieve a reference to all the channels of the image, the compressed_image.Channel instances may be modified
directly but modifying the list will not update the channels of the image. To add or remove a channel please call
`add_channel` or `remove_channel`.
            )doc")

            .def(
                "channels",
                py::overload_cast<std::vector<size_t>>(&compressed_py::dynamic_image::channels),
                py::arg("indices"),
                R"doc(
Retrieve a subset of channels by their logical indices, returned in the requested order. The indices must all be
valid or an IndexError is raised.

:param indices: The indices of the channels to retrieve.
:returns: The requested channels. These alias the image and may be modified in-place.
            )doc")

            .def(
                "channels",
                py::overload_cast<std::vector<std::string>>(&compressed_py::dynamic_image::channels),
                py::arg("names"),
                R"doc(
Retrieve a subset of channels by their names, returned in the requested order. The names must all be valid or a
KeyError is raised.

:param names: The names of the channels to retrieve.
:returns: The requested channels. These alias the image and may be modified in-place.
            )doc")

            .def(
                "extract_channel",
                &compressed_py::dynamic_image::extract_channel,
                py::arg("name_or_index"),
                R"doc(
Remove a channel from the image and return it as a standalone compressed_image.Channel. Unlike `remove_channel`,
which discards the channel, this hands ownership of the (still compressed) channel back to the caller.

:param name_or_index: The name or index of the channel to extract. Must be valid.
:returns: The extracted channel, detached from the image.
            )doc")

            .def(
                "get_decompressed",
                &compressed_py::dynamic_image::get_decompressed,
                py::kw_only(),
                py::arg("region") = py::none(),
                py::arg("channels") = py::none(),
                py::arg("scale") = 1,
                R"doc(
Retrieve all the channels, or a region of them, as a list of 2D ``(height, width)`` numpy.ndarrays. These are
guaranteed to be in the same order as the underlying channels so it is safe to access these by their logical index.

:param region: The region ``(x, y, width, height)`` in pixels. Only the chunks it overlaps are decompressed. None
    (default) decompresses everything.
:param channels: Logical channel indices to decompress, in the order to return them. None (default) decompresses every
    channel.
:param scale: The power of two to downsample the region by. Each array is ``ceil((x + width) / scale) - x // scale``
    wide, and the height is computed in the same way. The closest stored level is downsampled further if needed (see
    `build_levels`), using the top-left pixel for IDs, cryptomatte ranks and depth and the mean for everything else.
:raises IndexError: if the region exceeds the image.
:raises ValueError: if scale is not a power of two.
            )doc")

            .def(
                "build_levels",
                &compressed_py::dynamic_image::build_levels,
                py::arg("mode") = compressed::enums::levels::sparse,
                R"doc(
Store downsampled levels of every channel for fast reads with ``get_decompressed(scale=...)``. This is either
``Levels.sparse`` (4x, 16x, 64x ...) or ``Levels.full`` (every power of two), until the smallest one fits into 256 pixels.

This decompresses the whole image. Passing ``levels=`` when reading or constructing an image is faster.
            )doc")

            .def_property_readonly(
                "level_scales",
                &compressed_py::dynamic_image::level_scales,
                R"doc(The scales of the stored levels, ascending (e.g. ``[4, 16, 64]``). Empty without levels.)doc")

            .def_static(
                "from_cuda",
                &compressed_py::dynamic_image::from_cuda,
                py::arg("arrays"),
                py::arg("channel_names") = std::vector<std::string>{},
                py::kw_only(),
                py::arg("codec") = py::none(),
                py::arg("level") = py::none(),
                py::arg("block_bytes") = py::none(),
                py::arg("chunk_bytes") = py::none(),
                py::arg("cross_channel") = py::none(),
                py::arg("predict_layers") = false,
                R"doc(
Construct an image by compressing channels straight from GPU memory. Each channel is a 2D ``(height, width)`` CuPy
array, PyTorch cuda tensor or other ``__cuda_array_interface__`` object, all with the same dtype and shape. With a gpu
codec the data never leaves the device.

:param arrays: The CUDA arrays, one per channel.
:param channel_names: Optional names, one per channel.
:param codec: The codec, a gpu codec by default.
:param cross_channel: See `read`.
:param predict_layers: See `read`.
:return: The compressed image.
            )doc")

            .def(
                "decompress_into",
                &compressed_py::dynamic_image::decompress_into,
                py::arg("outs"),
                py::kw_only(),
                py::arg("region") = py::none(),
                R"doc(
Decompress every channel into preallocated arrays, one per channel, each with the image's dtype and
``width * height`` elements. These are either all C-contiguous and writeable numpy arrays or all CUDA arrays, such as
CuPy arrays, PyTorch cuda tensors or other ``__cuda_array_interface__`` objects. Data that is compressed with a gpu
codec is not copied to the host for CUDA arrays.

Reusing the same numpy arrays across calls is the fastest way to decompress to host memory. The GIL is released
while decompressing.

If all CUDA arrays have the same stream the call is asynchronous on it. Otherwise it returns once every array is
ready.

:param outs: The arrays to write into, one per channel.
:param region: The region ``(x, y, width, height)`` to decompress of every channel. None (default) decompresses the
    whole image.
:raises IndexError: if the region exceeds the image.
            )doc")

            .def(
                "channel_index",
                &compressed_py::dynamic_image::channel_index,
                py::arg("channelname"),
                R"doc(
Return the index of a channel by its name, raising a KeyError if the name is not valid.
            )doc")

            .def(
                "write",
                &compressed_py::dynamic_image::write,
                py::arg("filepath"),
                R"doc(
Write the image to disk via OpenImageIO. The output format is inferred from the file extension
(e.g. ".exr", ".tif", ".png").

All channels are decompressed, interleaved and written in a single pass, so peak memory use is
roughly the size of the full uncompressed image. Channel names (if set) and simple scalar metadata
(str / int / float entries of `metadata`) are written to the file. Array-valued metadata is
not currently written back.

:param filepath: The destination path (str or os.PathLike). Its extension selects the output format.
            )doc")

            .def(
                "print_statistics",
                &compressed_py::dynamic_image::print_statistics,
                R"doc(
Prints some general image statistics such as compression ratio, channel names, bytesize etc.

Example output:

    Statistics for image buffer:
    Width:             1024
    Height:            768
    Channels:          3
    Channelnames:      [R, G, B]
    --------------
    Compressed Size:   123456 bytes
    Uncompressed Size: 3145728 bytes
    Compression ratio: 25.5x
    Num Chunks:        512
    Metadata:
    {
    "author": "User",
    "timestamp": "2024-03-15"
    }
            )doc")

            .def(
                "compression_ratio",
                &compressed_py::dynamic_image::compression_ratio,
                R"doc(
:return: The compression ratio of the data.
            )doc")

            .def_property_readonly(
                "shape",
                &compressed_py::dynamic_image::shape,
                R"doc(
:return: Image shape in format (nchannels, height, width)
            )doc")

            .def_property_readonly(
                "width",
                &compressed_py::dynamic_image::width,
                R"doc(
:return: The image width. All channels in the image are guaranteed to be of this width.
            )doc")

            .def_property_readonly(
                "height",
                &compressed_py::dynamic_image::height,
                R"doc(
:return: The image height. All channels in the image are guaranteed to be of this height.
            )doc")

            .def_property_readonly(
                "num_channels",
                &compressed_py::dynamic_image::num_channels,
                R"doc(
:return: Number of channels. Equivalent to calling len(image)
            )doc")

            .def(
                "get_channel_names",
                py::overload_cast<>(&compressed_py::dynamic_image::channel_names, py::const_),
                R"doc(
Retrieve the channel names, these aren't guaranteed to be populated if e.g. the image doesn't have any channel names
assigned to them on creation. This is always guaranteed however to be either empty or the size of self.num_channels
            )doc")
            .def(
                "set_channel_names",
                py::overload_cast<std::vector<std::string>>(&compressed_py::dynamic_image::channel_names),
                R"doc(
Set the channel names, the names of these may be whatever you wish them to be, the only restriction is that the length of this
list must be == len(channel).
            )doc")

            .def(
                "update_nthreads",
                &compressed_py::dynamic_image::update_nthreads,
                py::arg("nthreads"),
                R"doc(
Update the number of threads blosc2 uses for compression/decompression of every channel (cpu codecs only). The
default is half the hardware threads. This does not limit the number of threads for the rest of the compressed_image
library.

:param nthreads: Number of threads to use.
            )doc")

            .def(
                "block_bytes",
                &compressed_py::dynamic_image::block_bytes,
                R"doc(
Get the block size used for compression, this is the same across all channels.
            )doc")
            .def(
                "chunk_bytes",
                &compressed_py::dynamic_image::chunk_bytes,
                R"doc(
Get the chunk size used for compression, this is the same across all channels.
            )doc")
            .def_property(
                "metadata",
                &compressed_py::dynamic_image::metadata,
                &compressed_py::dynamic_image::set_metadata,
                R"doc(
The metadata of the image as a dict that you can modify in place. An image that was read from a file starts out with the
metadata of that file. It is entirely up to you what you store in here, for example the color space of the image:

.. code-block:: python

    image.metadata["my_color_space"] = "linear"

The values have to be a str, int, float, bool or None, or a list or dict of these. They are only checked once the metadata
is used, so `write()`, `build_levels()`, `print_statistics()` and `get_metadata()` raise a TypeError for anything else.
Assigning a new dict to this copies it and checks it immediately.
            )doc")
            .def("set_metadata", &compressed_py::dynamic_image::set_metadata, py::arg("metadata"), R"doc(
Set the metadata on the image, this may be any arbitrary dict and it is entirely up to you to manage this metadata/interpret it.
This may for example encode color space information. The same as assigning to `metadata`.

:param metadata: The metadata to set on the image.
:raises TypeError: if a value can not be stored as json.
            )doc")
            .def("get_metadata", &compressed_py::dynamic_image::get_metadata, R"doc(
Retrieve a copy of the metadata stored on the image. Use `metadata` instead if you want to modify it in place.
            )doc")

            .def_property_readonly("dtype", &compressed_py::dynamic_image::dtype, R"doc(
:return: The numpy dtype of the image data. All channels of the image share this dtype.
            )doc")

            .def(
                "__iter__",
                [](const std::shared_ptr<compressed_py::dynamic_image>& self)
                {
                    // The channels keep the image alive. py::keep_alive does not support list iterators.
                    return py::iter(py::cast(self->channels()));
                },
                R"doc(
Iterate over the channels of the image in logical order, yielding compressed_image.Channel instances.
            )doc")

            .def(
                "__repr__",
                [](const std::shared_ptr<compressed_py::dynamic_image>& self)
                {
                    return std::format(
                        "<compressed_image.Image dtype={} channels={} height={} width={}>",
                        py::str(self->dtype()).cast<std::string>(),
                        self->num_channels(),
                        self->height(),
                        self->width());
                });
    }

} // namespace compressed_py
