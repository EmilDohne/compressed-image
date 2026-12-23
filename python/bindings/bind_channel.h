#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "wrappers/dynamic_channel.h"

namespace py = pybind11;


namespace compressed_py
{

    void bind_compressed_channel(py::module_& m)
    {
        py::class_<compressed_py::dynamic_channel, std::shared_ptr<compressed_py::dynamic_channel>>(
            m,
            "Channel",
            R"doc(
A dynamically-typed compressed image channel with support for lazy-storage.

Provides compressed image data with access to shape, compression settings,
and conversion to/from numpy arrays.
    
Supports the following np.dtypes as fill values:
    - np.float16
    - np.float32
    - np.uint8
    - np.int8
    - np.uint16
    - np.int16
    - np.uint32
    - np.int32

The data is stored as compressed chunks rather than as one large compressed array allowing
for decompression/recompression of only parts of the data allowing for very memory-efficient 
operations.
        )doc")
            .def(
                py::init<
                    py::array,
                    size_t,
                    size_t,
                    std::optional<compressed::enums::codec>,
                    std::optional<uint8_t>,
                    std::optional<size_t>,
                    std::optional<size_t>>(),
                py::arg("data"),
                py::arg("width"),
                py::arg("height"),
                py::kw_only(),
                py::arg("codec") = py::none(),
                py::arg("level") = py::none(),
                py::arg("block_bytes") = py::none(),
                py::arg("chunk_bytes") = py::none(),
                R"doc(
Initialize a compressed channel from a numpy array with the given compression settings. This numpy array
should be 1/2-dimensional with it's overall size matching width * height. 

Typically you do not need to modify any of the defaults for `codec`, `level`, `block_bytes` and `chunk_bytes`

:param data: The input numpy array, must be 1- or 2-dimensional.
:param width: Width of the channel.
:param height: Height of the channel.
:param codec: Compression codec to use (default: lz4).
:param level: Compression level (default: None, the codec's tuned default).
:param block_bytes: Block size for compression (default: None, the codec's tuned default).
:param chunk_bytes: Chunk size for compression (default: None, the codec's tuned default).
            )doc")
            .def_static(
                "full",
                &compressed_py::dynamic_channel::full,
                py::arg("dtype"),
                py::arg("width"),
                py::arg("height"),
                py::arg("fill_value"),
                py::kw_only(),
                py::arg("codec") = py::none(),
                py::arg("level") = py::none(),
                py::arg("block_bytes") = py::none(),
                py::arg("chunk_bytes") = py::none(),
                R"doc(
Create a new lazy-channel initialized with the fill value. This is very efficient
as it only stores a single value per-chunk only storing compressed data for it if explicitly
done so via `set_chunk`

:param dtype: numpy dtype for the data.
:param width: Image width.
:param height: Image height.
:param fill_value: The fill value for the data, may be a float or an integer
:param codec: Compression codec.
:param level: Compression level (None: the codec's tuned default).
:param block_bytes: Block size for compression (None: the codec's tuned default).
:param chunk_bytes: Chunk size for compression (None: the codec's tuned default).
:return: A new compressed_image.Channel.
            )doc")
            .def_static(
                "zeros",
                &compressed_py::dynamic_channel::zeros,
                py::arg("dtype"),
                py::arg("width"),
                py::arg("height"),
                py::kw_only(),
                py::arg("codec") = py::none(),
                py::arg("level") = py::none(),
                py::arg("block_bytes") = py::none(),
                py::arg("chunk_bytes") = py::none(),
                R"doc(
Create a new channel filled with zeros. This is very efficient
as it only stores a single value per-chunk only storing compressed data for it if explicitly
done so via `set_chunk`

:param dtype: numpy dtype for the data.
:param width: Image width.
:param height: Image height.
:param codec: Compression codec.
:param level: Compression level (None: the codec's tuned default).
:param block_bytes: Block size for compression (None: the codec's tuned default).
:param chunk_bytes: Chunk size for compression (None: the codec's tuned default).
:return: A new `compressed_image.Channel`.
            )doc")
            .def_static(
                "full_like",
                &compressed_py::dynamic_channel::full_like,
                py::arg("other"),
                py::arg("fill_value"),
                R"doc(
Create a new channel with the same shape and dtype as another, filled to `fill_value`.

:param other: Another `compressed_image.Channel` to mimic.
:param fill_value: The fill value for the data, may be a float or an integer
:return: A new `compressed_image.Channel`.
            )doc")
            .def_static(
                "zeros_like",
                &compressed_py::dynamic_channel::zeros_like,
                py::arg("other"),
                R"doc(
Create a new channel with the same shape and dtype as another, filled with zeros.

:param other: Another `compressed_image.Channel` to mimic.
:return: A new `compressed_image.Channel`.
            )doc")
            .def(
                "copy",
                &compressed_py::dynamic_channel::copy,
                R"doc(
Return an independent, cheap deep copy of this channel.

Only the already-compressed bytes are copied (no decompression/recompression), so this is about as
cheap as copying the compressed data. The returned channel shares no state with this one, which makes
it the primitive for duplicating a channel or adding it to another image via `Image.add_channel`.

:return: A new, independent `compressed_image.Channel`.
            )doc")
            .def_property_readonly("dtype", &compressed_py::dynamic_channel::dtype, R"doc(
:return: The numpy dtype of the underlying data.
            )doc")
            .def_property_readonly(
                "shape",
                &compressed_py::dynamic_channel::shape,
                R"doc(
:return: Tuple of (height, width).
            )doc")
            .def_property_readonly("width", &compressed_py::dynamic_channel::width)
            .def_property_readonly("height", &compressed_py::dynamic_channel::height)
            .def(
                "compressed_bytes",
                &compressed_py::dynamic_channel::compressed_bytes,
                R"doc(
:return: Size of the compressed data in bytes.
            )doc")
            .def(
                "uncompressed_bytes",
                &compressed_py::dynamic_channel::uncompressed_bytes,
                R"doc(
:return: Size of the uncompressed data in bytes.
            )doc")
            .def(
                "num_chunks",
                &compressed_py::dynamic_channel::num_chunks,
                R"doc(
:return: Number of chunks in the compressed channel.
            )doc")
            .def_property_readonly(
                "tile",
                &compressed_py::dynamic_channel::tile,
                R"doc(
:return: ``(tile_width, tile_height)`` if the chunks are tiles, else None (runs of whole scanlines). The gpu codecs
    store wide images (whose 1 MB chunks would hold fewer than 64 scanlines) as tiles. Chunk ``i`` is then the tile in
    column ``i % ceil(width / tile_width)`` and row ``i // ceil(width / tile_width)``, row by row; tiles at the right
    and bottom edges are padded past the image (the padding is never returned by the other reads).
            )doc")
            .def(
                "block_bytes",
                &compressed_py::dynamic_channel::block_bytes,
                R"doc(
:return: Block size (bytes) used for compression.
            )doc")
            .def(
                "chunk_bytes",
                py::overload_cast<>(&compressed_py::dynamic_channel::chunk_bytes, py::const_),
                R"doc(
:return: Chunk size (bytes) used for compression.
            )doc")
            .def(
                "chunk_elems",
                py::overload_cast<>(&compressed_py::dynamic_channel::chunk_elems, py::const_),
                R"doc(
:return: Number of elements in a single chunk
            )doc")
            .def(
                "chunk_bytes",
                py::overload_cast<size_t>(&compressed_py::dynamic_channel::chunk_bytes, py::const_),
                py::arg("chunk_index"),
                R"doc(
:param chunk_index: Index of the chunk.
:return: Size of the specified chunk (bytes).
            )doc")
            .def(
                "chunk_elems",
                py::overload_cast<size_t>(&compressed_py::dynamic_channel::chunk_elems, py::const_),
                py::arg("chunk_index"),
                R"doc(
:param chunk_index: Index of the chunk.
:return: Number of elements in a single chunk
            )doc")
            .def(
                "get_chunk",
                py::overload_cast<size_t>(&compressed_py::dynamic_channel::get_chunk, py::const_),
                py::arg("chunk_index"),
                R"doc(
Get the decompressed data for a chunk. This represents a sub-part of the image which may be aligned to 
scanlines, but it doesn't have to be. To compute the starting coordinate of a chunk you should query

start_x = chunk_index * channel.chunk_elems() % channel.width()
start_y = chunk_index * channel.chunk_elems() // channel.width()

from there you can compute the full extents of the chunk.

:param chunk_index: Index of the chunk to decompress.
:return: 1D numpy array containing decompressed data.
            )doc")

            .def(
                "get_chunk",
                py::overload_cast<size_t, py::array&>(&compressed_py::dynamic_channel::get_chunk, py::const_),
                py::arg("chunk_index"),
                py::arg("array"),
                R"doc(
Get the decompressed data for a chunk. This represents a sub-part of the image which may be aligned to 
scanlines, but it doesn't have to be. To compute the starting coordinate of a chunk you should query

start_x = chunk_index * channel.chunk_elems() % channel.width()
start_y = chunk_index * channel.chunk_elems() // channel.width()

from there you can compute the full extents of the chunk.

This overload allows you to reuse a buffer rather than having to keep setting up a new one, to use it you should so 
something along the lines of the below code example. A channels chunks are guaranteed to be the same size for all chunks
except the last one, so we can reuse the same buffer again.

.. code-block:: python

    buffer = np.ndarray((channel.chunk_elems(),), dtype= channel.dtype)
    for i in range(channel.num_chunks() - 1):
        channel.get_chunk(i, buffer)
        # Modify chunk
        channel.set_chunk(i, buffer)

    final_buffer = channel.get_chunk(channel.num_chunks() -1)
    # Modify chunk
    channel.set_chunk(channel.num_chunks() -1, final_buffer)

:param chunk_index: Index of the chunk to decompress.
:param array: The 1D numpy array to extract the data to, must be exactly `chunk_elems(chunk_index)` in size.
:return: 1D numpy array containing decompressed data.
            )doc")
            .def(
                "set_chunk",
                &compressed_py::dynamic_channel::set_chunk,
                py::arg("chunk_index"),
                py::arg("array"),
                R"doc(
Replace a chunk's contents with a new array. This array must hold exactly `channel.chunk_elems(chunk_index)` elements.

:param chunk_index: Index of the chunk to update. Must be less than self.num_chunks
:param array: 1D numpy array to set onto the chunk.
            )doc")
            .def(
                "get_decompressed",
                &compressed_py::dynamic_channel::get_decompressed,
                py::kw_only(),
                py::arg("region") = py::none(),
                R"doc(
Decompress the channel, or a region of it, into a new 2D ``(height, width)`` numpy array.

Only the chunks a region overlaps are decompressed, so reading a small part of a large channel is cheap.

:param region: ``(x, y, width, height)`` in pixels, the columns ``[x, x + width)`` of the rows ``[y, y + height)``.
    None (default) decompresses the whole channel.
:return: The decompressed data as a 2D numpy array.
:raises IndexError: if the region exceeds the channel.
            )doc")
            .def_static(
                "from_cuda",
                &compressed_py::dynamic_channel::from_cuda,
                py::arg("array"),
                py::arg("width") = py::none(),
                py::arg("height") = py::none(),
                py::kw_only(),
                py::arg("codec") = py::none(),
                py::arg("level") = py::none(),
                py::arg("block_bytes") = py::none(),
                py::arg("chunk_bytes") = py::none(),
                R"doc(
Compress a channel straight from GPU memory, e.g. a CuPy array or a PyTorch cuda tensor (any object implementing
``__cuda_array_interface__``). With a gpu codec the data never leaves the device.

The array must be C-contiguous: 2D ``(height, width)``, or 1D together with ``width`` and ``height``. If the array
names a stream (as PyTorch and CuPy do), it is read only after the work already enqueued on that stream.

:param array: The CUDA array to compress. Its dtype becomes the channel's dtype.
:param width: Width in pixels, only needed for 1D arrays.
:param height: Height in pixels, only needed for 1D arrays.
:param codec: The codec, a gpu codec by default.
:return: The compressed channel.
            )doc")
            .def(
                "decompress_into",
                &compressed_py::dynamic_channel::decompress_into,
                py::arg("out"),
                py::kw_only(),
                py::arg("region") = py::none(),
                R"doc(
Decompress the channel into a preallocated array with the channel's dtype and ``width * height`` elements (or
``region``'s ``width * height``): a numpy array (C-contiguous, writeable) or a CUDA array (CuPy, PyTorch cuda tensor
or any ``__cuda_array_interface__`` object). Into a CUDA array, gpu-compressed data never touches the host.

Reusing the same numpy array across calls is the fastest way to decompress to host memory. The GIL is released
while decompressing. If a CUDA ``out`` names a stream (as PyTorch and CuPy do) the call is asynchronous on that
stream: later work on it sees the result. Otherwise the call returns once ``out`` is ready.

:param out: The numpy or CUDA array to write into.
:param region: ``(x, y, width, height)``: only decompress this region, written row by row. None (default): the whole
    channel.
:raises IndexError: if the region exceeds the channel.
            )doc")
            .def(
                "update_nthreads",
                &compressed_py::dynamic_channel::update_nthreads,
                py::arg("nthreads"),
                R"doc(
Update the number of threads used for compression/decompression as controlled by blosc2. This does not limit
the number of threads for the rest of the compressed_image library.

:param nthreads: Number of threads to use.
            )doc")
            .def(
                "codec",
                &compressed_py::dynamic_channel::codec,
                R"doc(
:return: The compression codec used.
            )doc")
            .def(
                "level",
                &compressed_py::dynamic_channel::level,
                R"doc(
:return: The compression level used.
            )doc")
            .def(
                "__repr__",
                [](const std::shared_ptr<compressed_py::dynamic_channel>& self)
                {
                    return std::format(
                        "<compressed_image.Channel dtype={} height={} width={} codec={}>",
                        py::str(self->dtype()).cast<std::string>(),
                        self->height(),
                        self->width(),
                        compressed::enums::to_string(self->codec()));
                });
    }

} // namespace compressed_py
