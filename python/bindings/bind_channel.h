#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "wrappers/dynamic_channel.h"

namespace py = pybind11;


namespace compressed_py
{

    /// \brief Bind the `Channel` class.
    inline void bind_compressed_channel(py::module_& m)
    {
        py::class_<compressed_py::chunk_iterator, std::shared_ptr<compressed_py::chunk_iterator>>(
            m,
            "_ChunkIterator",
            "The iterator that `Channel.iter_chunks` returns.")
            .def("__iter__", [](const py::object& self) { return self; })
            .def("__next__", &compressed_py::chunk_iterator::next)
            .def("__enter__", [](const py::object& self) { return self; })
            .def("__exit__", [](compressed_py::chunk_iterator& self, const py::args&) { self.close(); })
            .def("close", &compressed_py::chunk_iterator::close, "Store the current chunk and end the iteration.");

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
should be 1/2-dimensional with its overall size matching width * height. 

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
:param level: Compression level (the codec's tuned default if None).
:param block_bytes: Block size for compression (the codec's tuned default if None).
:param chunk_bytes: Chunk size for compression (the codec's tuned default if None).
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
:param level: Compression level (the codec's tuned default if None).
:param block_bytes: Block size for compression (the codec's tuned default if None).
:param chunk_bytes: Chunk size for compression (the codec's tuned default if None).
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

This only copies the compressed bytes. Use it to duplicate a channel or to add it to another image with
`Image.add_channel`.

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
:return: ``(tile_width, tile_height)`` if the chunks are tiles, or None if they are consecutive scanlines. The gpu codecs
    use tiles for wide images, where a chunk would hold fewer than 64 scanlines. Chunk ``i`` is the tile in column
    ``i % ceil(width / tile_width)`` and row ``i // ceil(width / tile_width)``. Tiles at the right and bottom edges
    are padded, which only `get_chunk` returns.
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

This overload allows you to reuse a buffer rather than having to keep setting up a new one, to use it you should do 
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
                "iter_chunks",
                &compressed_py::dynamic_channel::iter_chunks,
                py::kw_only(),
                py::arg("writable") = false,
                R"doc(
Iterate over the decompressed chunks of the channel as 1D numpy arrays. This is faster than calling `get_chunk` and
`set_chunk` for each of them, as the next chunks are decompressed in the background.

.. code-block:: python

    for chunk in channel.iter_chunks(writable=True):
        chunk *= 2

If ``writable`` is true, each chunk is compressed again once the loop moves on to the next one or ends. The chunks have
to be modified in place, ``chunk = chunk * 2`` does not change the channel. All of them are compressed again whether
they were modified or not.

An array stays valid if you keep it after its iteration, but it becomes read-only as changes would not be stored anymore.

If you keep the iterator in a variable and stop before the last chunk, call its ``close()`` method or use it in a
``with`` statement to store the current chunk.

:param writable: Whether to store the changes to the chunks. The arrays are read-only if this is false (default).
:return: An iterator over the chunks.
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

The array must be C-contiguous and either 2D ``(height, width)``, or 1D together with ``width`` and ``height``. If the
array has a stream (as with PyTorch and CuPy), it is read after the work that is already enqueued on that stream.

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
Decompress the channel, or a region of it, into a preallocated array with the channel's dtype and
``width * height`` elements. This is either a C-contiguous and writeable numpy array or a CUDA array, such as a CuPy
array, a PyTorch cuda tensor or any ``__cuda_array_interface__`` object. Data that is compressed with a gpu codec is
not copied to the host for CUDA arrays.

Reusing the same numpy array across calls is the fastest way to decompress to host memory. The GIL is released
while decompressing. If a CUDA array has a stream (as with PyTorch and CuPy) the call is asynchronous on that stream,
and later work on it sees the result. Otherwise the call returns once ``out`` is ready.

:param out: The numpy or CUDA array to write into.
:param region: The region ``(x, y, width, height)`` to decompress. None (default) decompresses the whole channel.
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
