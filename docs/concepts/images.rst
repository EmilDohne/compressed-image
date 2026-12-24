..
  Copyright Contributors to the compressed-image project.

.. _working_with_images:

working with images
####################

The ``compressed::image<T>`` (or ``compressed.Image`` in python) holds the channels of an image together with their
names and any metadata. This page goes over how to read and write one, and how to change which channels it has. For
modifying the pixels themselves see :ref:`working_with_channels`.

Reading a file
***************

The ``read`` function supports all of the formats `OpenImageIO
<https://github.com/AcademySoftwareFoundation/OpenImageIO>`_ does. It reads the file in smaller parts and compresses
each of them right away, which is both faster and needs a lot less memory than reading the whole image and compressing
it afterwards. For details visit the :ref:`benchmarks` section.

By default all channels are read. You can also choose the channels yourself, as well as the subimage if the file has
more than one:

.. tab:: c++

    .. code-block:: cpp

        auto image = compressed::image<float>::read(
            "render.exr",
            {.subimage = 0, .channel_names = {"R", "G", "B", "A"}},
            {.codec = compressed::enums::codec::zstd}
        );

    What to read and how to compress it are two separate structs, see :cpp:struct:`compressed::read_options` and
    :cpp:struct:`compressed::params`.

.. tab:: python

    .. code-block:: python

        image = compressed.Image.read(
            np.float32,
            "render.exr",
            subimage=0,
            channel_names=["R", "G", "B", "A"],
            codec=compressed.Codec.zstd,
        )

For all of the compression settings see :ref:`compression_options`.

Choosing the type
==================

The pixels are converted to the type you ask for, which doesn't have to be the one that is used by the file. If you want
to keep the type of the file you have to look it up first:

.. tab:: c++

    The type is a template parameter, so it has to be known when compiling. If you want to support multiple types you
    have to check the format of the file with OpenImageIO, and call ``read`` with the matching type.

.. tab:: python

    .. code-block:: python

        image = compressed.Image.read(compressed.Image.dtype_from_file("render.exr"), "render.exr")

Reading from memory
====================

If you already have the content of a file in memory, for example because you downloaded it, you can use
``read_from_memory``. As there is no file name you have to pass the format:

.. tab:: c++

    .. code-block:: cpp

        std::vector<std::byte> content = ...;
        auto image = compressed::image<float>::read_from_memory(content, "exr");

.. tab:: python

    .. code-block:: python

        with open("render.exr", "rb") as file:
            content = file.read()

        image = compressed.Image.read_from_memory(np.float32, content, "exr")

.. _image_postprocesses:

Modifying the pixels while reading
***********************************

Often times it is helpful to modify the image directly on read, for example for color space conversions or to calculate
statistics such as the average. You can do this by passing a ``postprocess``, which is called with the pixels before
they are compressed. This is very efficient, as you don't have to decompress and compress the image again at a later
point.

.. tab:: c++

    .. code-block:: cpp

        // Add 1 to the pixels of the first three channels.
        auto postprocess = [](size_t channel_idx, std::span<float> pixels)
        {
            if (channel_idx > 2)
            {
                return;
            }

            std::for_each(std::execution::par_unseq, pixels.begin(), pixels.end(), [](float& value)
            {
                value += 1.0f;
            });
        };

        auto image = compressed::image<float>::read("render.exr", {.postprocess = postprocess});

.. tab:: python

    .. code-block:: python

        # Add 1 to the pixels of the first three channels.
        def postprocess(channel_idx, pixels):
            if channel_idx > 2:
                return
            pixels += 1

        image = compressed.Image.read(np.float32, "render.exr", postprocess=postprocess)

    ``pixels`` is a flat numpy array that you have to modify in place. ``pixels += 1`` or ``pixels[:] = pixels + 1`` do
    this, while ``pixels = pixels + 1`` only creates a new array and leaves the image as it is.

    The array is only valid during the call, so use ``pixels.copy()`` if you want to keep it. Try to use numpy functions
    instead of looping over the pixels, as a loop in python makes reading the image a lot slower.

It receives the index of the channel in the file, and a number of whole scanlines of that channel. As the image is read
in parts it is called multiple times for each channel, with different scanlines each time.

.. warning::

    The postprocess runs on worker threads and can be called from two of them at the same time, so it has to be
    thread-safe.

Metadata and color spaces
**************************

The metadata of a file is read together with the image, and you can access and modify it at any time:

.. tab:: c++

    .. code-block:: cpp

        auto& metadata = image.metadata();
        metadata["my_color_space"] = "linear";

        // Only read the metadata of a file, without its pixels.
        auto file_metadata = compressed::image<float>::read_oiio_metadata("render.exr");

.. tab:: python

    .. code-block:: python

        image.metadata["my_color_space"] = "linear"

    This is a regular ``dict``, but it can only hold values that can be stored as json. Numbers from numpy have to be
    converted first, for example with ``float(value)``. Otherwise you get a ``TypeError`` once you write the image.

The library itself has no notion of color spaces or color management, and doesn't do anything with the metadata. This is
by design, as it is meant to be a wrapper around a compressed buffer and not a full on image processing library. If you
want to keep track of the color space the metadata is a good place for it.

If you want to convert the color space of an image, it is best to do this while reading it as shown in
:ref:`image_postprocesses`.

Adding and removing channels
*****************************

.. tab:: c++

    .. code-block:: cpp

        // Add a channel where all pixels are 1. It has to be split up in the same way as the others.
        image.add_channel(
            compressed::channel<float>::full(
                image.width(),
                image.height(),
                1.0f,
                {.block_bytes = image.block_bytes(), .chunk_bytes = image.chunk_bytes()}
            ),
            "mask"
        );

        // Remove a channel, or take it out of the image to use it on its own.
        image.remove_channel("B");
        compressed::channel<float> green = image.extract_channel("G");

.. tab:: python

    .. code-block:: python

        # Add a channel from an array.
        mask = np.ones((image.height, image.width), np.float32)
        image.add_channel(mask, image.width, image.height, "mask")

        # Remove a channel, or take it out of the image to use it on its own.
        image.remove_channel("B")
        green = image.extract_channel("G")

All channels of an image need to have the same size and the same type. They also have to use the same chunk and block
size (see :ref:`in_mem_compression`), but can use different codecs.

Writing a file
***************

The format is chosen by the extension of the file. The names of the channels are written as well, and so is any metadata
that is a string, integer or float.

.. tab:: c++

    .. code-block:: cpp

        image.write("result.exr");

.. tab:: python

    .. code-block:: python

        image.write("result.exr")

Just like when reading, only a small part of the image is decompressed at a time.
