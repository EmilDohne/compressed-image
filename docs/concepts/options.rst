..
  Copyright Contributors to the compressed-image project.

.. _compression_options:

compressing and decompressing
##############################

Everything that creates a compressed image or channel takes the same options, whether it reads a file or is given the
pixels. In C++ these are the fields of ``compressed::params``, in python they are keyword arguments. All of them are
optional.

.. tab:: c++

    .. code-block:: cpp

        auto image = compressed::image<float>::read(
            "render.exr",
            {.channel_names = {"R", "G", "B"}},
            {.codec = compressed::enums::codec::zstd, .levels = compressed::enums::levels::sparse}
        );

.. tab:: python

    .. code-block:: python

        import numpy as np
        import compressed_image as compressed

        image = compressed.Image.read(
            np.float32,
            "render.exr",
            channel_names=["R", "G", "B"],
            codec=compressed.Codec.zstd,
            levels=compressed.Levels.sparse,
        )

.. list-table::
   :header-rows: 1
   :widths: 24 24 52

   * - Option
     - Default
     - What it does
   * - ``codec``
     - ``lz4``, or ``lz4_gpu`` for pixels in gpu memory
     - The compression algorithm, see :ref:`choosing_a_codec`
   * - ``level``
     - Depends on the codec
     - How hard a cpu codec tries, from 0 to 9
   * - ``cross_channel``
     - On, except for ``cascaded_gpu``
     - Store colors as differences to each other, see :ref:`color_prediction`
   * - ``predict_layers``
     - Off
     - Store render passes as differences to the beauty, gpu codecs only
   * - ``levels``
     - ``none``
     - Also store smaller copies, see :ref:`levels`
   * - ``chunk_bytes``, ``block_bytes``
     - Depends on the codec
     - The size of the pieces that are compressed, see :ref:`in_mem_compression`
   * - ``tile_width``, ``tile_height``
     - Chosen for wide images by the gpu codecs
     - Split the image into tiles instead of rows, C++ only, see :ref:`tiles`
   * - ``gpu_device``
     - The current device
     - The gpu to use, C++ only, see :ref:`gpu`

Compressing
************

.. _choosing_a_codec:

Choosing a codec
=================

.. raw:: html
    :file: ../images/diagrams/cpu_codecs.svg

The times are the median of 10 runs on a laptop with an Intel i7-1255U. Decompressing took between 14 and 20 ms with all
four codecs. Many of the 50 channels are mostly black, so expect less compression from a photo.

- ``lz4`` is the fastest to compress and a good default.
- ``zstd`` gives the smallest result. Use it if memory matters more than the time to compress.
- ``lz4hc`` sits in between in size but is by far the slowest. It is only worth it for data that is compressed once and
  read often.
- The ``*_gpu`` codecs move the work to an NVIDIA gpu, see :ref:`gpu`.

Be careful with a high ``level`` for ``zstd``. On this render level 9 was 2% smaller than the default level 4, but took
23 seconds instead of 0.2.

.. _color_prediction:

Predicting colors from each other
==================================

The channels of a picture usually look alike. With ``cross_channel`` the channels R, G and B, or X, Y and Z, of a layer
are stored as differences to each other if that is estimated to be smaller. On the render above it made the result of
``zstd`` 12% smaller.

.. raw:: html
    :file: ../images/diagrams/color_prediction.svg

The cpu codecs always predict from G or Y. The gpu codecs choose for each chunk which channel the others are predicted
from.

To decompress a predicted channel, the one it is predicted from has to be decompressed as well. Turn this off if you
mostly read single channels.

``predict_layers`` does the same between the layers of a render. The R, G and B channels of each layer may be predicted
from those of the beauty, which are the ones without a layer name.

.. _tiles:

Tiles
======

A chunk usually holds a number of whole rows. If you read small regions of a wide image, most of what is decompressed is
then thrown away. Tiles avoid that.

.. raw:: html
    :file: ../images/diagrams/tiles.svg

The gpu codecs use tiles on their own if a chunk would hold fewer than 64 rows, unless you set ``chunk_bytes``. The cpu
codecs only use them if you set ``tile_width`` and ``tile_height``, and cannot predict colors from each other then.
Setting both to 0 turns tiles off.

.. _levels:

Levels
=======

A viewer that shows a zoomed out image does not need all of its pixels. Levels are smaller copies that are stored next
to the image, so reading at a scale does not have to decompress the full resolution.

.. raw:: html
    :file: ../images/diagrams/levels.svg

The pixels of a level are averaged, except for channels where that makes no sense such as IDs, cryptomattes and depth.
These take the top left pixel. Levels can also be added to an existing image with ``build_levels``.

Decompressing
**************

You rarely need the whole image at once. The less you ask for, the less is decompressed.

.. raw:: html
    :file: ../images/diagrams/read_modes.svg

.. tab:: c++

    .. code-block:: cpp

        // Everything, one vector per channel.
        std::vector<std::vector<float>> pixels = image.get_decompressed();

        // One channel.
        std::vector<float> red = image.channel("R").get_decompressed();

        // A region of every channel.
        const compressed::region area{.x = 512, .y = 64, .width = 256, .height = 128};
        std::vector<std::vector<float>> crop = image.get_decompressed(area);

        // The same region at a quarter of the resolution.
        // The scale is given as a power of two, so 2 stands for 1/4.
        std::vector<std::vector<float>> preview = image.get_decompressed(area, 2);

        // One chunk after the other. Changes are compressed again.
        for (auto chunk : image.channel("R"))
        {
            for (float& pixel : chunk)
            {
                pixel *= 2.0f;
            }
        }

.. tab:: python

    .. code-block:: python

        # Everything, one array per channel.
        pixels = image.get_decompressed()

        # One channel.
        red = image["R"].get_decompressed()

        # A region of every channel as (x, y, width, height), or as a slice of one channel.
        crop = image.get_decompressed(region=(512, 64, 256, 128))
        crop_red = image["R"][64:192, 512:768]

        # The same region at a quarter of the resolution.
        preview = image.get_decompressed(region=(512, 64, 256, 128), scale=4)

        # One chunk after the other. Changes are compressed again.
        channel = image["R"]
        for index in range(channel.num_chunks()):
            chunk = channel.get_chunk(index)
            channel.set_chunk(index, chunk * 2)

Decompressing into your own array
==================================

Creating new arrays takes a good part of the time for large images. If you read images of the same size repeatedly, pass
arrays that are filled instead.

.. tab:: c++

    .. code-block:: cpp

        std::vector<float> red(image.width() * image.height());
        image.channel("R").get_decompressed(std::span<float>(red));

.. tab:: python

    .. code-block:: python

        arrays = [np.empty((image.height, image.width), image.dtype) for _ in range(image.num_channels)]
        image.decompress_into(arrays)

The arrays may also be in gpu memory, see :ref:`gpu_arrays`.
