..
  Copyright Contributors to the compressed-image project.

.. _compression_options:

compressing and decompressing
##############################

This page goes over the options you have when compressing an image, and the different ways to get your pixels back out
of it.

The options are the same no matter if you read an image from a file or create it from pixels you already have. In C++
they are the fields of ``compressed::params`` and in python they are keyword arguments. All of them are optional, and
the defaults should work well for most images.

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
     - How much time a cpu codec spends on making the result smaller, from 0 to 9
   * - ``cross_channel``
     - On, except for ``cascaded_gpu``
     - Store the color channels as differences to each other, see :ref:`color_prediction`
   * - ``levels``
     - ``none``
     - Store smaller copies of the image next to it, see :ref:`levels`
   * - ``chunk_bytes``, ``block_bytes``
     - Depends on the codec
     - The size of the chunks and blocks, see :ref:`in_mem_compression`
   * - ``tile_width``, ``tile_height``
     - Chosen for wide images by the gpu codecs
     - Split the image into tiles instead of rows, C++ only, see :ref:`tiles`
   * - ``gpu_device``
     - The current device
     - The gpu to use, which you select with ``compressed.cuda.device`` in python, see :ref:`gpu`

Compressing
************

.. _choosing_a_codec:

Choosing a codec
=================

The codec decides how small your image gets and how long that takes. In short:

- ``lz4`` is the default and the fastest one to compress. If you are not sure which one to use, use this one.
- ``zstd`` gives the smallest result. Use it if memory is more important to you than the time it takes to compress.
- ``lz4hc`` and ``blosclz`` are rarely the best choice. ``lz4hc`` is only a bit smaller than ``lz4`` but takes far
  longer, while ``blosclz`` is usually larger.
- The codecs ending in ``_gpu`` run on an NVIDIA gpu, see :ref:`gpu`.

To give you an idea of the differences, this is how they compare on the render that is part of our examples:

.. raw:: html
    :file: ../images/diagrams/cpu_codecs.svg

These were measured on a laptop with an Intel i7-1255U. Many of the 50 channels are mostly black, so don't expect a
photo to get this small. When decompressing, the codecs are a lot closer to each other than when compressing.

.. note::

    Be careful with setting a high ``level`` for ``zstd``. For the render above level 9 is only 2% smaller than the
    default of 4, but takes over 100 times as long.

.. _color_prediction:

Predicting colors from each other
==================================

The red, green and blue channels of an image usually look very similar. With ``cross_channel`` we make use of this by
only storing the difference between them, which mostly consists of small numbers. For the render above this makes the
result of ``zstd`` 12% smaller.

.. raw:: html
    :file: ../images/diagrams/color_prediction.svg

This is done for channels named R, G and B or X, Y and Z, and only for chunks where it is expected to help. The cpu
codecs always store the difference to G or Y, while the gpu codecs choose the best channel for each chunk.

.. warning::

    A channel that is stored as a difference can't be decompressed without the other one, which has a few downsides:

    - Accessing a single channel is slightly slower, as the other one has to be decompressed as well. This also applies
      to going through its chunks. If you decompress the whole image, each channel is only decompressed once.
    - For small regions, the cpu codecs usually decompress just the parts of a chunk they need. For these channels they
      always have to decompress the whole chunk.
    - If you remove or modify a channel, its old data stays in memory for as long as another channel needs it.
    - If you modify the pixels of such a channel, the cpu codecs no longer store the modified chunks as a difference, so
      these usually get larger.

    If you mostly work with one channel at a time, it can be worth turning this off by setting ``cross_channel`` to
    false.

.. _tiles:

Tiles
======

By default a chunk holds a number of whole rows of the image. If you only want to read a small region of a wide image,
this means that most of what is decompressed is thrown away again. With tiles each chunk holds a rectangle of the image
instead.

.. raw:: html
    :file: ../images/diagrams/tiles.svg

The gpu codecs switch to tiles automatically if the image is so wide that a chunk would hold fewer than 64 rows. Setting
``chunk_bytes``, or both ``tile_width`` and ``tile_height`` to 0, turns this off.

The cpu codecs only use tiles if you set ``tile_width`` and ``tile_height`` yourself. Keep in mind that
``cross_channel`` doesn't work for them in this case.

.. _levels:

Levels
=======

If you are writing an image viewer, you don't need all of the pixels to show a zoomed out image. Levels are smaller
copies that are stored next to the image, so that you can read these instead of decompressing the full resolution and
scaling it down.

.. raw:: html
    :file: ../images/diagrams/levels.svg

Each pixel of a level is the average of the pixels it stands for. This wouldn't make sense for channels such as IDs,
cryptomattes and depth, so for these the top left pixel is used instead. If you already have an image you can add levels
to it with ``build_levels``.

.. _decompressing:

Decompressing
**************

You can decompress the whole image at once, but you often only need a part of it. As only the chunks that are needed get
decompressed, reading less is also faster and needs less memory.

.. raw:: html
    :file: ../images/diagrams/read_modes.svg

The scale is given differently in the two languages. In python it is the factor to divide the size by, so 4 is a quarter
of the width and height. In C++ it is a power of two, so you would pass 2 for the same result.

.. tab:: c++

    .. code-block:: cpp

        // Everything, one vector per channel.
        std::vector<std::vector<float>> pixels = image.get_decompressed();

        // One channel.
        std::vector<float> red = image.channel("R").get_decompressed();

        // A region of every channel.
        const compressed::region area{.x = 512, .y = 64, .width = 256, .height = 128};
        std::vector<std::vector<float>> crop = image.get_decompressed(area);

        // The same region at a quarter of the resolution, as 2 to the power of 2 is 4.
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
        for chunk in image["R"].iter_chunks(writable=True):
            chunk *= 2

Decompressing into your own array
==================================

For large images, a good part of the time is spent on allocating the memory for the result. If you decompress images of
the same size over and over, for example the frames of a sequence, you can pass in your own arrays and reuse them.

.. tab:: c++

    .. code-block:: cpp

        std::vector<float> red(image.width() * image.height());
        image.channel("R").get_decompressed(std::span<float>(red));

.. tab:: python

    .. code-block:: python

        arrays = [np.empty((image.height, image.width), image.dtype) for _ in range(image.num_channels)]
        image.decompress_into(arrays)

This also works for arrays in gpu memory, see :ref:`gpu_arrays`.
