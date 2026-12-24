..
  Copyright Contributors to the compressed-image project.

.. _quickstart:

quickstart
###########

This page goes over the basics of the library: reading an image, getting its pixels back, modifying them and writing the
image to disk again. If you haven't installed the library yet, have a look at :ref:`installing` first.

Reading an image
*****************

.. tab:: c++

    .. code-block:: cpp

        #include <compressed/image.h>

        auto image = compressed::image<uint8_t>::read("image.jpg");

        std::cout << image.width() << " x " << image.height() << '\n';
        std::cout << image.compression_ratio() << '\n';

.. tab:: python

    .. code-block:: python

        import numpy as np
        import compressed_image as compressed

        image = compressed.Image.read(np.uint8, "image.jpg")

        print(image.shape)  # The number of channels, the height and the width.
        print(image.compression_ratio())

The image is compressed while it is being read, so it never takes up its full size in memory. You can choose the type of
the pixels yourself, and they are converted if the file uses a different one.

Getting the pixels back
************************

The channels of an image are stored separately, and you can access them by their name or index. To get the pixels of a
channel you have to decompress it:

.. tab:: c++

    .. code-block:: cpp

        // The whole channel.
        std::vector<uint8_t> red = image.channel("R").get_decompressed();

        // Only the top left 256 x 256 pixels.
        std::vector<uint8_t> crop = image.channel("R").get_decompressed(
            compressed::region{.x = 0, .y = 0, .width = 256, .height = 256}
        );

.. tab:: python

    .. code-block:: python

        # The whole channel as a numpy array.
        red = image["R"].get_decompressed()

        # Only the top left 256 x 256 pixels.
        crop = image["R"][:256, :256]

The image itself stays compressed. See :ref:`decompressing` for the other ways of reading a part of it.

Modifying the pixels
*********************

A channel is split up into chunks which are compressed on their own. If you go through them one after the other, only a
single chunk has to be decompressed at a time:

.. tab:: c++

    .. code-block:: cpp

        for (auto chunk : image.channel("R"))
        {
            // The chunk is compressed again at the end of each iteration.
            for (uint8_t& pixel : chunk)
            {
                pixel /= 2;
            }
        }

.. tab:: python

    .. code-block:: python

        channel = image["R"]
        for index in range(channel.num_chunks()):
            chunk = channel.get_chunk(index)
            chunk //= 2

            # This compresses the chunk again. Without it the image doesn't change.
            channel.set_chunk(index, chunk)

You can find out more about this in :ref:`working_with_channels`.

Compressing your own pixels
****************************

You don't have to start with a file. If you already have your pixels in memory you can create an image from them, with
one array per channel:

.. tab:: c++

    .. code-block:: cpp

        std::vector<std::vector<float>> pixels(3, std::vector<float>(1920 * 1080));

        auto render = compressed::image<float>(pixels, 1920, 1080, {"R", "G", "B"});

.. tab:: python

    .. code-block:: python

        pixels = [np.zeros((1080, 1920), np.float32) for _ in range(3)]

        render = compressed.Image(np.float32, pixels, 1920, 1080, ["R", "G", "B"])

Writing an image
*****************

The format is chosen by the extension of the file:

.. tab:: c++

    .. code-block:: cpp

        image.write("darker.png");

.. tab:: python

    .. code-block:: python

        image.write("darker.png")

Where to go next
*****************

- :ref:`working_with_images` for everything about files, such as reading only some of the channels
- :ref:`compression_options` to choose a different codec, for example to make your images smaller
- :ref:`gpu` if you have an NVIDIA gpu
- :ref:`best_practices` to get the most out of the library
- :ref:`examples` for a number of complete programs
