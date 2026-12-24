..
  Copyright Contributors to the compressed-image project.

.. _working_with_channels:

working with channels
######################

A ``compressed::channel<T>`` (or ``compressed.Channel`` in python) represents a single channel, which is either part of
an image or standalone. It is stored as a number of compressed chunks, so you can modify all of its pixels while only
ever decompressing a small part of them at a time.

.. _iterating_channels:

Going through the chunks
*************************

.. tab:: c++

    In C++ you can iterate over a channel almost like you would iterate over a regular ``std::vector<T>``. The chunks
    are decompressed and compressed again for you:

    .. code-block:: cpp

        compressed::channel<float>& channel = image.channel("R");

        for (auto chunk : channel)
        {
            for (size_t index = 0; index < chunk.size(); ++index)
            {
                // The position of the pixel in the image.
                const size_t x = chunk.x(index);
                const size_t y = chunk.y(index);

                chunk[index] = static_cast<float>(x) / image.width();
            }
        }

    The ``chunk`` is a :ref:`chunk_span`, which works like a ``std::span<T>``. All chunks use the same buffer, so it is
    only valid until the next iteration.

.. tab:: python

    In python you have to get and set the chunks yourself:

    .. code-block:: python

        channel = image["R"]

        for index in range(channel.num_chunks()):
            chunk = channel.get_chunk(index)
            chunk *= 0.5
            channel.set_chunk(index, chunk)

    ``get_chunk`` creates a new array every time. For large images it is faster to reuse the same one. Only the last
    chunk needs an array of its own, as it can be smaller than the others:

    .. code-block:: python

        buffer = np.empty(channel.chunk_elems(), channel.dtype)
        last = channel.num_chunks() - 1

        for index in range(last):
            channel.get_chunk(index, buffer)
            buffer *= 0.5
            channel.set_chunk(index, buffer)

        chunk = channel.get_chunk(last)
        chunk *= 0.5
        channel.set_chunk(last, chunk)

If you only want to read the pixels, there are faster ways which don't compress them again. See :ref:`decompressing`.

Multiple channels at once
**************************

Sometimes you need the pixels of multiple channels at the same time, for example to convert an image to grayscale. All
channels of an image are split up in the same way, so the chunks with the same index hold the same part of the image.

.. tab:: c++

    ``compressed::ranges::zip`` lets you iterate over multiple channels together, similar to python's ``zip``. It works
    for the channels as well as for the pixels of their chunks:

    .. code-block:: cpp

        #include <compressed/ranges.h>

        auto [r, g, b] = image.channels("R", "G", "B");

        for (auto [r_chunk, g_chunk, b_chunk] : compressed::ranges::zip(r, g, b))
        {
            for (auto [r_pixel, g_pixel, b_pixel] : compressed::ranges::zip(r_chunk, g_chunk, b_chunk))
            {
                const float gray = (r_pixel + g_pixel + b_pixel) / 3.0f;
                r_pixel = g_pixel = b_pixel = gray;
            }
        }

.. tab:: python

    .. code-block:: python

        r, g, b = image.channels(["R", "G", "B"])

        for index in range(r.num_chunks()):
            gray = (r.get_chunk(index) + g.get_chunk(index) + b.get_chunk(index)) / 3
            for channel in (r, g, b):
                channel.set_chunk(index, gray)

.. _lazy_channel_doc:

Lazy channels
**************

If you want to create a channel that is mostly empty, you don't have to create all of its pixels first. The functions
``zeros``, ``zeros_like``, ``full`` and ``full_like`` create a lazy channel, which only stores a single value for each
chunk until you set that chunk. This is used extensively by the
`cryptomatte-api <https://github.com/EmilDohne/cryptomatte-api>`_.

Take for example a mask which only covers a small portion of the image. All chunks outside of this area can stay lazy,
so these take up next to no memory:

.. tab:: c++

    .. code-block:: cpp

        auto mask = compressed::channel<float>::zeros(4096 /* width */, 4096 /* height */);

        // The last chunk can be smaller than the others, so this is large enough for all of them.
        std::vector<float> buffer(mask.chunk_elems(), 1.0f);

        for (size_t index = 0; index < mask.num_chunks(); ++index)
        {
            if (index == 1) // Whether the mask covers any of this chunk.
            {
                mask.set_chunk(index, std::span<const float>(buffer.data(), mask.chunk_elems(index)));
            }
        }

.. tab:: python

    .. code-block:: python

        mask = compressed.Channel.zeros(np.float32, width=4096, height=4096)

        for index in range(mask.num_chunks()):
            if index == 1:  # Whether the mask covers any of this chunk.
                chunk = mask.get_chunk(index)
                chunk[:] = 1
                mask.set_chunk(index, chunk)

.. note::

    Avoid going through all of the chunks as shown at the top of this page, as this sets every one of them and none of
    them stay lazy.
