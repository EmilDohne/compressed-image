..
  Copyright Contributors to the compressed-image project.

.. _gpu:

using the gpu
##############

The codecs whose name ends in ``_gpu`` compress and decompress your images on an NVIDIA gpu, using `nvcomp
<https://developer.nvidia.com/nvcomp>`_. This page goes over when that is worth it, how to set it up and where
your images are stored.

When should you use it?
************************

A gpu codec is a good choice if

- your pixels are created or used on the gpu anyway, for example with PyTorch or CuPy
- you want the smallest possible result, as ``zstd_gpu`` usually compresses better than any of the cpu codecs
- you have a gpu that is otherwise sitting idle and want to keep the cpu free for other things

If your pixels come from and go back to normal memory and you mainly care about speed, the cpu codecs are hard to beat
as nothing has to be copied to the gpu and back. As always, measure this for your own images.

Getting started
****************

In python, gpu support is part of the ``compressed-image-cu12`` and ``compressed-image-cu13`` packages. The plain
``compressed-image`` package only comes with the cpu codecs. See :ref:`installing` for which one to choose.

After that, all you have to do is to select one of the gpu codecs:

.. tab:: c++

    .. code-block:: cpp

        #include <compressed/image.h>

        auto image = compressed::image<float>::read(
            "render.exr",
            {},
            {.codec = compressed::enums::codec::zstd_gpu}
        );

.. tab:: python

    .. code-block:: python

        import numpy as np
        import compressed_image as compressed

        image = compressed.Image.read(np.float32, "render.exr", codec=compressed.Codec.zstd_gpu)

Everything else works the same as with a cpu codec. The one thing to be aware of is that the compressed image is stored
in gpu memory, see :ref:`gpu_memory` for what that means and what else you can do.

Choosing a gpu codec
*********************

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Codec
     - Use it for
   * - ``zstd_gpu``
     - The smallest result
   * - ``lz4_gpu``, ``snappy_gpu``
     - Speed. ``lz4_gpu`` is the default if your pixels are already in gpu memory
   * - ``deflate_gpu``, ``gdeflate_gpu``
     - Something in between the two. ``gdeflate_gpu`` is a variant of deflate that was made for gpus
   * - ``cascaded_gpu``
     - IDs and masks with large areas of the same value

.. _gpu_fallback:

Checking that the gpu is used
******************************

You can always select a gpu codec, even on a machine without a gpu. The library then logs a warning and uses a similar
cpu codec instead, so your code doesn't have to handle this case.

.. raw:: html
    :file: ../images/diagrams/gpu_fallback.svg

The downside is that a machine with a gpu that isn't set up correctly doesn't give you an error either, it is just
slower than it should be. If you want to be sure that the gpu is used you can check for it:

.. tab:: c++

    .. code-block:: cpp

        if (!compressed::cuda::will_use_gpu(compressed::enums::codec::zstd_gpu))
        {
            std::cout << compressed::cuda::report() << '\n';
        }

.. tab:: python

    .. code-block:: python

        if not compressed.cuda.will_use_gpu(compressed.Codec.zstd_gpu):
            print(compressed.cuda.report())

The report tells you what is missing and which file each library was loaded from. Common causes are

- the plain ``compressed-image`` package being installed instead of one with gpu support
- a driver that is too old for the package
- another version of CUDA being found first
- in C++, the CUDA or nvcomp library not being found at all

The report also lists the filters. If one of them can't be loaded, usually because its library isn't next to your
binary, the gpu is still used but your images will be larger than they have to be. For all of the functions you can use
to query the gpu see :ref:`gpu_queries`.

.. _gpu_memory:

Normal or gpu memory?
**********************

There are two things that take up memory, and you can choose where each of them lives:

- **The compressed image** is stored where its codec runs. With a gpu codec it stays in gpu memory for as long as it
  exists, and with a cpu codec it is in normal memory.
- **Your pixels** can be in either of the two, both when compressing and when decompressing. If they are not where the
  codec needs them the library copies them for you.

This means that you can also combine a cpu codec with pixels that are on the gpu, and the other way around:

.. list-table::
   :header-rows: 1
   :stub-columns: 1
   :widths: 16 42 42

   * -
     - Pixels in normal memory
     - Pixels in gpu memory
   * - cpu codec
     - Nothing is copied
     - The pixels are copied to normal memory and compressed there
   * - gpu codec
     - The pixels are copied to the gpu and compressed there
     - Nothing is copied

This is what it looks like for a gpu codec:

.. raw:: html
    :file: ../images/diagrams/gpu_memory.svg

A gpu usually has a lot less memory than the rest of your machine. If you want to keep more images around than fit onto
it, use a cpu codec, even if your pixels are on the gpu. This is slower as they have to be copied each time, but the
compressed images then don't take up any gpu memory. You can check how much an image needs with ``compressed_bytes()``.

.. note::

    An image that was compressed with a gpu codec can't be moved to normal memory. If you need it there, you have to
    compress it with a cpu codec instead.

.. _gpu_arrays:

Using arrays in gpu memory
===========================

In python this works with every array that has a ``__cuda_array_interface__``, such as those of CuPy, PyTorch and Numba.
In C++ you pass a pointer to the memory as a ``device_span``.

.. tab:: c++

    .. code-block:: cpp

        namespace cuda = compressed::cuda;

        // `source` and `target` are pointers to gpu memory for width * height values each.
        const cuda::device_span<const float> pixels(source, width * height);

        // Compress on the gpu, the result is stored in gpu memory.
        auto channel = compressed::channel<float>(
            pixels, width, height, {.codec = compressed::enums::codec::zstd_gpu}
        );

        // Compress on the cpu, the result is stored in normal memory.
        auto cpu_channel = compressed::channel<float>(
            pixels, width, height, {.codec = compressed::enums::codec::zstd}
        );

        // Both can be decompressed into gpu as well as normal memory.
        channel.get_decompressed(cuda::device_span<float>(target, width * height));
        std::vector<float> result = channel.get_decompressed();

    If the pixels are still being computed on a CUDA stream, pass that ``cudaStream_t`` as the last argument when
    creating the channel. You can also pass one to ``get_decompressed``, which then returns right away instead of
    waiting for the result.

.. tab:: python

    .. code-block:: python

        import cupy as cp

        pixels = cp.random.random((1080, 1920), dtype=cp.float32)

        # Compress on the gpu, the result is stored in gpu memory.
        channel = compressed.Channel.from_cuda(pixels, codec=compressed.Codec.zstd_gpu)

        # Compress on the cpu, the result is stored in normal memory.
        cpu_channel = compressed.Channel.from_cuda(pixels, codec=compressed.Codec.zstd)

        # Both can be decompressed into gpu as well as normal memory.
        gpu_result = cp.empty((1080, 1920), dtype=cp.float32)
        channel.decompress_into(gpu_result)
        result = channel.get_decompressed()

This works the same for a whole image, where you pass one array per channel. If you do so with a cpu codec, the color
channels are not predicted from each other (see :ref:`color_prediction`), so the result can be larger than for the same
pixels in normal memory.

Page-locked memory
===================

A large part of the time is usually spent on copying pixels between normal memory and the gpu. If your pixels have to be
in normal memory you can speed this up by using page-locked memory. This is memory the operating system isn't allowed to
move, so the gpu can access it directly. All other arrays are first copied to a small page-locked buffer, the staging
buffer.

.. raw:: html
    :file: ../images/diagrams/gpu_copies.svg

You only have to allocate your array as page-locked memory, e.g. with ``cudaMallocHost`` or ``cupyx.zeros_pinned``. The
library detects this by itself.

Using multiple gpus
********************

An image is compressed on the gpu that is currently active and stays there. To use a different one, select it as shown
below.

.. tab:: c++

    .. code-block:: cpp

        auto image = compressed::image<float>::read(
            "render.exr",
            {},
            {.codec = compressed::enums::codec::zstd_gpu, .gpu_device = 1}
        );

.. tab:: python

    .. code-block:: python

        with compressed.cuda.device(1):
            image = compressed.Image.read(np.float32, "render.exr", codec=compressed.Codec.zstd_gpu)

.. note::

    Unlike selecting a codec, ``compressed.cuda.device`` does raise an error if there is no such gpu.

.. _gpu_settings:

Speed and memory usage
***********************

Large images are not compressed all at once but in batches. By default two of these are processed at the same time, each
in its own **lane**. This way the gpu can already work on one batch while the next one is still being copied.

.. raw:: html
    :file: ../images/diagrams/gpu_lanes.svg

While compressing, this needs some gpu memory in addition to that of the compressed image:

- each lane needs about three times the size of a batch
- the codec needs memory of its own. For ``zstd_gpu`` this is about 420 MB which all lanes share, the other codecs need
  less but do so for each lane

With the default settings this adds up to about 1.2 GB for ``zstd_gpu``. If that is too much for your gpu, you can use
smaller batches or only a single lane. This will be slower but the settings below bring it down to about 0.5 GB.

.. tab:: c++

    .. code-block:: cpp

        auto settings = compressed::cuda::get_gpu_settings();
        settings.lanes = 1;
        settings.compress_batch_bytes = size_t{32} << 20;
        settings.decompress_batch_bytes = size_t{32} << 20;
        compressed::cuda::set_gpu_settings(settings);

.. tab:: python

    .. code-block:: python

        settings = compressed.cuda.get_gpu_settings()
        settings.lanes = 1
        settings.compress_batch_bytes = 32 << 20
        settings.decompress_batch_bytes = 32 << 20
        compressed.cuda.set_gpu_settings(settings)

These are all of the available settings. The defaults were tuned on an RTX 5080, so it can be worth trying out other
values on a different gpu.

.. list-table::
   :header-rows: 1
   :widths: 32 24 44

   * - Setting
     - Default
     - What it does
   * - ``lanes``
     - 2
     - The number of batches that are processed at the same time, from 1 to 4
   * - ``compress_batch_bytes``
     - 16 to 128 MB, depending on the codec
     - The size of a batch when compressing
   * - ``decompress_batch_bytes``
     - 64 MB
     - The size of a batch when decompressing
   * - ``staging_bytes``
     - 16 MB
     - The size of the staging buffers, of which each lane has two. This can't be changed anymore once the gpu was used
   * - ``parent_cache_bytes``
     - 256 MB
     - The gpu memory for keeping channels that are needed to decompress others, see :ref:`color_prediction`. Set
       this to 0 to turn it off
   * - ``f2h``, ``quant``
     - On
     - Whether to check for images that were converted from a smaller type. ``quant`` stands for the ``q255`` and
       ``q65535`` filters, see :ref:`filters`
