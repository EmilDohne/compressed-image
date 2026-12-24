..
  Copyright Contributors to the compressed-image project.

.. _gpu:

using the gpu
##############

The ``*_gpu`` codecs compress and decompress on an NVIDIA gpu with `nvcomp <https://developer.nvidia.com/nvcomp>`_. They
are used like any other codec.

.. tab:: c++

    .. code-block:: cpp

        auto image = compressed::image<float>::read(
            "render.exr",
            {},
            {.codec = compressed::enums::codec::zstd_gpu}
        );

.. tab:: python

    .. code-block:: python

        image = compressed.Image.read(np.float32, "render.exr", codec=compressed.Codec.zstd_gpu)

.. raw:: html
    :file: ../images/diagrams/gpu_memory.svg

.. important::

    The compressed image stays in gpu memory for as long as it exists. ``compressed_bytes()`` tells you how much it
    takes. If you want to keep more images than fit onto your gpu, use a cpu codec.

Without a gpu
**************

A gpu codec can always be selected. If the gpu cannot be used, a warning is logged and the image is compressed on the
cpu.

.. raw:: html
    :file: ../images/diagrams/gpu_fallback.svg

As this is not an error, a machine that is set up wrongly only appears slow. You can check which of the two is the case:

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

The report names what is missing and where each library was loaded from. It also lists the filters. If some of them
cannot be loaded the gpu is still used, but the compressed size is larger. See :ref:`gpu_queries` for all functions and
:ref:`installing` for the packages with gpu support.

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
     - Speed. ``lz4_gpu`` is the default for pixels in gpu memory
   * - ``deflate_gpu``, ``gdeflate_gpu``
     - A middle ground. ``gdeflate_gpu`` is a variant of deflate that is made for gpus
   * - ``cascaded_gpu``
     - IDs and masks with large areas of the same value. It does not use the :ref:`filters` of the others

Which one is best depends on your images and your gpu, so measure with your own data.

.. _gpu_arrays:

Pixels in gpu memory
*********************

Copying the pixels between the host and the gpu takes a large part of the time. How they are copied depends on the
memory of your array.

.. raw:: html
    :file: ../images/diagrams/gpu_copies.svg

If the pixels are created or used on the gpu, there is no need to copy them to the host at all. In python every array
with a ``__cuda_array_interface__`` works, such as those of CuPy, PyTorch and Numba.

.. tab:: c++

    .. code-block:: cpp

        namespace cuda = compressed::cuda;

        // `source` and `target` are pointers to gpu memory for width * height values each.
        auto channel = compressed::channel<float>(
            cuda::device_span<const float>(source, width * height),
            width,
            height,
            {.codec = compressed::enums::codec::zstd_gpu}
        );
        channel.get_decompressed(cuda::device_span<float>(target, width * height));

    Pass a ``cudaStream_t`` as the last argument if the pixels are still being computed on that stream. Decompressing
    with a stream returns without waiting for the result.

.. tab:: python

    .. code-block:: python

        import cupy as cp

        pixels = cp.random.random((1080, 1920), dtype=cp.float32)
        channel = compressed.Channel.from_cuda(pixels, codec=compressed.Codec.zstd_gpu)

        result = cp.empty((1080, 1920), dtype=cp.float32)
        channel.decompress_into(result)

Page-locked memory is a middle way for pixels that have to be on the host. It is recognized on its own, so you only have
to allocate your array with it, e.g. with ``cudaMallocHost`` or ``cupyx.zeros_pinned``.

Several gpus
*************

An image is compressed on the current device of the calling thread and stays there. In C++ you can also pass the device
as an option. Selecting a device in python raises an error if it does not exist, also if there is no gpu at all.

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

Speed and memory
*****************

Large images are processed in batches. Two batches are in progress at a time, each in a lane of its own, so the gpu can
work on one while the other is copied.

.. raw:: html
    :file: ../images/diagrams/gpu_lanes.svg

Apart from the compressed image, a lane needs gpu memory for the time of the call. This is about three times the size of
a batch and the memory of the codec, which is about 420 MB for ``zstd_gpu`` and less for the others. With the defaults
``zstd_gpu`` therefore needs up to 1.6 GB while it compresses a large image.

The defaults were tuned on an RTX 5080. On a gpu with less memory, use smaller batches or a single lane:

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

.. list-table::
   :header-rows: 1
   :widths: 32 24 44

   * - Setting
     - Default
     - What it does
   * - ``lanes``
     - 2
     - Batches in progress per gpu, from 1 to 4
   * - ``compress_batch_bytes``
     - 16 to 128 MB, depending on the codec
     - Pixels that are compressed at once
   * - ``decompress_batch_bytes``
     - 64 MB
     - Pixels that are decompressed at once
   * - ``staging_bytes``
     - 16 MB
     - Size of the two staging buffers of each lane, which can only be changed before the first use of the gpu
   * - ``parent_cache_bytes``
     - 256 MB
     - Gpu memory for keeping channels that others are predicted from, 0 to turn it off
   * - ``f2h``, ``quant``
     - On
     - Whether to look for converted floating point data, see :ref:`filters`
