..
  Copyright Contributors to the compressed-image project.

.. _free_functions:

free functions
###############

Beyond the :ref:`compressed_image` and :ref:`channel_struct` containers, the library exposes a number of
free functions. Most are C++ only, with the python bindings surfacing the equivalent functionality as methods
on ``compressed_image.Image`` / ``compressed_image.Channel``. Where a python equivalent does exist it is shown
in a ``python`` tab beside the C++ one.

.. _image_algo:

Interleaving and deinterleaving
********************************

Most image libraries hand you pixel data interleaved (``RGBRGBRGB...``) while ``compressed-image`` stores one
channel per :ref:`channel_struct` (``RRR...GGG...BBB...``). These helpers convert between the two layouts and
are what the ``read``/``write`` implementations use internally.

.. doxygennamespace:: compressed::image_algo
    :members:
    :undoc-members:
    :content-only:

.. _gpu_queries:

Querying gpu availability
**************************

The gpu codecs fall back to their cpu equivalents (with a logged warning) when no nvidia gpu or CUDA runtime is
present, so calling them is always safe. A misconfigured machine therefore looks the same as a working one apart from
the throughput. These functions show which of the two it is, see :ref:`best_practices` for when that matters.

Start with ``report()``, which answers "is the gpu path on, and if not why" in one block. The individual
queries below are the same information in pieces.

.. tab:: c++

    .. doxygenfunction:: compressed::cuda::build_variant

    .. doxygenfunction:: compressed::cuda::build_has_gpu_support

    .. doxygenfunction:: compressed::cuda::is_available

    .. doxygenfunction:: compressed::cuda::unavailable_reason

    .. doxygenfunction:: compressed::cuda::will_use_gpu

    .. doxygenfunction:: compressed::cuda::report

    .. rubric:: Devices

    .. doxygenfunction:: compressed::cuda::has_devices

    .. doxygenfunction:: compressed::cuda::device_count

    .. doxygenfunction:: compressed::cuda::current_device

    .. doxygenfunction:: compressed::cuda::set_device

    .. doxygenstruct:: compressed::cuda::device_info
        :members:
        :undoc-members:

    .. doxygenfunction:: compressed::cuda::describe_device

    .. doxygenfunction:: compressed::cuda::describe_devices

    .. doxygenfunction:: compressed::cuda::devices

    .. doxygenfunction:: compressed::cuda::device_names

    .. doxygenfunction:: compressed::cuda::memory_info()

    .. doxygenfunction:: compressed::cuda::memory_info(const int)

    .. doxygenstruct:: compressed::cuda::device_guard
        :members:

    .. rubric:: Versions and provenance

    .. doxygenfunction:: compressed::cuda::runtime_version

    .. doxygenfunction:: compressed::cuda::driver_version

    .. doxygenfunction:: compressed::cuda::driver_too_old

    .. doxygenfunction:: compressed::cuda::nvcomp_version

    .. doxygenfunction:: compressed::cuda::filters_available

    .. doxygenfunction:: compressed::cuda::library_paths

    .. rubric:: Tuning

    How many batches are in flight per device and how large the batches and pinned staging buffers are. The defaults
    were tuned on an RTX 5080. Lower values use less VRAM but are slower.

    .. doxygenstruct:: compressed::cuda::gpu_settings
        :members:

    .. doxygenfunction:: compressed::cuda::get_gpu_settings

    .. doxygenfunction:: compressed::cuda::set_gpu_settings

.. tab:: python

    The python bindings group these into a ``compressed_image.cuda`` submodule.

    .. automodule:: compressed_image.cuda
        :members:
        :member-order: bysource

Codec introspection
********************

.. doxygenfunction:: compressed::enums::to_string

.. doxygenfunction:: compressed::enums::is_gpu_codec

.. doxygenfunction:: compressed::enums::get_type_desc

.. doxygenvariable:: compressed::enums::s_gpu_codec_fallback

Chunk and block sizing
***********************

The utilities used to validate and align the ``chunk_bytes`` / ``block_bytes`` of ``compressed::params``. ``align_chunk_to_scanlines_*`` is what makes a chunk hold a whole number of
scanlines, which is why chunk sizes are rarely exactly the value you pass in.

.. doxygennamespace:: compressed::util
    :members:
    :undoc-members:
    :content-only:

Logging and scratch buffers
****************************

Compression and decompression reuse pooled temporary buffers rather than reallocating per call, so the pool
grows to the high-water mark of the work done so far and stays there. These let you see that and hand the
memory back.

.. tab:: c++

    .. doxygenfunction:: compressed::set_logger

    .. doxygenfunction:: compressed::get_logger

    .. doxygenfunction:: compressed::clear_scratch_pool

    .. doxygenfunction:: compressed::scratch_pool_cached_bytes

    .. doxygenfunction:: compressed::scratch_pool_cached_buffers

.. tab:: python

    Logging is not exposed to python. The scratch pool controls are module-level functions.

    .. autofunction:: compressed_image.clear_scratch_pool

    .. autofunction:: compressed_image.scratch_pool_cached_bytes

    .. autofunction:: compressed_image.scratch_pool_cached_buffers

Compression parameters
***********************

Every constructor, factory and ``read`` that compresses takes a trailing ``compressed::params`` (keyword-only
arguments in python) with the codec, level, block size, chunk size and gpu device. Fields that are not set
(``std::nullopt`` in c++, ``None`` in python) use the default of the codec. ``read`` takes what to read as a ``compressed::read_options`` before it.

.. code-block:: cpp

    auto image = compressed::image<float>::read(
        "beauty.exr",
        {.channel_names = {"R", "G", "B"}},
        {.codec = compressed::enums::codec::zstd_gpu}
    );
    auto mask = compressed::channel<uint8_t>::zeros(1920, 1080, {.codec = compressed::enums::codec::lz4});

.. doxygenstruct:: compressed::params
    :members:

.. doxygenstruct:: compressed::read_options
    :members:

.. doxygenfunction:: compressed::get_codec_defaults

.. doxygenstruct:: compressed::codec_defaults
    :members:

.. doxygenvariable:: compressed::s_default_chunk_bytes

.. doxygenvariable:: compressed::s_default_block_bytes

Exceptions
***********

Errors use the standard exception types:

- ``std::invalid_argument`` (python ``ValueError``) for invalid arguments
- ``std::out_of_range`` (``IndexError``, or ``KeyError`` for channel names) for an unknown channel or subimage
- ``std::filesystem::filesystem_error`` (``FileNotFoundError``) for a missing file
- ``std::runtime_error`` (``RuntimeError``) if a codec or reading a file fails

The library never prints errors to stdout.

Thrown when the CUDA or nvcomp shared libraries are present but cannot be loaded or resolved. Catch these if
you want to distinguish a broken CUDA installation from a machine without a gpu, which is not an error.

.. doxygenclass:: compressed::cuda::library_not_found
    :members:
    :undoc-members:

.. doxygenclass:: compressed::cuda::symbol_not_found
    :members:
    :undoc-members:
