..
  Copyright Contributors to the compressed-image project.

.. _free_functions:

free functions
###############

Beyond the :ref:`compressed_image` and :ref:`channel_struct` containers, the library exposes a number of
free functions. These are C++ only; the python bindings surface the equivalent functionality as methods on
``compressed_image.Image`` / ``compressed_image.Channel`` (or, for the gpu queries, as module-level functions
documented in :ref:`gpu_queries` below).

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

The gpu codecs fall back to their cpu equivalents when no nvidia gpu or CUDA runtime is present, so calling
them is always safe. These functions let you find out up front whether the gpu path will actually be taken --
see :ref:`best_practices` for when that matters.

.. tab:: c++

    .. doxygenfunction:: compressed::gpu::is_available

    .. doxygenfunction:: compressed::cuda::is_available

    .. doxygenfunction:: compressed::cuda::device_count

    .. doxygenfunction:: compressed::cuda::current_device

    .. doxygenfunction:: compressed::cuda::set_device

    .. doxygenfunction:: compressed::cuda::devices

    .. doxygenfunction:: compressed::cuda::device_names

.. tab:: python

    .. autofunction:: compressed_image.cuda_available

    .. autofunction:: compressed_image.cuda_device_count

    .. autofunction:: compressed_image.cuda_device_names

    .. autofunction:: compressed_image.cuda_current_device

Codec introspection
********************

.. doxygenfunction:: compressed::enums::to_string

.. doxygenfunction:: compressed::enums::is_gpu_codec

.. doxygenfunction:: compressed::enums::get_type_desc

.. doxygenvariable:: compressed::enums::s_gpu_codec_fallback

Chunk and block sizing
***********************

The utilities used to validate and align the ``chunk_size`` / ``block_size`` arguments accepted by the
container constructors. ``align_chunk_to_scanlines_*`` is what makes a chunk hold a whole number of
scanlines, which is why chunk sizes are rarely exactly the value you pass in.

.. doxygennamespace:: compressed::util
    :members:
    :undoc-members:
    :content-only:

Logging and scratch buffers
****************************

.. doxygenfunction:: compressed::set_logger

.. doxygenfunction:: compressed::get_logger

.. doxygenfunction:: compressed::clear_scratch_pool

.. doxygenfunction:: compressed::scratch_pool_cached_bytes

.. doxygenfunction:: compressed::scratch_pool_cached_buffers

Default sizes
**************

These are the defaults used by every ``chunk_size`` / ``block_size`` parameter across the api, and the
defaults exposed by the python bindings.

.. doxygenvariable:: compressed::s_default_chunksize

.. doxygenvariable:: compressed::s_default_blocksize

Exceptions
***********

Thrown when the CUDA or nvcomp shared libraries are present but cannot be loaded or resolved. Catch these if
you want to distinguish "no gpu on this machine" (which is not an error -- the codecs fall back silently)
from a broken CUDA installation.

.. doxygenclass:: compressed::cuda::library_not_found
    :members:
    :undoc-members:

.. doxygenclass:: compressed::cuda::symbol_not_found
    :members:
    :undoc-members:
