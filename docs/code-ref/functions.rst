..
  Copyright Contributors to the compressed-image project.

.. _free_functions:

functions and exceptions
#########################

These are the functions which are not part of an image or channel. Most of them are only available in C++.

.. _image_algo:

Interleaving and deinterleaving (cpp)
**************************************

Most image libraries hand you pixel data interleaved (``RGBRGBRGB...``) while ``compressed-image`` stores one
channel per :ref:`channel_struct` (``RRR...GGG...BBB...``). These helpers convert between the two layouts and
are what the ``read``/``write`` implementations use internally.

.. doxygennamespace:: compressed::image_algo
    :members:
    :undoc-members:
    :content-only:

Logging (cpp)
**************

The library never prints errors to stdout.

.. doxygenfunction:: compressed::set_logger

.. doxygenfunction:: compressed::get_logger

Scratch buffers
****************

Compression and decompression reuse pooled temporary buffers rather than reallocating per call, so the pool
grows to the high-water mark of the work done so far and stays there. These let you see that and hand the
memory back.

.. tab:: c++

    .. doxygenfunction:: compressed::clear_scratch_pool

    .. doxygenfunction:: compressed::scratch_pool_cached_bytes

    .. doxygenfunction:: compressed::scratch_pool_cached_buffers

.. tab:: python

    .. autofunction:: compressed_image.clear_scratch_pool

    .. autofunction:: compressed_image.scratch_pool_cached_bytes

    .. autofunction:: compressed_image.scratch_pool_cached_buffers

.. _exceptions:

Exceptions
***********

Errors use the standard exception types of each language:

.. list-table::
   :header-rows: 1
   :widths: 40 24 36

   * - C++
     - Python
     - Reason
   * - ``std::invalid_argument``
     - ``ValueError``
     - An invalid argument
   * - ``std::out_of_range``
     - ``IndexError``, or ``KeyError`` for channel names
     - An unknown channel or subimage
   * - ``std::filesystem::filesystem_error``
     - ``FileNotFoundError``
     - A missing file
   * - ``std::runtime_error``
     - ``RuntimeError``
     - A codec or reading a file fails

Chunk and block sizes (cpp)
****************************

These are used to validate and align the ``chunk_bytes`` and ``block_bytes`` of :cpp:struct:`compressed::params`. As a
chunk always holds a whole number of scanlines, its size is rarely exactly the one you pass in.

.. doxygennamespace:: compressed::util
    :members:
    :undoc-members:
    :content-only:

Pixel types (cpp)
******************

.. doxygenfunction:: compressed::enums::get_type_desc
