..
  Copyright Contributors to the compressed-image project.

.. _best_practices:

best practices
###############

This page will go over some of the best practices when using the ``compressed-image`` api both when writing your code
in c++ and python. The list is by no means exhaustive but should give some good ideas to base your design decisions
off of.

As always: **don't assume - measure** the performance of your code! This guide is meant to give some guidelines but the performance
of your specific program should be tested


batch modifications where possible
***********************************

This practice applies to all code but it is even more pertinent when using the ``compressed-image`` api. Whenever possible
you should batch your modifications into one operation since de- and re-compressing the data has a non-zero cost which is
greater than if you would have the full image in memory. 

So if you find yourself modifying the same image/channel over and over it is probably best to batch all of these operations
into a single run.

use postprocesses on read (cpp)
********************************

When reading files from disk the cpp api provides ``read_options::postprocess`` allowing you to modify data before it is 
compressed. This allows you to inject some processing that modifies the image which is much more efficient than
later decompressing the image.

The postprocess is best suited for generic processing such as:

- color space conversions
- stat accumulation
- denoising/filtering.
- other generic transforms

Because it operates on the data as it’s being read, this method avoids the cost of decompressing and recompressing later.

.. image:: images/flowchart_read.png
	:width: 400

For an example on how to use it look at :ref:`postprocess`

consider a gpu codec for large images
**************************************

The ``*_gpu`` codecs (see :ref:`in_mem_compression`) hand the compression work to an NVIDIA gpu via nvcomp.
They are always safe to select, with no gpu or CUDA runtime present they fall back to a cpu equivalent
(``zstd_gpu`` to ``zstd``, ``lz4_gpu`` to ``lz4``, and so on), so your code does not need to branch.

In python the gpu path only exists in the ``compressed-image-cu12`` / ``compressed-image-cu13`` packages;
the plain ``compressed-image`` package is the cpu-only build and always takes the fallback (see
:ref:`installing`).

They pay off if you have a discrete GPU that is otherwise sitting idly as gpu compression can achieve much higher
compression ratios at a constant (or reduced) runtime cost.

If you want to know whether the gpu path is actually being taken rather than the fallback, query it up front
with ``compressed::cuda::is_available()`` (or ``compressed::cuda::will_use_gpu(codec)``) in c++ or
``compressed_image.cuda.available()`` in python.

When the answer is "no" and you expected "yes", ``cuda::report()`` / ``compressed_image.cuda.report()`` prints
the whole picture in one block -- which of the runtime, nvcomp or the device is missing, what the driver and
runtime versions are, and which file each library was actually loaded from. That last part is usually the
answer: a second cuda toolkit earlier on the search path, or filter plugins that never made it next to the
binary. A missing filter plugin is worth calling out separately, since it is not an error and shows up only as
a worse compression ratio -- ``cuda.filters_available()`` is the check. See :ref:`gpu_queries`.

prefer lazy channels
*********************

Both the python and cpp api have lazy-channel support via the ``image``/``channel`` ``zeros``, ``zeros_like``, ``full``
and ``full_like`` methods. These lazy channels are the best way of initializing an image if you intend to fill it in chunks
as they are extremely cheap to initialize both in terms of speed and in terms of memory usage.

Have a look at :ref:`lazy_channels` for more details on how to use them

