..
  Copyright Contributors to the compressed-image project.

.. _filters:

filters
########

Compression codecs such as ``lz4`` and ``zstd`` work by finding bytes that repeat. This works well for text but not so
well for images, as two neighboring pixels are usually similar but rarely exactly the same. The ``compressed-image``
library therefore first runs the pixels through a number of filters, which bring them into a form that is easier to
compress.

All of this happens automatically and is lossless. When you decompress an image the filters are reverted, and you get
back exactly the pixels you put in. You don't need to know anything on this page to use the library, but if you want to
know what happens to your pixels, or why one image compresses better than another, read on.

How it works
*************

The main idea is to predict each pixel from the ones next to it, and to only store how far off that prediction was. As
neighboring pixels are similar the prediction is usually close, so instead of a large number we only have to store a
small one. Small numbers don't need all of their bits, and leaving out the rest is what saves the memory.

You can see this for a small crop of a render below. Every pixel consists of 8 bits, and each square shows which of the
pixels have one of these bits set. After the prediction there is hardly anything left in the higher bits.

.. raw:: html
    :file: ../images/diagrams/bit_planes.svg

This is done in five steps. The cpu and gpu codecs both go through them in the same order but don't use the same
filters, as what is fast on a gpu isn't necessarily fast on a cpu.

.. raw:: html
    :file: ../images/diagrams/pipelines.svg

The filter at the top of each box is the usual one. The sections below explain each step and when one of the others is
used instead.

How the filters are chosen
***************************

What works well for a photo doesn't necessarily work well for a mask. The library therefore looks at a few samples of
each chunk (see :ref:`in_mem_compression` for what a chunk is) and chooses the filters that suit it best. The choice is
stored together with the chunk, so there is nothing to keep track of when decompressing.

- The **cpu codecs** estimate how large the chunk would become with each of the filters and take the smallest. As
  ``med`` and ``med2`` take a bit longer than the others, they are only used if they are at least 10% better.
- The **gpu codecs** start with the filters shown above and only replace them if the samples show that another one is a
  better fit.
- ``cascaded_gpu`` is the exception. It doesn't use any filters, as it already does something similar on its own.

.. note::

    If your pixels are already in gpu memory (see :ref:`gpu_arrays`) the library doesn't check whether ``f2h``, ``q255``
    or ``q65535`` can be used, as this is done on the cpu.

Step 1: Converting to integers
*******************************

All of the later steps work on integers. Images that already consist of integers skip this step, but floating point
images have to be converted first.

fmap
=====

The bits of a floating point value can simply be read as an integer. For positive values this works well, as a larger
value also gives a larger integer. For negative values it is the other way around, and there is a large jump at 0.

``fmap`` changes the bits such that a larger value always gives a larger integer. There is no rounding involved, so
special values such as NaN, infinity and negative zero are also restored exactly.

.. raw:: html
    :file: ../images/diagrams/fmap.svg

f2h, q255 and q65535
=====================

Images are often read as a larger type than they were saved with, for example a JPEG that is read as ``float32``. Such
an image still only has 256 different values, but as floating point values these are far apart from each other. Even the
smallest possible difference between two pixels then needs a lot of bits.

If a chunk only consists of such values, the gpu codecs number them one after the other instead. The smallest difference
is then 1 again, just like in the original image.

.. raw:: html
    :file: ../images/diagrams/converted_floats.svg

- ``f2h`` is used for ``float32`` images that were converted from ``float16``
- ``q255`` is used for floating point images that were converted from ``uint8``
- ``q65535`` is used for floating point images that were converted from ``uint16``

Step 2: Predicting the pixels
******************************

Each pixel is now predicted from pixels that come before it, and replaced by the difference between the two. When
decompressing, these earlier pixels are already known. The same prediction can therefore be made again, and adding the
difference gives back the original pixel.

med
====

``med`` is what the gpu codecs use by default, and is also how JPEG-LS predicts its pixels. It looks at three neighbors
and uses one of three rules, depending on whether the one in the corner (NW) is larger or smaller than the other two.

.. raw:: html
    :file: ../images/diagrams/med.svg

The first rule continues a gradient. The other two are for edges, where they take the neighbor that is on the same side
of the edge as the pixel.

med2
=====

The sensor of a camera only records a single color per pixel. In raw images that were not converted to RGB yet, the
direct neighbors of a pixel therefore belong to a different color and are not of much use. ``med2`` uses the same rules
as ``med`` but looks two pixels away, where the color is the same.

.. raw:: html
    :file: ../images/diagrams/med2.svg

delta and xordelta
===================

``delta`` predicts that a pixel is the same as the one on its left. This is less accurate than ``med`` but faster on a
cpu, which is why the cpu codecs use it for most images.

``xordelta`` also uses the pixel on the left, but stores which of the bits have changed instead of the difference. This
can be better for IDs, whose values jump around but often share most of their bits. It is not used by default.

.. raw:: html
    :file: ../images/diagrams/neighbor_deltas.svg

No prediction
==============

In very noisy images, such as a single frame of a scientific camera, the neighbors don't tell us anything about a pixel.
Predicting it would only make things worse, so this step and the next one are skipped.

Step 3: Moving the sign
************************

The differences from the last step can also be negative, and small negative numbers are stored with almost all of their
bits set. As an 8-bit integer, -1 has all 8 of them set. We want to leave out the high bits later on, so the sign is
moved to the lowest bit instead.

zigzag and signmag
===================

There are two ways to do this:

- ``zigzag`` counts back and forth between positive and negative numbers, so 0, -1, 1, -2, 2 become 0, 1, 2, 3, 4
- ``signmag`` stores the number without its sign, and adds the sign as the lowest bit

For most images there is little difference between the two. If the image was converted from a smaller type however, the
lowest bits of all differences are 0. ``signmag`` keeps them that way while ``zigzag`` sets them for negative numbers,
as you can see in the lower half below.

.. raw:: html
    :file: ../images/diagrams/sign_folds.svg

``zigzag`` is used for 8-bit integers, ``float16`` and after ``q255`` and ``q65535``. All others use ``signmag``.

Step 4: Reordering the pixels
******************************

The last step packs the pixels in groups of 8, and all pixels of a group get as many bits as the largest one needs. A
single large difference therefore makes the whole group larger, so the pixels of a group should be as similar as
possible.

hilbert
========

If the pixels are stored row by row, a group is a thin strip of 8 pixels. ``hilbert`` stores them along a `Hilbert curve
<https://en.wikipedia.org/wiki/Hilbert_curve>`_ instead, so that a group covers a small block of the image. These pixels
are closer together and usually more similar. Only the gpu codecs do this.

.. raw:: html
    :file: ../images/diagrams/hilbert.svg

Step 5: Packing the bits
*************************

At this point most of the pixels are small numbers whose high bits are 0. The last step stores the bits in a different
order, so that all of these zeros are next to each other.

planepack
==========

``planepack`` is used by the gpu codecs. It doesn't store one pixel after the other but one bit after the other, so
first the lowest bit of all pixels, then the second lowest and so on. For each group of 8 pixels it leaves out the bits
that none of them need.

This already makes the image smaller before the codec has even started. If it wouldn't make a chunk smaller, the chunk
is passed on to the codec without it.

.. raw:: html
    :file: ../images/diagrams/planepack.svg

bitshuffle
===========

``bitshuffle`` stores the bits in the same order as ``planepack`` but doesn't leave any of them out. The size stays the
same, and it is up to the codec to compress the zeros. The cpu codecs store the bits this way.

shuffle and bytedelta
======================

``shuffle`` does the same with whole bytes, so it first stores the first byte of all pixels, then the second and so on.
``bytedelta`` can be used after it, and replaces each byte by the difference to the one before.

.. raw:: html
    :file: ../images/diagrams/shuffles.svg

The cpu codecs use ``shuffle`` for IDs, masks and cryptomattes, where most pixels are exactly the same as their
neighbor. All of the other steps are skipped for these. ``zstd`` also uses it for some of the noisier floating point
images, followed by ``bytedelta``.

How much this saves
********************

Below is the size of the example render, starting with ``zstd`` on its own and then adding the filters of the gpu codecs
one by one. Most of them don't do much by themselves. They prepare the pixels for ``planepack``, which is where it pays
off.

.. raw:: html
    :file: ../images/diagrams/filter_stages.svg

Using your own filters (cpp)
*****************************

The ``image`` and ``channel`` classes always choose the filters for you. If you want to try out a different combination
you can use the gpu compressors directly, which take a list of filters. This compresses a single chunk and needs a gpu.

.. code-block:: cpp

    #include <compressed/cuda/compression.h>

    namespace cuda = compressed::cuda;
    using cuda::enums::filter;

    // The number of pixels in a row is only needed for med, med2 and hilbert.
    const auto context = cuda::make_compression_context<uint32_t>(
        compressed::enums::codec::zstd_gpu,
        cuda::current_device(),
        32768, // block size in bytes
        width
    );

    const cuda::zstd_compressor<uint32_t> compressor;
    const auto chunk = compressor.compress(
        std::span<const uint32_t>(pixels),
        context,
        std::vector<cuda::gpu_filter>{{filter::xordelta}, {filter::shuffle}}
    );
    std::cout << chunk.csize() << '\n';
