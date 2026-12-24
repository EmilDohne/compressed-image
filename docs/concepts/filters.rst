..
  Copyright Contributors to the compressed-image project.

.. _filters:

filters
########

A codec such as ``zstd`` looks for bytes that repeat. The pixels of an image are similar to their neighbors but
rarely equal, so there is not much to find. The library therefore transforms the pixels before it compresses them.
These steps are called filters.

You do not have to choose them. They depend on the type of the pixels, and some are chosen for each chunk by looking at
its data. All of them are lossless and are reverted when you decompress.

What the filters do together
*****************************

Every pixel is replaced by its difference to what its neighbors suggest. Most of these differences are close to 0, so
their high bits are empty and do not have to be stored.

.. raw:: html
    :file: ../images/diagrams/bit_planes.svg

The filters depend on each other. The first ones save little on their own and mostly prepare the data for ``planepack``.

.. raw:: html
    :file: ../images/diagrams/filter_stages.svg

.. raw:: html
    :file: ../images/diagrams/pipelines.svg

The cpu codecs use the same ideas with their own set of filters, see :ref:`cpu_filters`.

The default filters
********************

fmap
=====

The bits of a floating point value do not have the order of the values, as negative ones count backwards. ``fmap``
turns them into integers that do. It works on the bits alone, so NaN, infinity, negative zero and denormals are restored
exactly.

.. raw:: html
    :file: ../images/diagrams/fmap.svg

med
====

``med`` predicts every pixel from the ones on the left (W), above (N) and above on the left (NW). This is the predictor
of JPEG-LS. It follows both horizontal and vertical edges, and continues the slope everywhere else.

.. raw:: html
    :file: ../images/diagrams/med.svg

zigzag and signmag
===================

Small negative numbers have all of their high bits set, which would undo the work of the prediction. Both filters move
the sign to the lowest bit. ``signmag`` also keeps the low bits of a value empty if they were empty before, which is the
case if the data was converted from a smaller type.

.. raw:: html
    :file: ../images/diagrams/sign_folds.svg

hilbert
========

The next filter stores the pixels in groups of 8 and needs as many bits for a group as its largest value does.
``hilbert`` changes the order of the pixels so that a group covers a small block of the image, whose pixels are more
alike than those of a long row.

.. raw:: html
    :file: ../images/diagrams/hilbert.svg

planepack
==========

``planepack`` stores the lowest bit of all values first, then the second lowest and so on, and leaves out the bits that
a group does not use. This already makes the data smaller before the codec sees it. A chunk that would not get smaller
is stored as it is.

.. raw:: html
    :file: ../images/diagrams/planepack.svg

Filters chosen for a chunk
***************************

The gpu codecs look at a few samples of each chunk and replace some of the default filters if that suits the data
better. The choice is stored with the chunk.

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Filter
     - Replaces
     - Used for
   * - ``f2h``
     - ``fmap``
     - float32 data that was converted from float16
   * - ``q255``, ``q65535``
     - ``fmap``
     - Floating point data that was converted from uint8 or uint16, e.g. a JPEG that is read as float32
   * - ``med2``
     - ``med``
     - Mosaics of a camera sensor
   * - no prediction
     - ``med`` and the sign fold
     - Data whose neighbors say nothing about each other, e.g. sensor noise

A chunk in which all pixels have the same value is not compressed at all, only the value is stored.

.. note::

    Pixels that are already in gpu memory are not sampled for ``f2h``, ``q255``, ``q65535`` or a single value. The other
    choices are made on the gpu and always apply.

f2h, q255 and q65535
=====================

Converting a small type to a floating point type spreads its values over many more bits. These filters recognize such
data and number the original values one after the other again.

.. raw:: html
    :file: ../images/diagrams/converted_floats.svg

med2
=====

.. raw:: html
    :file: ../images/diagrams/med2.svg

Other filters
**************

These are not part of the defaults. They can be passed to the compressors in ``compressed::cuda`` directly, which take
a list of filters.

delta and xordelta
===================

.. raw:: html
    :file: ../images/diagrams/neighbor_deltas.svg

``delta`` suits smooth data. ``xordelta`` suits IDs, whose values jump but often share most of their bits.

shuffle, bytedelta and bitshuffle
==================================

.. raw:: html
    :file: ../images/diagrams/shuffles.svg

``bytedelta`` needs ``shuffle`` before it. ``bitshuffle`` is similar to ``planepack`` but keeps the empty bits, so the
size of the data does not change.

.. _cpu_filters:

Filters of the cpu codecs
**************************

The cpu codecs estimate the compressed size of each chunk from 8 samples and use the filters that give the smallest
result. A 2D prediction takes longer to compress and decompress, so it has to be at least 10% smaller than the
alternatives.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - What is stored
     - Typical data
   * - The bits of the difference to the left neighbor
     - Most images
   * - The bits of the difference to the ``med`` prediction
     - Photos and smooth renders
   * - The bits of the difference to the ``med2`` prediction
     - Mosaics of a camera sensor, not with ``blosclz``
   * - The bits of the values
     - Sensor noise
   * - The bytes of the values, like ``shuffle``
     - IDs, masks and cryptomattes, and some noisy floating point data with ``zstd``
