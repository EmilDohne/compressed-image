..
  Copyright Contributors to the compressed-image project.

.. _in_mem_compression:

in-memory compression
#######################

The ``compressed-image`` project uses lossless in-memory compression to make handling large amounts of data more
manageable both in memory-constrained environments and also in systems with abundant memory.

It does this by using fast, lossless compression codecs to achieve moderate compression ratios while not compromising on
performance. In some cases it even outperforms uncompressed operations, as less memory has to be allocated (see
:ref:`benchmarks` for more information).

This page explains how an image is stored and which codecs there are. For the options you can set when compressing an
image see :ref:`compression_options`, and for what happens to the pixels before they get to the codec see
:ref:`filters`.

Channels, chunks and blocks
****************************

An image is split up in three steps:

- Each **channel** is stored on its own
- A channel consists of one or more **chunks**, by default 16 MB in size for the cpu codecs and 1 MB for most gpu
  codecs. These are what you read and modify, and only the chunks you need are decompressed.
- A chunk consists of multiple **blocks**, by default 16 to 128 KB in size. These are what is actually compressed, and
  allow for a chunk to be compressed by multiple threads at once. They are an implementation detail, so you can't access
  them.

.. raw:: html
    :file: ../images/diagrams/layout.svg

A chunk holds a number of whole scanlines, so the size you choose is rounded down to the next full scanline. On an image
this looks like this:

.. image:: ../images/chunked_image.jpg
    :alt: Illustration of an image that is split into chunks of whole scanlines.

This means that if you want to access a vertical slice of an image, you have to decompress all of its chunks. If you do
this a lot you can store the image in :ref:`tiles <tiles>` instead.

Choosing the sizes
===================

Typically, you will not have to change the chunk or block size, as the defaults of each codec have been tweaked to work
well across a variety of images. You can look these up with ``get_codec_defaults``. If you do want to change them, keep
the following in mind:

- If you mostly read small parts of an image, smaller chunks mean that less has to be decompressed
- For the cpu codecs a block should roughly fit into the L1 or L2 cache of your cpu

As always, measure and don't rely on intuition!

Compression codecs
*******************

The ``compressed-image`` api exposes the following compression codecs. If you are not sure which one to use, have a look
at :ref:`choosing_a_codec`.

cpu codecs
===========

``blosclz``
    Custom flavor of lz (Lempel-Ziv) based on FastLZ.

``lz4``
    LZ4 is a compression algorithm optimized for encoding/decoding speed with moderate compression ratios. This is
    the default used by the ``compressed-image`` api (but that is user configurable)

``lz4hc``
    This compression codec is an extension of ``lz4`` trying to squeeze more compression out of the data at a lower
    compression speed but matching ``lz4`` in decompression speed.

``zstd``
    Unlike the other codecs mentioned here, zstd optimizes for compression ratio, trading off speed. This should be
    used when in a heavily memory-constrained environment where performance is less important. You can expect ~5-10x
    compression ratios at low-moderate compression/decompression speed, or more for images with large empty areas.

gpu codecs
===========

These need an NVIDIA gpu, but are always safe to select as a similar cpu codec is used if there is none. See :ref:`gpu`
for when they are worth using and how to set them up.

``lz4_gpu``
    GPU variant of ``lz4``, higher throughput than the cpu implementation.

``snappy_gpu``
    GPU variant of ``snappy``, fast with moderate compression ratios.

``zstd_gpu``
    GPU variant of ``zstd``, higher throughput than the cpu implementation.

``deflate_gpu``
    GPU variant of deflate.

``gdeflate_gpu``
    A bit-swizzled variant of deflate, optimized for gpu throughput.

``cascaded_gpu``
    A scheme built from several simple ones (run-length encoding, bitpacking and delta). Strong on
    piecewise-constant data such as id or mask channels.

Lossy compression
*******************

The ``compressed-image`` api does not currently support lossy compression as the goal is to provide a 1-to-1 interface 
between the uncompressed and compressed data, allowing for frequent de- and re-compression.

If you feel like a compression codec is missing, please don't hesitate to create an issue on the github page for it.
