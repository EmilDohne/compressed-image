..
  Copyright Contributors to the compressed-image project.

.. _in_mem_compression:

in-memory compression
#######################

The ``compressed-image`` project uses lossless in-memory compression to make handling large amounts of data more manageable
both in memory-constrained environments and also in systems with abundant memory.

It does this by using fast, lossless compression codecs to achieve moderate compression ratios while not compromising on
performance. In some cases even outperforming uncompressed operations due to limiting memory allocation (see :ref:`benchmarks`
for more information).

The compressed data is stored as a 3-dimensional ndarray that descends as follows

.. raw:: html
    :file: ../images/diagrams/layout.svg

- channel
- chunk
- block

where a ``block`` is the unit being compressed, this is typically quite small, 16-128KB by default depending on the codec (see
``compressed::get_codec_defaults``). A ``chunk`` is the
highest level that is transparent to the user, this is the container that you as a user would set. While a channel contains
all the ``chunks`` for a single channel.

This compression/decompression logic is handled by one of two back-ends, selected by the codec you pick:
`c-blosc2 <https://github.com/Blosc/c-blosc2>`_ for the cpu codecs and
`nvcomp <https://developer.nvidia.com/nvcomp>`_ (CUDA) for the ``*_gpu`` codecs. The chunk/block layout
described above is the same either way, so the choice of back-end is transparent to your code.

Before they are compressed, the pixels pass through a number of :ref:`filters` that make them easier to compress. For
the options you can set see :ref:`compression_options`.


Compression codecs
*******************

The ``compressed-image`` api exposes the following compression codecs. The ``*_gpu`` codecs require an NVIDIA
gpu and the CUDA runtime, but **fall back gracefully to a cpu equivalent** when neither is available, so they
are always safe to select. See :ref:`gpu` for how they work, :ref:`best_practices` for guidance on when a gpu codec is worth reaching for,
and :ref:`gpu_queries` for how to check up front whether the gpu path will be taken.

cpu codecs
===========

- ``blosclz``
	- Custom flavor of lz (Lempel-Ziv) based on FastLZ.
- ``lz4`` 
	- LZ4 is a compression algorithm optimized for encoding/decoding speed with moderate compression ratios. This is the
	  default used by the ``compressed-image`` api (but that is user configurable)
- ``lz4hc``
	- This compression codec is an extension of ``lz4`` trying to squeeze more compression out of the data at a lower compression
	  speed but matching ``lz4`` in decompression speed.
- ``zstd``
	- Unlike the other codecs mentioned here, zstd optimizes for compression ratio, trading off speed. This should be used
	  when in a heavily memory-constrained environment where performance is less important. You can expect
	  ~5-10x compression ratios at low-moderate compression/decompression speed.

gpu codecs
===========

- ``lz4_gpu``
	- GPU variant of ``lz4``, higher throughput than the cpu implementation. Falls back to ``lz4``.
- ``snappy_gpu``
	- GPU variant of ``snappy``, fast with moderate compression ratios. Falls back to ``lz4``.
- ``zstd_gpu``
	- GPU variant of ``zstd``, higher throughput than the cpu implementation. Falls back to ``zstd``.
- ``deflate_gpu``
	- GPU variant of deflate. Falls back to ``zstd``.
- ``gdeflate_gpu``
	- A bit-swizzled variant of deflate, optimized for gpu throughput. Falls back to ``zstd``.
- ``cascaded_gpu``
	- A scheme built from several simple ones (run-length encoding, bitpacking and delta). Strong on
	  piecewise-constant data such as id or mask channels. Falls back to ``lz4``.

Blocks and Chunks
*******************

While going through the ``compressed::image`` and ``compressed::channel`` methods you will often see a mention of **blocks** 
and **chunks**.

As hinted above, these are small sub-buffers in the larger compressed channel. Only the chunks are exposed while the blocks
are an internal implementation detail allowing for parallelization over blocks within chunks.

Typically, you will not have to tweak either the block or chunk size as it has been tweaked to work well across a variety 
of images. But as always, measure, don't rely on intuition!

Lossy Compression
*******************

The ``compressed-image`` api does not currently support lossy compression as the goal is to provide a 1-to-1 interface 
between the uncompressed and compressed data, allowing for frequent de- and re-compression.

If you feel like a compression codec is missing, please don't hesitate to create an issue on the github page for it.