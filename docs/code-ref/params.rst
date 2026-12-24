..
  Copyright Contributors to the compressed-image project.

.. _compression_parameters:

compression parameters
#######################

These are the settings for how an image is compressed and which parts of a file are read. See :ref:`compression_options`
for an explanation of what they do and which ones to choose.

.. tab:: c++

    Everything that compresses pixels takes a ``compressed::params`` as its last argument. Fields that are not set use the
    default of the codec. ``read`` additionally takes a ``compressed::read_options`` before it.

    .. code-block:: cpp

        auto image = compressed::image<float>::read(
            "render.exr",
            {.channel_names = {"R", "G", "B"}},
            {.codec = compressed::enums::codec::zstd_gpu}
        );
        auto mask = compressed::channel<uint8_t>::zeros(1920, 1080, {.codec = compressed::enums::codec::lz4});

    .. doxygenstruct:: compressed::params
        :members:

    .. doxygenstruct:: compressed::read_options
        :members:

    .. doxygenstruct:: compressed::region
        :members:

    .. rubric:: Defaults

    .. doxygenfunction:: compressed::get_codec_defaults

    .. doxygenstruct:: compressed::codec_defaults
        :members:

    .. doxygenvariable:: compressed::s_default_chunk_bytes

    .. doxygenvariable:: compressed::s_default_block_bytes

.. tab:: python

    In python these are keyword arguments, which are listed for each function of :class:`compressed_image.Image` and
    :class:`compressed_image.Channel`. Those that are ``None`` use the default of the codec.

    .. code-block:: python

        image = compressed.Image.read(
            np.float32,
            "render.exr",
            channel_names=["R", "G", "B"],
            codec=compressed.Codec.zstd_gpu,
        )
        mask = compressed.Channel.zeros(np.uint8, 1920, 1080, codec=compressed.Codec.lz4)

    .. autofunction:: compressed_image.get_codec_defaults
