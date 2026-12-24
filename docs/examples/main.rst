..
  Copyright Contributors to the compressed-image project.

.. _examples:

examples
#########

These are complete programs, which you can also find in the ``examples/`` folder of the `github repository
<https://github.com/EmilDohne/compressed-image/tree/master/examples>`_.

:doc:`read_from_file`
    Read an image from disk, go through its chunks and modify the pixels.

:doc:`read_with_postprocess`
    Convert the colors of an image while it is being read, and look up the color space of a file.

:doc:`modifying_image`
    Add a channel to an image, remove one and take one out to use it on its own.

:doc:`lazy_channels`
    Create channels that are mostly empty, and only fill the parts that are needed.

:doc:`gpu_compression`
    Check for a gpu, compress a channel on it and select one of multiple gpus.

.. toctree::
   :hidden:

   read_from_file.rst
   read_with_postprocess.rst
   modifying_image.rst
   lazy_channels.rst
   gpu_compression.rst
