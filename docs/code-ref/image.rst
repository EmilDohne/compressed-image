..
  Copyright Contributors to the compressed-image project.

.. _compressed_image:

image
########

The ``compressed::image<T>`` is a container of multiple :ref:`channel_struct`, it maps these channels by channel name
and can additionally store arbitrary image metadata. See :ref:`working_with_images` for how to use it.

.. tab:: c++

    .. doxygenstruct:: compressed::image
            :members:
            :undoc-members:

.. tab:: python

    .. autoclass:: compressed_image.Image
        :members:
        :inherited-members:

        .. automethod:: __init__
