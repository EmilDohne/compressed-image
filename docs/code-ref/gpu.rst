..
  Copyright Contributors to the compressed-image project.

.. _gpu_reference:

gpu
####

In C++ everything on this page is part of the ``compressed::cuda`` namespace, and in python of the
``compressed_image.cuda`` module. See :ref:`gpu` for how to use the gpu codecs.

.. _gpu_queries:

Querying the gpu
*****************

These functions tell you whether the gpu codecs run on the gpu or use a cpu codec instead, see :ref:`gpu_fallback` for
when that happens. If you are not sure why the gpu isn't being used start with ``report``, which contains most of the
others.

.. tab:: c++

    .. doxygenfunction:: compressed::cuda::build_variant

    .. doxygenfunction:: compressed::cuda::build_has_gpu_support

    .. doxygenfunction:: compressed::cuda::is_available

    .. doxygenfunction:: compressed::cuda::unavailable_reason

    .. doxygenfunction:: compressed::cuda::will_use_gpu

    .. doxygenfunction:: compressed::cuda::report

    .. rubric:: Devices

    .. doxygenfunction:: compressed::cuda::has_devices

    .. doxygenfunction:: compressed::cuda::device_count

    .. doxygenfunction:: compressed::cuda::current_device

    .. doxygenfunction:: compressed::cuda::set_device

    .. doxygenstruct:: compressed::cuda::device_info
        :members:
        :undoc-members:

    .. doxygenfunction:: compressed::cuda::describe_device

    .. doxygenfunction:: compressed::cuda::describe_devices

    .. doxygenfunction:: compressed::cuda::devices

    .. doxygenfunction:: compressed::cuda::device_names

    .. doxygenfunction:: compressed::cuda::memory_info()

    .. doxygenfunction:: compressed::cuda::memory_info(const int)

    .. doxygenstruct:: compressed::cuda::device_guard
        :members:

    .. rubric:: Versions and provenance

    .. doxygenfunction:: compressed::cuda::runtime_version

    .. doxygenfunction:: compressed::cuda::driver_version

    .. doxygenfunction:: compressed::cuda::driver_too_old

    .. doxygenfunction:: compressed::cuda::nvcomp_version

    .. doxygenfunction:: compressed::cuda::filters_available

    .. doxygenfunction:: compressed::cuda::library_paths

.. tab:: python

    .. automodule:: compressed_image.cuda
        :members:
        :member-order: bysource

.. _gpu_settings_reference:

Settings
*********

See :ref:`gpu_settings` for what these do. In python they are part of the module above.

.. doxygenstruct:: compressed::cuda::gpu_settings
    :members:

.. doxygenfunction:: compressed::cuda::get_gpu_settings

.. doxygenfunction:: compressed::cuda::set_gpu_settings

Pixels in gpu memory (cpp)
***************************

This is how you pass pixels that are in gpu memory to an image or channel, see :ref:`gpu_arrays`.

.. doxygenstruct:: compressed::cuda::device_span
    :members:

Exceptions (cpp)
*****************

These are thrown when the CUDA or nvcomp libraries are present but cannot be loaded. Catch them if you want to
distinguish a broken CUDA installation from a machine without a gpu, which is not an error.

.. doxygenclass:: compressed::cuda::library_not_found
    :members:
    :undoc-members:

.. doxygenclass:: compressed::cuda::symbol_not_found
    :members:
    :undoc-members:
