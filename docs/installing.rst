..
  Copyright Contributors to the compressed-image project.

.. _installing:

installing
###########

python
*******

There are three packages to choose from, depending on whether you want to use the gpu. All of them install the same
``compressed_image`` module.

.. list-table::
   :header-rows: 1
   :widths: 40 20 40

   * - Package
     - GPU support
     - Requirements
   * - ``pip install compressed-image``
     - None
     - Linux, Windows or macOS
   * - ``pip install compressed-image-cu12``
     - CUDA 12
     - Linux or Windows, NVIDIA driver 525 or newer
   * - ``pip install compressed-image-cu13``
     - CUDA 13
     - Linux or Windows, NVIDIA driver 580 or newer

The gpu packages come with everything they need except for the driver, so you don't have to install CUDA yourself. If
your driver supports both of them pick ``compressed-image-cu13``.

.. warning::

    Only install one of the three at a time, as they overwrite each other. If you want to switch to a different one
    uninstall the old one first.

To find out if the gpu can be used you can run the following, which also tells you what is missing if it can't:

.. code-block:: python

    import compressed_image as compressed

    print(compressed.cuda.report())

c++
****

The C++ library is header-only and requires C++20. The libraries it depends on are included as git submodules, so the
easiest way of using it is to add it to your CMake project as a submodule too:

.. code-block:: bash

    git submodule add https://github.com/EmilDohne/compressed-image thirdparty/compressed-image
    git submodule update --init --recursive

.. code-block:: cmake

    set(CMAKE_CXX_STANDARD 20)

    add_subdirectory(thirdparty/compressed-image)

    add_executable(my_app main.cpp)
    target_link_libraries(my_app PRIVATE compressed_image)

Two of the dependencies are optional and not included:

- `OpenImageIO <https://github.com/AcademySoftwareFoundation/OpenImageIO>`_ is only needed for reading and writing files.
  If you want to use these functions, install it with the package manager of your choice so CMake can find it. Without
  it you can still create images and channels from pixels in memory.
- The `CUDA Toolkit <https://developer.nvidia.com/cuda-toolkit>`_ is only needed for the gpu codecs. These load a few
  libraries at runtime, which you can copy next to your executable with ``compressed_stage_gpu_runtime(my_app)``.

See :ref:`building` for all of the dependencies and CMake options.
