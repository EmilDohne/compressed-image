..
  Copyright Contributors to the compressed-image project.

.. _building:

building
#######################

Despite the C++ api being header-only, the ``compressed-image`` library is frequently built and tested as part of
the github CI. Note that the optional CUDA filter kernels are compiled into a shared library rather than being
header-only, see ``COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS`` under :ref:`configurable_options`.

The benchmarks, tests and examples compile using the typical cmake commands (``cmake -S .``; ``cmake --build build``) as long
as these are enabled with :ref:`configurable_options`.

dependencies
*************

- `c-blosc2 <https://github.com/Blosc/c-blosc2>`_ >= 2.17.0 for compression/decompression
	- included as git submodule, built automatically
- `OpenImageIO <https://github.com/AcademySoftwareFoundation/OpenImageIO>`_ [optional, required for py bindings] >= 3.0.9.1 for reading files from disk, if compiled without this the read functions are unavailable
	- either built via ``vcpkg`` or has to be provided during configure via a system library. ``vcpkg.json``
	  pins the version to ``3.0.9.1``.
- `nlohmann json <https://github.com/nlohmann/json>`_ >= 3.11.2 for metadata storage
	- included as git submodule, built automatically
- `pybind11 <https://github.com/pybind/pybind11>`_ [optional, required for py bindings] >= 2.11.0 for building and binding to python
	- included as git submodule, built automatically
- `pybind11_image_util <https://github.com/EmilDohne/pybind11_image_util>`_ [optional, required for py bindings] ``HEAD`` for binding between ``numpy.ndarray`` and ``std::vector`` without the boilerplate
	- included as git submodule, built automatically
- `pybind11_json <https://github.com/pybind/pybind11_json>`_ [optional, required for py bindings] >= 0.2.4 for binding the nlohmann json library to python
	- included as git submodule, built automatically
- `spdlog <https://github.com/gabime/spdlog>`_ for logging
	- included as git submodule, built automatically
- `thread-pool <https://github.com/bshoshany/thread-pool>`_ for the internal thread pool used during read/write
	- included as git submodule, built automatically
- `CUDA Toolkit <https://developer.nvidia.com/cuda-toolkit>`_ [optional] 12 or 13 for the gpu codecs and filter kernels
	- has to be installed on the system, see ``COMPRESSED_IMAGE_GPU_VARIANT`` below. Without it the library still
	  builds (the cpu variant, the CUDA runtime *headers* it needs to compile are downloaded automatically) and the
	  gpu codecs fall back to their cpu equivalents.
- `nvcomp <https://developer.nvidia.com/nvcomp>`_ [optional] for the gpu compression codecs
	- downloaded automatically as an nvidia redistributable during configure, see ``COMPRESSED_IMAGE_NVCOMP_VERSION`` below.
- `doctest <https://github.com/doctest/doctest>`_ [optional] >= 2.4.11 for generating the test suite
	- included as git submodule, built automatically
- `google benchmark <https://github.com/google/benchmark>`_ [optional] > 1.9.1 for generating the benchmark suite
	- included as git submodule, built automatically

.. note:: 

	If you wish to simply 'fire and forget' the build without handling any of these dependencies, enable the ``COMPRESSED_IMAGE_USE_VCPKG``
	cmake flag which will automatically build the dependencies for you.

compiler flags
***************

``compressed-image`` supports being built under extended warnings/error levels without issues, here are the flags supported across the different
compilers:

gcc
====

- ``-Wall``
- ``-Werror``
- ``-Wextra``

msvc
=====

- ``/W4``
- ``/WX``
- ``/w44062`` - enum is not handled
- ``/w44464`` - relative include path includes '..'
- ``/w45264`` - ``const`` variable is not used.

clang
======

- ``-Wall``
- ``-Werror``
- ``-Wextra``

If you notice builds failing with any of these compiler flags please report it as `an issue <https://github.com/EmilDohne/compressed-image/issues>`_.

.. _configurable_options:

configurable options
*********************

The ``compressed-image`` api comes with a couple of configurable options for enabling/disabling certain features.

- ``COMPRESSED_DETERMINE_MAIN_PROJECT``- Default ON - A utility flag that enables the use of cmake to determine if we are currently compiling as the main project, automatically enables other flags.
- ``COMPRESSED_IMAGE_USE_VCPKG`` - Default OFF -  Whether to use vcpkg for installing non-submodule thirdparty dependencies (OpenImageIO)
- ``COMPRESSED_IMAGE_BUILD_TESTS`` - Default OFF - Whether to build the test suite
- ``COMPRESSED_IMAGE_BUILD_EXAMPLES``- Default OFF -  Whether to build the examples. Those that read an image from a file are left out without OpenImageIO
- ``COMPRESSED_IMAGE_BUILD_PYTHON`` - Default OFF -  Whether to build the python bindings
- ``COMPRESSED_IMAGE_BUILD_DOCS`` - Default OFF -  Whether to build the documentation locally, requires the python bindings.
- ``COMPRESSED_IMAGE_BUILD_BENCHMARKS`` - Default OFF -  Whether to build the benchmarks
- ``COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS`` - Default **ON** - Whether to compile the CUDA filter kernels that run prior to compression/decompression. Requires nvcc and is always off for the ``cpu`` variant.
- ``COMPRESSED_IMAGE_GPU_VARIANT`` - Default ``AUTO`` - Which gpu variant to build: ``cpu`` (no toolkit needed, no gpu components shipped), ``cu12`` or ``cu13`` (requires a matching toolkit and ships that toolkit's cudart, nvcomp and the filter kernels next to the binaries). ``AUTO`` picks ``cu<major>`` of an installed toolkit, else ``cpu``. Only the CUDA major the build compiled against is ever loaded at runtime, so a ``cu12`` build ignores a ``cudart64_13.dll`` on the path.
- ``CMAKE_CUDA_ARCHITECTURES`` - Default ``native`` - GPU architectures for the filter kernels. On a machine without a GPU (CI) pass an explicit list or ``all-major``.
- ``COMPRESSED_IMAGE_NVCOMP_VERSION`` - Default ``AUTO`` - The nvcomp redistributable version to fetch. ``AUTO`` picks a version matching the CUDA major.
- ``COMPRESSED_IMAGE_EXTENDED_WARNINGS`` - Default OFF -  Whether to enable the extended warnings as shown above as `INTERFACE` options, this should only be enabled when your project also compiles under these flags.