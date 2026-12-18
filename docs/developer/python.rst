..
  Copyright Contributors to the compressed-image project.

.. _python_bindings:

python bindings
#######################

This document will cover the basic steps for building the python bindings, executing the tests and building the wheels that are distributed from scratch.

This documentation is aimed at developers trying to modify, extend or fix the python bindings. Users trying to use them should install these via pip instead,
see :ref:`installing` for the cpu / cuda flavours.

Building the python bindings
*****************************

The python bindings are built by CMake using pybind11. To enable building of the python bindings make sure to specify the ``-DCOMPRESSED_IMAGE_BUILD_PYTHON=ON`` flag. 

If you additionally want to build the dependencies (openimageio) you should also specify the ``-DCOMPRESSED_IMAGE_USE_VCPKG=ON`` flag. 
Otherwise it is your responsibility to provide a working version of these dependencies visible through ``find_package``

Build steps
============

.. note::

    As these steps are cmake based they will work cross-platform.

``cd <dir/to/compressed-image>``

``cmake -DCMAKE_BUILD_TYPE=Release -DCOMPRESSED_IMAGE_BUILD_PYTHON=ON -DCOMPRESSED_IMAGE_USE_VCPKG=ON -B build -S .``

``cmake --build build``

This takes care of configuring the cmake project (the first command) and then building the output dir ``build``

Once this is done, the build assembles a complete, importable package inside the build tree,
mirroring the layout of the installed wheel:

.. code-block:: none

    compressed-image/
        build/
            python/
                compressed_image/
                    __init__.py
                    py.typed
                    _stubs/
                    lib/
                        compressed_image.cpxxx-os_xxxxx.pyd/so/dylib
                        compressed_xxx_plugin.dll/so       (if the cuda filter kernels are enabled)
                        nvcomp64_5.dll / libnvcomp.so

Everything the module loads at runtime - the cuda filter plugins and the nvcomp
redistributable, both of which are opened by bare filename - is copied in next to the
extension, so nothing has to be assembled by hand.

.. note::

    Multi-config generators (Visual Studio) nest one level deeper:
    ``build/python/<Config>/compressed_image/...``

The only thing that needs to be on ``sys.path`` is the ``build/python`` directory.

Testing the python bindings
=============================

Testing of the python bindings is done via `pytest <https://pypi.org/project/pytest/>`_. Run it
from the root of the repository:

- ``cd <dir/to/compressed-image>``
- ``pytest python/test``

That is the whole procedure - no copying files around, and nothing to redo after a rebuild. A
``conftest.py`` at the root of the repository locates the newest local build tree and puts it on
``sys.path`` for you. It searches ``build/python``, ``build/*/python``, ``bin-int/*/*/python``
(what the cmake presets produce), ``out/build/*/python`` and ``cmake-build-*/python``.

If your build directory is somewhere else, point at it explicitly:

- Windows (PowerShell): ``$env:COMPRESSED_IMAGE_BUILD_DIR = "<dir/to/build>"``
- macOS / Linux: ``export COMPRESSED_IMAGE_BUILD_DIR=<dir/to/build>``

.. note::

    If ``compressed-image`` is pip-installed in the active environment, the conftest leaves it
    alone and the tests run against the installed package - which is what lets cibuildwheel test
    the wheel it just built. Setting ``COMPRESSED_IMAGE_BUILD_DIR`` overrides that and forces the
    build tree to be used.

This will now run the test suite and you should be good to go!

Whenever you change something you may either need to run the build commands above (if you changed the cpp source code) or just rerun pytest if you only changed the test suite. Good luck! 

Running the examples or a REPL against your build
==================================================

The ``conftest.py`` above only applies to pytest. To use your build from a plain script or an
interactive session, put the same directory on ``PYTHONPATH``:

- Windows (PowerShell): ``$env:PYTHONPATH = "build/python"``
- macOS / Linux: ``export PYTHONPATH=build/python``

``python examples/lazy_channels/main.py`` and friends then run against your build.

.. warning::

    Do not rely on running ``python`` from the root of the repository without either of these.
    The repository contains a ``compressed_image/`` directory of C++ headers which python will
    happily treat as an empty namespace package, giving confusing ``AttributeError``\ s rather
    than a clean import failure.

Building the wheel
*****************************

Sometimes it is helpful to build the wheel locally when trying to see how the package would be installed for users.

For building wheels the process is quite similar to the build but even easier!

``cd <dir/to/compressed-image>``

``py -m pip install cibuildwheel`` (if not already done)

``py tools/wheel_variant.py cpu`` (or ``cu12`` / ``cu13``, see below)

``cibuildwheel``

The wheels are published as three PyPI projects - ``compressed-image`` (cpu only), ``compressed-image-cu12`` and
``compressed-image-cu13`` - built from this one tree. ``tools/wheel_variant.py`` selects which one a build produces:
it rewrites the project name in ``pyproject.toml`` (PEP 621 does not allow it to be dynamic) and prints the
``SKBUILD_CMAKE_DEFINE`` environment variable that has to be set for the build (the gpu variant, the CUDA
architectures). A ``cu12`` / ``cu13`` build needs that CUDA toolkit installed; the ``cpu`` one needs none. Run
``py tools/wheel_variant.py --restore`` afterwards to put ``pyproject.toml`` back. ``.github/workflows/cmake-wheels.yml``
is the reference for the whole procedure including the toolkit installs.

Now you should see a build being kicked off, this will likely take some time especially since the dependencies need to be downloaded and built, this could take up to 10-15 minutes so please stand by!

Once the build is done, you should have a ``wheelhouse`` folder that was created in the root of the project. In there there should be a ``compressed_image-x.x.x-cpxxx-cpxxx-xxx_xxxxx.whl`` which is your wheel (the x's denote variables)

.. note::

    You may notice this kicking off the wheel building for all supported Python versions. To limit this and build for a specific version, you can set the CIBW_BUILD environment variable:
    
    Windows (PowerShell):

    - ``$env:CIBW_BUILD = "cp312-*"``
    
    macOS / Linux (bash/zsh):

    - ``export CIBW_BUILD="cp312-*"``
    
    Where ``cp312`` would be replaced by the version you wish to build for such as `cp313`

Installing the wheel
=====================

For installing the built wheel you can use pip or your preferred package manager by running

``py -m pip install compressed_image-x.x.x-cpxxx-cpxxx-xxx_xxxxx.whl``

This ideally should be done in a venv to isolate the built dependency.

Building the sdist
*****************************

Similar to the wheel building, it can be very handy to build the sdist as well (source distribution) to see what users would receive if they build from scratch.

``cd <dir/to/compressed-image>``

``py -m pip install build`` (if not already done)

``py -m build . --sdist``

Once the build is done you should have a ``dist`` folder that was created in the root of the project. In there there should be a ``compressed_image-x.x.x.tar.gz`` which is your source dist (the x's denote variables)
