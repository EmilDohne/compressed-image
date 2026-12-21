"""compressed-image - fast, memory-efficient compressed in-memory image storage."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._stubs import *

import importlib
import os
import sys
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent

# Where the compiled extension may live, in priority order:
#   "lib"   -> CMAKE_INSTALL_LIBDIR on windows/debian wheels, and the local build tree
#   "lib64" -> CMAKE_INSTALL_LIBDIR on the manylinux wheels
#   ""      -> flat layout, extension sitting right next to this file
_EXTENSION_SUBDIRS = ("lib", "lib64", "")
_EXTENSION_SUFFIXES = (".pyd", ".so", ".dylib")


def _find_extension_dir():
    """Locate the subdirectory holding the compiled extension module.

    Returns a (directory, subdir_name) pair, or (None, None) if nothing was found.
    """
    for subdir in _EXTENSION_SUBDIRS:
        directory = _PACKAGE_DIR / subdir if subdir else _PACKAGE_DIR
        if not directory.is_dir():
            continue
        for entry in os.listdir(directory):
            # e.g. compressed_image.cp313-win_amd64.pyd
            #      compressed_image.cpython-313-x86_64-linux-gnu.so
            if entry.split(".", 1)[0] == "compressed_image" and entry.endswith(_EXTENSION_SUFFIXES):
                return directory, subdir
    return None, None


_extension_dir, _extension_subdir = _find_extension_dir()
if _extension_dir is None:
    _searched = ", ".join(str(_PACKAGE_DIR / sub if sub else _PACKAGE_DIR) for sub in _EXTENSION_SUBDIRS)
    raise ImportError(
        "compressed_image: could not locate the compiled extension module.\n"
        f"  Searched: {_searched}\n"
        "  If this is a local cmake build tree, build the 'compressed_image_py' target.\n"
        "  If this is an installed package, the install is incomplete - reinstall it."
    )

# On windows the cuda filter plugins and nvcomp are opened by bare name from inside the
# extension (see compressed/cuda/hooks/proc_util.h). The loader's "application directory" there is
# python.exe's, not this package's, so the directory holding them has to be registered
# explicitly. proc_util.h loads with LOAD_LIBRARY_SEARCH_DEFAULT_DIRS precisely so that the
# directory registered here is part of the search - a plain LoadLibrary would ignore it.
#
# The cookie is kept alive for the lifetime of the process on purpose: the plugins are
# loaded lazily on first gpu use, long after import, and closing the cookie would
# un-register the directory again.
_dll_directory_cookie = None
if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _dll_directory_cookie = os.add_dll_directory(str(_extension_dir))

if _extension_subdir:
    # `lib`/`lib64` carry no __init__.py and resolve as a namespace portion inside this
    # package, which is what the previous `from .lib.compressed_image import *` relied on.
    _extension_module = f"{__name__}.{_extension_subdir}.compressed_image"
else:
    _extension_module = f"{__name__}.compressed_image"

_extension = importlib.import_module(_extension_module)

# Mirror `from <extension> import *`.
__all__ = [_name for _name in vars(_extension) if not _name.startswith("_")]
globals().update({_name: getattr(_extension, _name) for _name in __all__})

# `cuda` is a pybind11 submodule: a real module object, but one that lives as an attribute of
# the extension rather than as a file on disk. Registering it under this package's name is what
# makes `import compressed_image.cuda` and `from compressed_image.cuda import available` work
# rather than only attribute access on an already-imported `compressed_image`.
sys.modules[f"{__name__}.cuda"] = _extension.cuda

from . import _slicing

_slicing.install(_extension.Channel, _extension.Image)
del _slicing

# Keep the package namespace to just the public api. Everything above is import-time
# scaffolding, and `lib`/`lib64` is the private directory the extension happens to live in -
# none of it is part of what `compressed_image.` should offer on tab-completion.
#
# This only unbinds the attributes; the modules themselves stay in sys.modules, so
# `import compressed_image.lib.compressed_image` still resolves. Reaching it as an attribute
# of this package (`compressed_image.lib`) does not - deliberately, it is an internal layout
# detail that differs between the wheels and a local build.
for _name in ("importlib", "os", "sys", "Path", "TYPE_CHECKING", _extension_subdir):
    globals().pop(_name, None)
del _name
