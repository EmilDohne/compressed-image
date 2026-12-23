"""
Fast, memory-efficient compressed in-memory image storage.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._stubs import *

import importlib
import os
import sys
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent

# Where to look for the extension. This is "lib" for windows wheels and the build directory, and "lib64" for manylinux wheels.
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
        "  If this is an installed package, the install is incomplete, reinstall it."
    )

# Let the extension find the filter plugins, nvcomp and cudart next to it on windows. These are only loaded on first gpu use,
# so the directory has to stay registered.
_dll_directory_cookie = None
if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _dll_directory_cookie = os.add_dll_directory(str(_extension_dir))

if _extension_subdir:
    _extension_module = f"{__name__}.{_extension_subdir}.compressed_image"
else:
    _extension_module = f"{__name__}.compressed_image"

_extension = importlib.import_module(_extension_module)

# The same as `from <extension> import *`.
__all__ = [_name for _name in vars(_extension) if not _name.startswith("_")]
globals().update({_name: getattr(_extension, _name) for _name in __all__})

# Register the submodule so that `import compressed_image.cuda` works.
sys.modules[f"{__name__}.cuda"] = _extension.cuda

from . import _slicing

_slicing.install(_extension.Channel, _extension.Image)
del _slicing

# Only keep the public api in the namespace of the package.
for _name in ("importlib", "os", "sys", "Path", "TYPE_CHECKING", _extension_subdir):
    globals().pop(_name, None)
del _name
