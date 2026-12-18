"""Make a locally built ``compressed_image`` importable to the test suite.

Without this, ``pytest python/test`` only worked if you first copied the built
extension and its dlls next to the tests by hand, and repeated that after every
rebuild. ``python/CMakeLists.txt`` now stages a complete package inside the build
tree; all that is left is to put it on ``sys.path``.

This lives at the repository root rather than in ``python/test`` because pytest
collects conftest files from the rootdir (fixed here by ``pyproject.toml``) down to
the test file, so one file covers ``pytest``, ``pytest python/test`` and
``cd python/test && pytest`` alike.

No-op when compressed_image is already installed, which is what keeps cibuildwheel's
``python -m pytest {project}/python/test`` testing the wheel it just built. Set
``COMPRESSED_IMAGE_BUILD_DIR`` to force a particular build tree anyway.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent


def _load_dev_path():
    path = _REPO_ROOT / "python" / "dev_path.py"
    spec = importlib.util.spec_from_file_location("compressed_image_dev_path", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_dev_path = _load_dev_path()

# An explicit build dir wins over an installed wheel, so you can test your build tree
# on a machine that also has the released package installed.
_override = os.environ.get(_dev_path.BUILD_DIR_ENV_VAR)
if _override or not _dev_path.is_installed():
    _package_dir = _dev_path.find_build_package_dir(_REPO_ROOT)
    if _package_dir is None:
        _hint = (
            f"{_dev_path.BUILD_DIR_ENV_VAR} points at a directory that holds no built package."
            if _override
            else f"Alternatively set {_dev_path.BUILD_DIR_ENV_VAR}=<your-build-dir>, "
                 "or `pip install compressed-image`."
        )
        raise pytest.UsageError(
            "compressed_image is neither installed nor present in a local cmake build tree.\n"
            "Build it with:\n"
            "  cmake -B build -S . -DCOMPRESSED_IMAGE_BUILD_PYTHON=ON -DCOMPRESSED_IMAGE_USE_VCPKG=ON\n"
            "  cmake --build build --target compressed_image_py\n"
            f"Searched {_dev_path.describe_search(_REPO_ROOT)}\n" + _hint
        )
    sys.path.insert(0, str(_package_dir))
