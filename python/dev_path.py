"""Locate a locally built ``compressed_image`` package inside a cmake build tree.

This is developer tooling, not part of the shipped package. ``python/CMakeLists.txt``
stages a fully importable package at ``<build>/python/[<Config>/]compressed_image``;
this module finds that ``<build>/python[/<Config>]`` directory so it can be put on
``sys.path``. It is used by the repo-root ``conftest.py`` and by ``docs/conf.py``.

Load it by path rather than by import, so that ``python/`` never ends up on
``sys.path`` (it holds a ``test`` package that would shadow other things)::

    import importlib.util
    spec = importlib.util.spec_from_file_location("compressed_image_dev_path", path)
    dev_path = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dev_path)
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

#: Build directories we look through, globbed relative to the repository root.
SEARCH_GLOBS = (
    "build/python",          # the layout the docs tell you to use
    "build/*/python",        # cmake -B build/<name>
    "bin-int/*/*/python",    # CMakePresets.json binaryDir
    "out/build/*/python",    # visual studio / cmake tools
    "cmake-build-*/python",  # clion
)

#: Environment variable pointing at a build directory, taking priority over the globs.
BUILD_DIR_ENV_VAR = "COMPRESSED_IMAGE_BUILD_DIR"


def _holds_package(directory: Path) -> bool:
    return (directory / "compressed_image" / "__init__.py").is_file()


def _with_config_subdirs(directory: Path):
    """Yield `directory`, plus its immediate children for multi-config generators.

    Visual Studio & co. nest one level deeper: <build>/python/<Config>/compressed_image.
    """
    yield directory
    if directory.is_dir():
        yield from (child for child in directory.iterdir() if child.is_dir())


def is_installed() -> bool:
    """Whether ``compressed_image`` is already importable as a real package.

    A PEP 420 namespace hit does not count: the repository root contains a
    ``compressed_image/`` directory of C++ headers which otherwise resolves as an
    empty namespace package and would masquerade as an installed module.
    """
    try:
        spec = importlib.util.find_spec("compressed_image")
    except (ImportError, ValueError):
        return False
    return spec is not None and spec.origin is not None


def find_build_package_dir(repo_root):
    """Return the directory to put on ``sys.path``, or ``None`` if there is no build.

    Honours ``COMPRESSED_IMAGE_BUILD_DIR`` (which may name either the build root or
    its ``python`` subdirectory). Otherwise, searches :data:`SEARCH_GLOBS`, newest
    build first.
    """
    repo_root = Path(repo_root)

    override = os.environ.get(BUILD_DIR_ENV_VAR)
    if override:
        base = Path(override).expanduser().resolve()
        for candidate in (*_with_config_subdirs(base / "python"), *_with_config_subdirs(base)):
            if _holds_package(candidate):
                return candidate
        return None

    found = []
    for pattern in SEARCH_GLOBS:
        for directory in repo_root.glob(pattern):
            found.extend(c for c in _with_config_subdirs(directory) if _holds_package(c))

    if not found:
        return None
    found.sort(key=lambda d: (d / "compressed_image").stat().st_mtime, reverse=True)
    return found[0]


def describe_search(repo_root) -> str:
    """Human-readable summary of where we looked, for error messages."""
    override = os.environ.get(BUILD_DIR_ENV_VAR)
    if override:
        return f"{BUILD_DIR_ENV_VAR}={override}"
    return f"relative to {repo_root}: " + ", ".join(SEARCH_GLOBS)
