#!/usr/bin/env python3
"""
Select which of the three wheel variants a `pip wheel` or cibuildwheel run produces.

The python package is published as three PyPI projects:

    compressed-image        cpu-only, no CUDA toolkit needed to build
    compressed-image-cu12   gpu build against a CUDA 12 toolkit (needs nvidia driver >= 525)
    compressed-image-cu13   gpu build against a CUDA 13 toolkit (needs nvidia driver >= 580)

All three install the same `compressed_image` package. The gpu ones include the CUDA runtime,
nvcomp and the filter kernels, so users only need the driver (see cmake/setup_cuda.cmake).

This script changes the project name in pyproject.toml, which cannot be dynamic, and prints
the cmake defines of the variant:

    python tools/wheel_variant.py cu12            # rewrite pyproject.toml, print the defines
    python tools/wheel_variant.py cu12 --github   # additionally export them to $GITHUB_ENV
    python tools/wheel_variant.py --restore       # put pyproject.toml back

scikit-build-core reads the defines from the environment variable SKBUILD_CMAKE_DEFINE.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"

BASE_NAME = "compressed-image"

# The GPU architectures of the filter kernels. This covers every GPU supported by the CUDA version, and newer ones compile
# the kernels when they are loaded. See cmake/setup_cuda.cmake for what it expands to. A list is not possible here, as
# SKBUILD_CMAKE_DEFINE is separated by semicolons itself.
_ARCHS = "all-major"

VARIANTS = {
    "cpu": {
        "name": BASE_NAME,
        "defines": {
            "COMPRESSED_IMAGE_GPU_VARIANT": "cpu",
            "COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS": "OFF",
            # Always use the downloaded headers, so the wheel does not depend on an installed toolkit.
            "CMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit": "ON",
        },
    },
    "cu12": {
        "name": f"{BASE_NAME}-cu12",
        "defines": {
            "COMPRESSED_IMAGE_GPU_VARIANT": "cu12",
            "COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS": "ON",
            "CMAKE_CUDA_ARCHITECTURES": _ARCHS,
        },
    },
    "cu13": {
        "name": f"{BASE_NAME}-cu13",
        "defines": {
            "COMPRESSED_IMAGE_GPU_VARIANT": "cu13",
            "COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS": "ON",
            "CMAKE_CUDA_ARCHITECTURES": _ARCHS,
        },
    },
}

_NAME_RE = re.compile(r'^(name\s*=\s*")([^"]*)(")\s*$', re.MULTILINE)


def _rewrite_name(new_name: str) -> str:
    # newline="" keeps the line endings of the file.
    with open(PYPROJECT, encoding="utf-8", newline="") as handle:
        text = handle.read()
    project_start = text.index("[project]")
    match = _NAME_RE.search(text, project_start)
    if match is None:
        raise SystemExit("pyproject.toml: could not find the project name")
    old_name = match.group(2)
    text = text[: match.start(2)] + new_name + text[match.end(2) :]
    with open(PYPROJECT, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    return old_name


def _defines_string(defines: dict[str, str]) -> str:
    return ";".join(f"{key}={value}" for key, value in defines.items())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variant", nargs="?", choices=sorted(VARIANTS), help="the wheel variant to select")
    parser.add_argument("--restore", action="store_true", help="restore the base project name in pyproject.toml")
    parser.add_argument("--github", action="store_true", help="also append the defines to $GITHUB_ENV")
    args = parser.parse_args(argv)

    if args.restore:
        old = _rewrite_name(BASE_NAME)
        print(f"pyproject.toml: name {old!r} -> {BASE_NAME!r}")
        return 0
    if args.variant is None:
        parser.error("a variant (or --restore) is required")

    spec = VARIANTS[args.variant]
    old = _rewrite_name(spec["name"])
    defines = _defines_string(spec["defines"])
    print(f"pyproject.toml: name {old!r} -> {spec['name']!r}")
    print(f"SKBUILD_CMAKE_DEFINE={defines}")

    if args.github:
        github_env = os.environ.get("GITHUB_ENV")
        if not github_env:
            raise SystemExit("--github given but GITHUB_ENV is not set")
        with open(github_env, "a", encoding="utf-8") as handle:
            handle.write(f"SKBUILD_CMAKE_DEFINE={defines}\n")
            handle.write(f"COMPRESSED_IMAGE_WHEEL_VARIANT={args.variant}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
