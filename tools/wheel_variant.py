#!/usr/bin/env python3
"""Select which of the three wheel variants a `pip wheel` / cibuildwheel run produces.

The python package is published as three PyPI projects built from this one tree:

    compressed-image        cpu-only; no CUDA toolkit needed to build, no gpu components shipped
    compressed-image-cu12   gpu build against a CUDA 12 toolkit (needs nvidia driver >= 525)
    compressed-image-cu13   gpu build against a CUDA 13 toolkit (needs nvidia driver >= 580)

All three install the same `compressed_image` import package, and the cuNN ones bundle
the CUDA runtime, nvcomp and the filter kernels so nothing but the driver is needed at
runtime (see cmake/setup_cuda.cmake).

PEP 621 does not allow `project.name` to be dynamic, so the name has to be rewritten in
pyproject.toml before the build; everything else the variant needs is passed to cmake as
defines. This script does both:

    python tools/wheel_variant.py cu12            # rewrite pyproject.toml, print the defines
    python tools/wheel_variant.py cu12 --github   # additionally export them to $GITHUB_ENV
    python tools/wheel_variant.py --restore       # put pyproject.toml back

The defines go out as SKBUILD_CMAKE_DEFINE (scikit-build-core reads it from the
environment, semicolon separated), which is how cibuildwheel gets them into the build.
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

# GPU architectures baked into the filter kernels of the shipped wheels. CI runners have
# no GPU so cmake's "native" default is not an option. "all-major" compiles SASS for every
# major architecture the toolkit knows plus PTX for the newest, so the wheel covers every
# card its CUDA major supports and can still JIT on newer ones (cmake/setup_cuda.cmake adds
# sm_75 for CUDA 13, which dropped the sm_70 SASS Turing used to run); the plugins are ~64 KB per
# architecture, so that costs nothing. (A literal list would need semicolons, which the
# semicolon-separated SKBUILD_CMAKE_DEFINE cannot carry.)
_ARCHS = "all-major"

VARIANTS = {
    "cpu": {
        "name": BASE_NAME,
        "defines": {
            "COMPRESSED_IMAGE_GPU_VARIANT": "cpu",
            "COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS": "OFF",
            # Compile against the pinned redistributable headers even if the building machine
            # happens to have a toolkit, so the cpu wheel is the same everywhere.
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
    # newline="" on both ends keeps the file's line endings byte-for-byte, so the rewrite
    # (and the later --restore) never shows up as a spurious diff.
    with open(PYPROJECT, encoding="utf-8", newline="") as handle:
        text = handle.read()
    # Only the first `name = "..."` is the project name; `[tool.*]` tables come later and
    # none of them carry one, but anchor on the [project] table anyway to be safe.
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
