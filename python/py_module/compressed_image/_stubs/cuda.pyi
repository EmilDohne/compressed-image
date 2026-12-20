"""Type stubs for the ``compressed_image.cuda`` submodule.

The submodule is created by pybind11 (``python/bindings/bind_cuda.h``) and therefore has no
source file of its own; ``compressed_image/__init__.py`` registers it in ``sys.modules`` so it
can be imported like an ordinary submodule.
"""

from __future__ import annotations

import types
import typing

from ._compressed_image import Codec

__all__ = [
    'DeviceProperties',
    'device',
    'build_variant',
    'available',
    'unavailable_reason',
    'will_use_gpu',
    'device_count',
    'current_device',
    'set_device',
    'device_names',
    'name',
    'properties',
    'devices',
    'memory_info',
    'runtime_version',
    'driver_version',
    'nvcomp_version',
    'filters_available',
    'library_paths',
    'report',
    'GpuSettings',
    'get_gpu_settings',
    'set_gpu_settings',
]


class DeviceProperties:
    """A flattened summary of one CUDA device."""

    @property
    def index(self) -> int:
        """The device index, as passed to :func:`set_device`."""

    @property
    def name(self) -> str:
        """Marketing name, e.g. 'NVIDIA GeForce RTX 5080'."""

    @property
    def pci_bus_id(self) -> str:
        """domain:bus:device, stable across reboots."""

    @property
    def compute_capability(self) -> tuple[int, int]:
        """(major, minor) compute capability."""

    @property
    def total_memory(self) -> int:
        """Total device memory in bytes."""

    @property
    def multiprocessor_count(self) -> int:
        """The number of streaming multiprocessors."""

    @property
    def memory_bus_width(self) -> int:
        """Global memory bus width in bits."""

    @property
    def memory_clock_rate(self) -> int:
        """Peak memory clock in kHz."""

    @property
    def l2_cache_size(self) -> int:
        """L2 cache size in bytes."""

    @property
    def integrated(self) -> bool:
        """Whether the gpu shares its memory with the host."""

    def __repr__(self) -> str:
        ...


class device:
    """Context manager making `index` the active CUDA device for a ``with`` block."""

    def __init__(self, index: typing.SupportsInt) -> None:
        ...

    def __enter__(self) -> int:
        ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> bool:
        ...

    def __repr__(self) -> str:
        ...


def build_variant() -> str:
    """
    Which gpu variant of compressed-image this is: ``'cpu'``, ``'cu12'`` or ``'cu13'``.

    The ``compressed-image`` package is the cpu-only build and never uses the gpu; the
    ``compressed-image-cu12`` / ``compressed-image-cu13`` packages ship the CUDA runtime, nvcomp and
    the filter kernels and need nothing but an nvidia driver new enough for that CUDA version.
    """
    ...


def available() -> bool:
    """
    Check whether the CUDA runtime, nvcomp and at least one CUDA device are available.
    When False, the ``*_gpu`` codecs fall back to their CPU equivalents.
    """
    ...


def unavailable_reason() -> str | None:
    """Why the gpu path is unavailable, or None when it is available."""
    ...


def will_use_gpu(codec: Codec) -> bool:
    """Whether the given codec will actually run on the gpu rather than falling back."""
    ...


def device_count() -> int:
    """The number of available CUDA devices, or 0 if CUDA is unavailable."""
    ...


def current_device() -> int:
    """The index of the currently active CUDA device, or -1 if CUDA is unavailable."""
    ...


def set_device(index: typing.SupportsInt) -> None:
    """Make `index` the active CUDA device for the calling thread."""
    ...


def device_names() -> list[str]:
    """The names of all available CUDA devices, or an empty list if CUDA is unavailable."""
    ...


def name(index: typing.SupportsInt | None = None) -> str:
    """The marketing name of `index`, or of the currently active device."""
    ...


def properties(index: typing.SupportsInt | None = None) -> DeviceProperties:
    """The properties of `index`, or of the currently active device."""
    ...


def devices() -> list[DeviceProperties]:
    """The properties of every CUDA device, or an empty list if CUDA is unavailable."""
    ...


def memory_info(device: typing.SupportsInt | None = None) -> tuple[int, int]:
    """The (free, total) memory of a CUDA device, in bytes."""
    ...


def runtime_version() -> tuple[int, int]:
    """The CUDA runtime version as (major, minor), or (0, 0) if it is not loaded."""
    ...


def driver_version() -> tuple[int, int]:
    """The installed driver version as (major, minor), or (0, 0) if there is none."""
    ...


def nvcomp_version() -> tuple[int, int, int]:
    """The nvcomp version this build compiled against, as (major, minor, patch)."""
    ...


def filters_available() -> dict[str, bool]:
    """Which CUDA filter plugins were successfully loaded."""
    ...


def library_paths() -> dict[str, str | None]:
    """Where each dynamically loaded component was resolved from, None where not loaded."""
    ...


def report() -> str:
    """A printable summary of everything in this module, for bug reports."""
    ...


class GpuSettings:
    """Tuning of the gpu path, see get_gpu_settings / set_gpu_settings."""

    lanes: int
    """Batches in flight per device, 1-4."""
    compress_batch_bytes: int | None
    """Input bytes per batched compress call; None: per codec (16-128 MB)."""
    decompress_batch_bytes: int
    """Output bytes per batched decompress call."""
    staging_bytes: int
    """Bytes of each of the two pinned host staging slots per device and lane; fixed once they exist."""
    f2h: bool
    """float32 chunks holding half data take the f2h filter instead of fmap, per colour group (default on)."""
    quant: bool
    """float / half chunks holding an integer image read as float (levels k / 255 or k / 65535) take the q255 / q65535 filter instead of fmap, per colour group (default on)."""
    parent_cache_bytes: int
    """Device bytes of decoded cross-channel parents kept for the next calls that need them; 0 = off (default 256 MB)."""

    def __init__(self) -> None:
        ...


def get_gpu_settings() -> GpuSettings:
    """The current gpu settings (a copy); each batched call reads them once when it starts."""
    ...


def set_gpu_settings(settings: GpuSettings) -> None:
    """Change the gpu settings for the calls that start afterwards; raises ValueError for invalid values."""
    ...
