from __future__ import annotations
import collections.abc
import os
import numpy
import numpy.typing
import typing

from . import cuda as cuda

__all__ = ['Codec', 'Levels', 'Channel', 'Image', 'cuda', 'clear_scratch_pool', 'scratch_pool_cached_bytes',
           'scratch_pool_cached_buffers', 'get_codec_defaults']


# (x, y, width, height) in pixels.
_Region: typing.TypeAlias = tuple[typing.SupportsInt, typing.SupportsInt, typing.SupportsInt, typing.SupportsInt]


# Pybind11 does not generate enums inheriting from enum.Enum but for all intents and purposes this is an enum when
# using it on the python side
class Codec:
    blosclz: typing.ClassVar[Codec]  # value = <Codec.blosclz: 0>
    lz4: typing.ClassVar[Codec]  # value = <Codec.lz4: 1>
    lz4hc: typing.ClassVar[Codec]  # value = <Codec.lz4hc: 2>
    zstd: typing.ClassVar[Codec]  # value = <Codec.zstd: 3>
    lz4_gpu: typing.ClassVar[Codec]  # value = <Codec.lz4_gpu: 4>
    snappy_gpu: typing.ClassVar[Codec]  # value = <Codec.snappy_gpu: 5>
    zstd_gpu: typing.ClassVar[Codec]  # value = <Codec.zstd_gpu: 6>
    deflate_gpu: typing.ClassVar[Codec]  # value = <Codec.deflate_gpu: 7>
    gdeflate_gpu: typing.ClassVar[Codec]  # value = <Codec.gdeflate_gpu: 8>
    cascaded_gpu: typing.ClassVar[Codec]  # value = <Codec.cascaded_gpu: 9>

    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __ge__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __gt__(self, other: typing.Any) -> bool:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __le__(self, other: typing.Any) -> bool:
        ...
    def __lt__(self, other: typing.Any) -> bool:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...


class Levels:
    """Which downsampled levels an image stores, for fast reads at a power-of-two ``scale``."""
    none: typing.ClassVar[Levels]  # value = <Levels.none: 0>
    sparse: typing.ClassVar[Levels]  # value = <Levels.sparse: 1>
    full: typing.ClassVar[Levels]  # value = <Levels.full: 2>

    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...


class _ChunkIterator:
    """The iterator that `Channel.iter_chunks` returns."""

    def __iter__(self) -> _ChunkIterator:
        ...

    def __next__(self) -> numpy.ndarray:
        ...

    def __enter__(self) -> _ChunkIterator:
        ...

    def __exit__(self, *args: typing.Any) -> None:
        ...

    def close(self) -> None:
        """Store the current chunk and end the iteration."""
        ...


class Channel:

    def __init__(
        self,
        data: numpy.ndarray,
        width: typing.SupportsInt,
        height: typing.SupportsInt,
        *,
        codec: Codec | None = None,
        level: typing.SupportsInt | None = None,
        block_bytes: typing.SupportsInt | None = None,
        chunk_bytes: typing.SupportsInt | None = None,
    ) -> None:
        ...

    @staticmethod
    def full(
        dtype: numpy.typing.DTypeLike,
        width: typing.SupportsInt,
        height: typing.SupportsInt,
        fill_value: typing.SupportsFloat | typing.SupportsInt,
        *,
        codec: Codec | None = None,
        level: typing.SupportsInt | None = None,
        block_bytes: typing.SupportsInt | None = None,
        chunk_bytes: typing.SupportsInt | None = None,
    ) -> Channel:
        ...

    @staticmethod
    def full_like(other: Channel, fill_value: typing.SupportsFloat | typing.SupportsInt) -> Channel:
        ...

    @staticmethod
    def zeros(
        dtype: numpy.typing.DTypeLike,
        width: typing.SupportsInt,
        height: typing.SupportsInt,
        *,
        codec: Codec | None = None,
        level: typing.SupportsInt | None = None,
        block_bytes: typing.SupportsInt | None = None,
        chunk_bytes: typing.SupportsInt | None = None,
    ) -> Channel:
        ...

    @staticmethod
    def zeros_like(other: Channel) -> Channel:
        ...

    def copy(self) -> Channel:
        ...

    @property
    def dtype(self) -> numpy.dtype:
        ...

    @property
    def shape(self) -> tuple[int, int]:
        ...

    @property
    def ndim(self) -> int:
        """Always 2."""
        ...

    @property
    def chunks(self) -> tuple[int, int]:
        """The (rows, columns) of a chunk, which ``dask.array.from_array(channel)`` uses for its own chunks."""
        ...

    def __getitem__(self, key: typing.Any) -> numpy.ndarray:
        """numpy basic indexing over (y, x). Only the chunks the slice touches are decompressed."""
        ...

    @property
    def width(self) -> int:
        ...

    @property
    def height(self) -> int:
        ...

    def block_bytes(self) -> int:
        ...

    @typing.overload
    def chunk_bytes(self) -> int:
        ...

    @typing.overload
    def chunk_bytes(self, chunk_index: typing.SupportsInt) -> int:
        ...

    @typing.overload
    def chunk_elems(self) -> int:
        ...

    @typing.overload
    def chunk_elems(self, chunk_index: typing.SupportsInt) -> int:
        ...

    def compressed_bytes(self) -> int:
        ...

    def uncompressed_bytes(self) -> int:
        ...

    def codec(self) -> Codec:
        ...

    def level(self) -> int:
        ...

    @typing.overload
    def get_chunk(self, chunk_index: typing.SupportsInt) -> numpy.ndarray:
        ...

    @typing.overload
    def get_chunk(self, chunk_index: typing.SupportsInt, array: numpy.ndarray) -> None:
        ...

    def iter_chunks(self, *, writable: bool = False) -> _ChunkIterator:
        """Iterate over the chunks as 1D arrays, which are compressed again if `writable` is true."""
        ...

    def set_chunk(self, chunk_index: typing.SupportsInt, array: numpy.ndarray) -> None:
        ...

    def get_decompressed(self, *, region: _Region | None = None) -> numpy.ndarray:
        """The channel, or only `region` of it, as a (height, width) array."""
        ...

    @staticmethod
    def from_cuda(
        array: typing.Any,
        width: typing.SupportsInt | None = None,
        height: typing.SupportsInt | None = None,
        *,
        codec: Codec | None = None,
        level: typing.SupportsInt | None = None,
        block_bytes: typing.SupportsInt | None = None,
        chunk_bytes: typing.SupportsInt | None = None,
    ) -> Channel:
        """Compress a channel from a CUDA array (any __cuda_array_interface__ object, such as CuPy, PyTorch and Numba)."""
        ...

    def decompress_into(self, out: typing.Any, *, region: _Region | None = None) -> None:
        """Decompress into a numpy or CUDA array (__cuda_array_interface__) of the channel's dtype and width * height elements (or the region's)."""
        ...

    def num_chunks(self) -> int:
        ...

    @property
    def tile(self) -> tuple[int, int] | None:
        """``(tile_width, tile_height)`` if the chunks are tiles, or None if they are consecutive scanlines."""

    def update_nthreads(self, nthreads: typing.SupportsInt) -> None:
        ...

    def __repr__(self) -> str:
        ...


class Image:

    def __init__(
        self,
        dtype: numpy.typing.DTypeLike,
        channels: collections.abc.Sequence[numpy.ndarray],
        width: typing.SupportsInt,
        height: typing.SupportsInt,
        channel_names: collections.abc.Sequence[str] = ...,
        *,
        codec: Codec | None = None,
        level: typing.SupportsInt | None = None,
        block_bytes: typing.SupportsInt | None = None,
        chunk_bytes: typing.SupportsInt | None = None,
        levels: Levels = ...,
        cross_channel: bool | None = None,
        predict_layers: bool = False,
    ) -> None:
        ...

    @staticmethod
    def read(
        dtype: numpy.typing.DTypeLike,
        filepath: str | os.PathLike[str],
        *,
        subimage: typing.SupportsInt = 0,
        channel_names: collections.abc.Sequence[str] | None = None,
        channel_indices: collections.abc.Sequence[typing.SupportsInt] | None = None,
        codec: Codec | None = None,
        level: typing.SupportsInt | None = None,
        block_bytes: typing.SupportsInt | None = None,
        chunk_bytes: typing.SupportsInt | None = None,
        levels: Levels = ...,
        cross_channel: bool | None = None,
        predict_layers: bool = False,
        postprocess: collections.abc.Callable[[int, numpy.ndarray], numpy.ndarray | None] | None = None,
    ) -> Image:
        ...

    @staticmethod
    def read_from_memory(
        dtype: numpy.typing.DTypeLike,
        data: bytes,
        format: str,
        *,
        subimage: typing.SupportsInt = 0,
        channel_names: collections.abc.Sequence[str] | None = None,
        channel_indices: collections.abc.Sequence[typing.SupportsInt] | None = None,
        codec: Codec | None = None,
        level: typing.SupportsInt | None = None,
        block_bytes: typing.SupportsInt | None = None,
        chunk_bytes: typing.SupportsInt | None = None,
        levels: Levels = ...,
        cross_channel: bool | None = None,
        predict_layers: bool = False,
        postprocess: collections.abc.Callable[[int, numpy.ndarray], numpy.ndarray | None] | None = None,
    ) -> Image:
        ...

    @staticmethod
    def dtype_from_file(filepath: str | os.PathLike[str]) -> numpy.dtype:
        ...

    @staticmethod
    def dtypes_from_file(filepath: str | os.PathLike[str]) -> list[numpy.dtype]:
        ...

    @typing.overload
    def add_channel(
        self,
        data: numpy.ndarray,
        width: typing.SupportsInt,
        height: typing.SupportsInt,
        name: str | None = None,
        *,
        codec: Codec | None = None,
        level: typing.SupportsInt | None = None,
        block_bytes: typing.SupportsInt | None = None,
        chunk_bytes: typing.SupportsInt | None = None,
    ) -> None:
        ...

    @typing.overload
    def add_channel(self, channel: Channel, name: str | None = None) -> None:
        ...

    def remove_channel(self, name_or_index: str | int) -> None:
        ...

    def extract_channel(self, name_or_index: str | int) -> Channel:
        ...

    @typing.overload
    def __getitem__(self, key: str | int) -> Channel:
        ...

    @typing.overload
    def __getitem__(self, key: tuple[typing.Any, ...]) -> numpy.ndarray:
        """``image[channels, y, x]`` as (C, H, W), or (H, W) for a single channel name or index."""
        ...

    def __contains__(self, name: str) -> bool:
        ...

    def __len__(self) -> int:
        ...

    def __iter__(self) -> collections.abc.Iterator[Channel]:
        ...

    @typing.overload
    def channel(self, index: typing.SupportsInt) -> Channel:
        ...

    @typing.overload
    def channel(self, name: str) -> Channel:
        ...

    def compressed_bytes(self) -> int:
        ...

    @typing.overload
    def channels(self) -> list[Channel]:
        ...

    @typing.overload
    def channels(self, indices: collections.abc.Sequence[typing.SupportsInt]) -> list[Channel]:
        ...

    @typing.overload
    def channels(self, names: collections.abc.Sequence[str]) -> list[Channel]:
        ...

    def channel_index(self, channelname: str) -> int:
        ...

    @property
    def shape(self) -> tuple[int, int, int]:
        ...

    @property
    def width(self) -> int:
        ...

    @property
    def height(self) -> int:
        ...

    @property
    def num_channels(self) -> int:
        ...

    @property
    def dtype(self) -> numpy.dtype:
        ...

    def get_channel_names(self) -> list[str]:
        ...

    def set_channel_names(self, names: collections.abc.Sequence[str]) -> None:
        ...

    @property
    def metadata(self) -> dict:
        """The metadata, which can be modified in place."""

    @metadata.setter
    def metadata(self, metadata: dict) -> None:
        ...

    def get_metadata(self) -> dict:
        ...

    def set_metadata(self, metadata: dict) -> None:
        ...

    def chunk_bytes(self) -> int:
        ...

    def block_bytes(self) -> int:
        ...

    def compression_ratio(self) -> float:
        ...

    def get_decompressed(
        self,
        *,
        region: _Region | None = None,
        channels: collections.abc.Sequence[int] | None = None,
        scale: typing.SupportsInt = 1,
    ) -> list[numpy.ndarray]:
        """Every channel (or the logical indices `channels`, in that order), or only `region` of it, as (height, width)
        arrays downsampled by `scale` (a power of two)."""
        ...

    def build_levels(self, mode: Levels = ...) -> None:
        """Store downsampled levels for fast reads with `get_decompressed(scale=...)`."""
        ...

    @property
    def level_scales(self) -> list[int]:
        """The scales of the stored levels in ascending order. Empty without levels."""
        ...

    @staticmethod
    def from_cuda(
        arrays: collections.abc.Sequence[typing.Any],
        channel_names: collections.abc.Sequence[str] = ...,
        *,
        codec: Codec | None = None,
        level: typing.SupportsInt | None = None,
        block_bytes: typing.SupportsInt | None = None,
        chunk_bytes: typing.SupportsInt | None = None,
        cross_channel: bool | None = None,
        predict_layers: bool = False,
    ) -> Image:
        """Construct an image from CUDA arrays, one 2D (height, width) __cuda_array_interface__ object per channel."""
        ...

    def decompress_into(self, outs: collections.abc.Sequence[typing.Any], *, region: _Region | None = None) -> None:
        """Decompress every channel (or `region` of it) into its numpy or CUDA array (__cuda_array_interface__), one per channel in order."""
        ...

    def write(self, filepath: str | os.PathLike[str]) -> None:
        ...

    def print_statistics(self) -> None:
        ...

    def update_nthreads(self, nthreads: typing.SupportsInt) -> None:
        ...

    def __repr__(self) -> str:
        ...


def get_codec_defaults(codec: Codec) -> dict[str, int]:
    """The block size, chunk size and compression level a codec uses when they are not passed, as ``block_bytes``, ``chunk_bytes`` and ``level``."""
    ...


def clear_scratch_pool() -> None:
    """
    Release the buffers currently cached by the global scratch pool. Does not invalidate
    live channels or in-flight operations.
    """
    ...


def scratch_pool_cached_bytes() -> int:
    """The number of bytes currently cached by the scratch pool, or 0 if no pool is alive."""
    ...


def scratch_pool_cached_buffers() -> int:
    """The number of buffers currently cached by the scratch pool, or 0 if no pool is alive."""
    ...
