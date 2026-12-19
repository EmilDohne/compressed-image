"""Region reads: only part of a channel or image, bit-exact with slicing the full decompression."""
import numpy as np
import pytest

import compressed_image as compressed

WIDTH, HEIGHT = 517, 263
REGIONS = [
    (0, 0, WIDTH, HEIGHT),
    (0, 40, WIDTH, 100),
    (13, 29, 200, 77),
    (0, 5, 1, HEIGHT - 5),
    (516, 262, 1, 1),
    (400, 200, 117, 63),
    (7, 7, 0, 10),
]
CODECS = [compressed.Codec.lz4, compressed.Codec.zstd]
if compressed.cuda.available():
    CODECS += [compressed.Codec.lz4_gpu, compressed.Codec.zstd_gpu]


def _pattern(dtype, seed):
    rng = np.random.default_rng(seed)
    ramp = np.add.outer(np.arange(HEIGHT), np.arange(WIDTH))
    if np.dtype(dtype).kind == "f":
        values = (ramp / ramp.max() + rng.normal(0, 0.01, ramp.shape)).astype(dtype)
        values.flat[::97] = np.nan
        return values
    return ((ramp + rng.integers(0, 4, ramp.shape)) % (np.iinfo(dtype).max + 1)).astype(dtype)


def _bits(array):
    return np.ascontiguousarray(array).view(np.uint8)


@pytest.mark.parametrize("codec", CODECS, ids=str)
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float16, np.float32])
def test_channel_region_matches_slice(codec, dtype):
    source = _pattern(dtype, 1)
    channel = compressed.Channel(source, WIDTH, HEIGHT, codec=codec, chunk_bytes=65536)
    for x, y, w, h in REGIONS:
        expected = source[y:y + h, x:x + w]
        region = channel.get_decompressed(region=(x, y, w, h))
        assert region.shape == (h, w)
        np.testing.assert_array_equal(_bits(region), _bits(expected))

        out = np.empty((h, w), dtype)
        channel.decompress_into(out, region=(x, y, w, h))
        np.testing.assert_array_equal(_bits(out), _bits(expected))


@pytest.mark.parametrize("codec", CODECS, ids=str)
def test_image_region_matches_slice(codec):
    channels = [_pattern(np.float32, 1), np.full((HEIGHT, WIDTH), 2.5, np.float32), _pattern(np.float32, 2)]
    image = compressed.Image(np.float32, channels, WIDTH, HEIGHT, ["R", "G", "B"], codec=codec, chunk_bytes=65536)
    x, y, w, h = 31, 70, 222, 111

    regions = image.get_decompressed(region=(x, y, w, h))
    outs = [np.empty((h, w), np.float32) for _ in channels]
    image.decompress_into(outs, region=(x, y, w, h))
    for region, out, source in zip(regions, outs, channels):
        assert region.shape == (h, w)
        np.testing.assert_array_equal(_bits(region), _bits(source[y:y + h, x:x + w]))
        np.testing.assert_array_equal(_bits(out), _bits(source[y:y + h, x:x + w]))


def test_invalid_regions():
    channel = compressed.Channel(_pattern(np.uint16, 3), WIDTH, HEIGHT)
    with pytest.raises(IndexError):
        channel.get_decompressed(region=(500, 0, 18, 1))
    with pytest.raises(IndexError):
        channel.get_decompressed(region=(0, HEIGHT, 1, 1))
    with pytest.raises(ValueError):
        channel.decompress_into(np.empty((10, 9), np.uint16), region=(0, 0, 10, 10))
    with pytest.raises(TypeError):
        channel.get_decompressed((0, 0, 1, 1))  # keyword-only


SLICE_KEYS = [
    (slice(10, 20), slice(30, 40)),
    (slice(-50, None), slice(None, 7)),
    (slice(-10000, 10000), slice(500, 10000)),
    (slice(200, 100), slice(None)),
    (5, slice(3, 9)),
    (slice(3, 9), -1),
    (-1, -1),
    (slice(None, None, 3), slice(7, 400, 5)),
    (slice(None, None, -2), slice(100, 10, -7)),
    (slice(40, 60),),
    7,
    slice(1, 3),
]


@pytest.mark.parametrize("codec", CODECS, ids=str)
def test_channel_getitem_is_numpy_slicing(codec):
    source = _pattern(np.float32, 4)
    channel = compressed.Channel(source, WIDTH, HEIGHT, codec=codec, chunk_bytes=65536)
    for key in SLICE_KEYS:
        got, want = channel[key], source[key]
        assert got.shape == want.shape, key
        np.testing.assert_array_equal(_bits(got), _bits(want))
    for key in [(HEIGHT, 0), (0, -WIDTH - 1), (0, 0, 0)]:
        with pytest.raises(IndexError):
            channel[key]
    assert channel.ndim == 2 and channel.shape == (HEIGHT, WIDTH)
    assert channel.chunks[1] == WIDTH and channel.chunks[0] == channel.chunk_elems() // WIDTH


@pytest.mark.parametrize("codec", CODECS, ids=str)
def test_image_getitem_channels_y_x(codec):
    planes = [_pattern(np.float32, s) for s in range(4)]
    image = compressed.Image(np.float32, planes, WIDTH, HEIGHT, ["R", "G", "B", "A"], codec=codec, chunk_bytes=65536)
    stack = np.stack(planes)
    assert image[["R", "G", "B"], 10:20, 30:40].shape == (3, 10, 10)
    cases = [
        ((["B", "R"], slice(10, 20), slice(30, 40)), stack[[2, 0], 10:20, 30:40]),
        (("G", slice(None), slice(-3, None)), stack[1, :, -3:]),
        ((slice(1, None), 5, slice(None, None, 4)), stack[1:, 5, ::4]),
        ((-1, slice(None), slice(None)), stack[-1]),
        (([0, "A"], slice(250, 9999)), stack[[0, 3], 250:]),
    ]
    for key, want in cases:
        got = image[key]
        assert got.shape == want.shape, key
        np.testing.assert_array_equal(_bits(got), _bits(want))
    assert isinstance(image["R"], compressed.Channel) and isinstance(image[0], compressed.Channel)
    with pytest.raises(IndexError):
        image[4, 0, 0]


def test_no_implicit_full_decode():
    channel = compressed.Channel(_pattern(np.uint16, 3), WIDTH, HEIGHT)
    assert not hasattr(channel, "__array__")
    try:
        result = np.asarray(channel)
    except (TypeError, ValueError):
        return
    assert result.dtype == object  # wrapped as an opaque object, nothing decoded


def test_dask_from_array_aligns_to_chunks():
    da = pytest.importorskip("dask.array")
    source = _pattern(np.float32, 5)
    channel = compressed.Channel(source, WIDTH, HEIGHT, codec=compressed.Codec.lz4, chunk_bytes=65536)
    array = da.from_array(channel, fancy=False)
    assert array.chunks[1] == (WIDTH,)
    # Every dask chunk boundary falls on a chunk boundary of ours (dask merges whole decode units).
    assert all(int(b) % channel.chunks[0] == 0 for b in np.cumsum(array.chunks[0])[:-1])
    small = da.from_array(channel, chunks=(channel.chunks[0] * 2, WIDTH), fancy=False)
    np.testing.assert_array_equal(_bits(small.compute()), _bits(source))
    np.testing.assert_array_equal(_bits(array.compute()), _bits(source))
    np.testing.assert_array_equal(_bits(array[17:200, 3:9].compute()), _bits(source[17:200, 3:9]))


@pytest.mark.skipif(not compressed.cuda.available(), reason="needs a gpu")
def test_wide_gpu_channels_are_tiled():
    # 1 MB float scanline chunks of an 8200-wide channel hold 31 rows: the gpu codecs store it as tiles instead.
    rng = np.random.default_rng(7)
    source = rng.normal(size=(70, 8200)).astype(np.float32)
    channel = compressed.Channel(source, 8200, 70, codec=compressed.Codec.zstd_gpu)
    assert channel.tile == (2816, 70)
    assert channel.chunks == (70, 2816)
    np.testing.assert_array_equal(_bits(channel.get_decompressed()), _bits(source))
    np.testing.assert_array_equal(_bits(channel[5:60, 2800:5700]), _bits(source[5:60, 2800:5700]))
    assert compressed.Channel(source, 8200, 70, codec=compressed.Codec.zstd).tile is None
    assert compressed.Channel(source, 8200, 70, codec=compressed.Codec.zstd_gpu, chunk_bytes=1 << 20).tile is None
