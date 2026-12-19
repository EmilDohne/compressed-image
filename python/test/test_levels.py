"""Downsampled levels: reads at a power-of-two scale, eager (levels=) and post-hoc (build_levels) bit-identical."""
import numpy as np
import pytest

import compressed_image as compressed

WIDTH, HEIGHT = 1100, 300
NAMES = ["R", "objectid"]
CODECS = [compressed.Codec.lz4]
if compressed.cuda.available():
    CODECS += [compressed.Codec.zstd_gpu, compressed.Codec.lz4_gpu]


def _channels(dtype):
    rng = np.random.default_rng(3)
    if np.dtype(dtype).kind == "f":
        return [rng.normal(0, 1, (HEIGHT, WIDTH)).astype(dtype) for _ in NAMES]
    return [rng.integers(0, np.iinfo(dtype).max, (HEIGHT, WIDTH), endpoint=True).astype(dtype) for _ in NAMES]


def _box2x(a):
    """One 2x2 mean of unsigned integers, odd last row / column clamped (compressed/reduce.h)."""
    a = np.pad(a.astype(np.uint64), ((0, a.shape[0] % 2), (0, a.shape[1] % 2)), mode="edge")
    total = a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]
    return ((total + 2) >> 2).astype(np.uint16)


@pytest.mark.parametrize("codec", CODECS, ids=str)
def test_scaled_read_matches_numpy(codec):
    data = _channels(np.uint16)
    image = compressed.Image(np.uint16, data, WIDTH, HEIGHT, NAMES, codec=codec, levels=compressed.Levels.sparse)
    assert image.level_scales == [4]
    box, nearest = image.get_decompressed(scale=4)
    np.testing.assert_array_equal(box, _box2x(_box2x(data[0])))
    np.testing.assert_array_equal(nearest, data[1][::4, ::4])
    # A region, rounded outwards to whole level pixels, and an unstored scale (reduced from the 4x level).
    region = (13, 29, 400, 77)
    (crop,) = image.get_decompressed(region=region, channels=[0], scale=4)
    np.testing.assert_array_equal(crop, _box2x(_box2x(data[0]))[29 // 4:(29 + 77 + 3) // 4, 13 // 4:(13 + 400 + 3) // 4])
    eight, _ = image.get_decompressed(scale=8)
    np.testing.assert_array_equal(eight, _box2x(_box2x(_box2x(data[0]))))


@pytest.mark.parametrize("codec", CODECS, ids=str)
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
def test_eager_levels_equal_build_levels(codec, dtype):
    data = _channels(dtype)
    eager = compressed.Image(dtype, data, WIDTH, HEIGHT, NAMES, codec=codec, levels=compressed.Levels.sparse)
    posthoc = compressed.Image(dtype, data, WIDTH, HEIGHT, NAMES, codec=codec)
    assert posthoc.level_scales == []
    posthoc.build_levels()
    assert eager.level_scales == posthoc.level_scales == [4]
    for scale in (2, 4, 8, 16):
        for a, b in zip(eager.get_decompressed(scale=scale), posthoc.get_decompressed(scale=scale)):
            assert a.tobytes() == b.tobytes()
    full = eager.get_decompressed()
    for a, b in zip(full, data):
        assert a.tobytes() == b.tobytes()


def test_scale_must_be_a_power_of_two():
    image = compressed.Image(np.uint8, _channels(np.uint8), WIDTH, HEIGHT, NAMES)
    with pytest.raises(ValueError):
        image.get_decompressed(scale=3)
    with pytest.raises(ValueError):
        image.get_decompressed(scale=0)
