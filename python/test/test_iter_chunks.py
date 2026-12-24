"""Iterating over the chunks of a channel with Channel.iter_chunks."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import compressed_image as compressed

_WIDTH, _HEIGHT = 64, 50
_DTYPES = [np.float16, np.float32, np.float64, np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32]
_CODECS = [compressed.Codec.lz4, compressed.Codec.zstd]


def _pixels(dtype=np.float32):
    return (np.arange(_WIDTH * _HEIGHT) % 120).astype(dtype).reshape(_HEIGHT, _WIDTH)


def _channel(pixels, codec=compressed.Codec.lz4):
    """A channel with four rows per chunk, so the last of its 13 chunks is smaller."""
    chunk_bytes = 4 * _WIDTH * pixels.itemsize
    return compressed.Channel(pixels, _WIDTH, _HEIGHT, codec=codec, block_bytes=chunk_bytes, chunk_bytes=chunk_bytes)


def _address(chunk):
    return chunk.__array_interface__["data"][0]


@pytest.mark.parametrize("dtype", _DTYPES)
def test_read(dtype):
    pixels = _pixels(dtype)
    channel = _channel(pixels)
    count = 0
    for index, chunk in enumerate(channel.iter_chunks()):
        assert chunk.dtype == dtype
        assert chunk.shape == (channel.chunk_elems(index),)
        np.testing.assert_array_equal(chunk, channel.get_chunk(index))
        count += 1
    assert count == channel.num_chunks() == 13


@pytest.mark.parametrize("codec", _CODECS)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_modify(dtype, codec):
    pixels = _pixels(dtype)
    channel = _channel(pixels, codec)
    for chunk in channel.iter_chunks(writable=True):
        chunk += 1
    np.testing.assert_array_equal(channel.get_decompressed(), pixels + dtype(1))


def test_chunks_are_read_only_by_default():
    channel = _channel(_pixels())
    for chunk in channel.iter_chunks():
        with pytest.raises(ValueError, match="read-only"):
            chunk += 1
    np.testing.assert_array_equal(channel.get_decompressed(), _pixels())


def test_kept_chunks_stay_valid():
    pixels = _pixels()
    channel = _channel(pixels)
    chunks = list(channel.iter_chunks())
    views = [chunk[1:3] for chunk in channel.iter_chunks()]
    del channel
    np.testing.assert_array_equal(np.concatenate(chunks), pixels.ravel())
    np.testing.assert_array_equal(np.concatenate(views), pixels[::4, 1:3].ravel())


def test_kept_chunks_become_read_only():
    channel = _channel(_pixels())
    chunks = []
    for index, chunk in enumerate(channel.iter_chunks(writable=True)):
        chunk[:] = index
        if chunks:
            with pytest.raises(ValueError, match="read-only"):
                chunks[-1][:] = 100
        chunks.append(chunk)
    with pytest.raises(ValueError, match="read-only"):
        chunks[-1][:] = 100

    assert [chunk[0] for chunk in chunks] == list(range(13))
    np.testing.assert_array_equal(channel.get_decompressed()[:, 0], np.arange(_HEIGHT) // 4)


@pytest.mark.parametrize("writable", [False, True])
def test_memory_is_reused(writable):
    pixels = np.zeros((400, _WIDTH), np.float32)
    channel = compressed.Channel(pixels, _WIDTH, 400, block_bytes=1024, chunk_bytes=1024)
    assert channel.num_chunks() == 100
    assert len({_address(chunk) for chunk in channel.iter_chunks(writable=writable)}) < 10


def test_channel_can_be_read_while_it_is_modified():
    channel = _channel(_pixels())
    for index, chunk in enumerate(channel.iter_chunks(writable=True)):
        chunk[:] = -1
        # The previous chunks were stored already, but the current one was not.
        rows = channel.get_decompressed()
        assert (rows[:4 * index] == -1).all()
        assert (rows[4 * index:] != -1).all()


def test_other_chunks_can_be_set_in_a_read_only_loop():
    channel = _channel(_pixels())
    for index, chunk in enumerate(channel.iter_chunks()):
        channel.set_chunk(index, chunk * 2)
    np.testing.assert_array_equal(channel.get_decompressed(), _pixels() * 2)


def test_multiple_channels():
    pixels = [np.full((_HEIGHT, _WIDTH), value, np.float32) for value in (1, 2, 6)]
    image = compressed.Image(np.float32, pixels, _WIDTH, _HEIGHT, ["R", "G", "B"], block_bytes=1024, chunk_bytes=1024)
    channels = image.channels(["R", "G", "B"])
    for r, g, b in zip(*(channel.iter_chunks(writable=True) for channel in channels)):
        r[:] = g[:] = b[:] = (r + g + b) / 3
    for channel in image.get_decompressed():
        assert (channel == 3).all()


def _set_first_two(channel, end):
    """Set the first two chunks to -1 and leave the loop with `end`."""
    for index, chunk in enumerate(channel.iter_chunks(writable=True)):
        chunk[:] = -1
        if index == 1:
            if end == "break":
                break
            raise RuntimeError("stop")


@pytest.mark.parametrize("end", ["break", "exception"])
def test_leaving_the_loop_stores_the_current_chunk(end):
    channel = _channel(_pixels())
    if end == "break":
        _set_first_two(channel, end)
    else:
        with pytest.raises(RuntimeError, match="stop"):
            _set_first_two(channel, end)

    rows = channel.get_decompressed()
    assert (rows[:8] == -1).all()
    np.testing.assert_array_equal(rows[8:], _pixels()[8:])


@pytest.mark.parametrize("use_with", [False, True])
def test_close(use_with):
    channel = _channel(_pixels())
    chunks = channel.iter_chunks(writable=True)
    if use_with:
        with chunks as entered:
            chunk = next(entered)
            chunk[:] = -1
    else:
        chunk = next(chunks)
        chunk[:] = -1
        chunks.close()

    rows = channel.get_decompressed()
    assert (rows[:4] == -1).all()
    np.testing.assert_array_equal(rows[4:], _pixels()[4:])

    with pytest.raises(ValueError, match="read-only"):
        chunk[:] = 5
    with pytest.raises(StopIteration):
        next(chunks)
    chunks.close()


def test_close_before_the_first_chunk():
    channel = _channel(_pixels())
    chunks = channel.iter_chunks(writable=True)
    chunks.close()
    assert list(chunks) == []
    np.testing.assert_array_equal(channel.get_decompressed(), _pixels())


def test_reading_keeps_lazy_channels_lazy():
    channel = compressed.Channel.full(np.float32, _WIDTH, _HEIGHT, 3, block_bytes=1024, chunk_bytes=1024)
    size = channel.compressed_bytes()
    assert all((chunk == 3).all() for chunk in channel.iter_chunks())
    assert channel.compressed_bytes() == size


def test_iterator_outlives_the_image():
    image = compressed.Image(np.float32, [_pixels()], _WIDTH, _HEIGHT, ["Y"], block_bytes=1024, chunk_bytes=1024)
    chunks = image["Y"].iter_chunks()
    next(chunks)
    del image
    np.testing.assert_array_equal(np.concatenate(list(chunks)), _pixels()[4:].ravel())


def test_threads_can_share_an_iterator():
    pixels = np.arange(400 * _WIDTH, dtype=np.float32).reshape(400, _WIDTH)
    channel = compressed.Channel(pixels, _WIDTH, 400, block_bytes=1024, chunk_bytes=1024)
    chunks = channel.iter_chunks()
    with ThreadPoolExecutor(4) as pool:
        results = pool.map(lambda _: [(chunk[0], chunk.sum()) for chunk in chunks], range(4))
        results = sorted(result for part in results for result in part)
    expected = pixels.reshape(100, -1)
    assert results == [(chunk[0], chunk.sum()) for chunk in expected]
