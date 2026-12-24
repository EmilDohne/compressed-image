import os
import threading
import traceback

import numpy as np
import pytest

import compressed_image as compressed

# The images of the C++ tests.
_IMAGE_PATH = os.path.join(os.path.dirname(__file__), "../../test/images/multilayer_1920x1080.exr")
_WIDTH, _HEIGHT = 1920, 1080


def _read(source: str, dtype, postprocess, **kwargs):
    """Read the image from its file or from memory."""
    if source == "file":
        return compressed.Image.read(dtype, _IMAGE_PATH, postprocess=postprocess, **kwargs)
    with open(_IMAGE_PATH, "rb") as file:
        return compressed.Image.read_from_memory(dtype, file.read(), "exr", postprocess=postprocess, **kwargs)


@pytest.mark.parametrize("source", ["file", "memory"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.float16, np.float32])
def test_modifies_the_pixels(source, dtype):
    def halve(pixels):
        return pixels // 2 if np.issubdtype(dtype, np.integer) else pixels * 0.5

    def postprocess(channel_idx, pixels):
        assert pixels.dtype == np.dtype(dtype)
        assert pixels.ndim == 1 and pixels.size % _WIDTH == 0
        pixels[:] = halve(pixels)

    plain = compressed.Image.read(dtype, _IMAGE_PATH, channel_names=["R", "G"])
    image = _read(source, dtype, postprocess, channel_names=["R", "G"])
    for channel, expected in zip(image.get_decompressed(), plain.get_decompressed()):
        assert expected.any()
        assert np.array_equal(channel, halve(expected))


def test_gets_every_scanline_once_and_the_channel_index_of_the_file():
    lock = threading.Lock()
    counts = {}

    def count(channel_idx, pixels):
        with lock:
            counts[channel_idx] = counts.get(channel_idx, 0) + pixels.size

    # Channels 1 and 3 of the file are the first two of the image.
    image = compressed.Image.read(np.float16, _IMAGE_PATH, channel_indices=[1, 3], postprocess=count)
    assert image.num_channels == 2
    assert counts == {1: _WIDTH * _HEIGHT, 3: _WIDTH * _HEIGHT}


def test_may_return_the_pixels():
    image = compressed.Image.read(
        np.float32,
        _IMAGE_PATH,
        channel_names=["R"],
        postprocess=lambda channel_idx, pixels: np.clip(pixels, 0.25, 0.5, out=pixels))
    pixels = image[0].get_decompressed()
    assert pixels.min() >= 0.25 and pixels.max() <= 0.5


def test_rejects_returning_other_pixels():
    with pytest.raises(TypeError, match="in place"):
        compressed.Image.read(np.float32, _IMAGE_PATH, postprocess=lambda channel_idx, pixels: pixels * 2)


def test_rejects_anything_but_a_function():
    with pytest.raises(TypeError):
        compressed.Image.read(np.float32, _IMAGE_PATH, postprocess=2)


@pytest.mark.parametrize("keep", [lambda pixels: pixels, lambda pixels: pixels[10:20], memoryview])
def test_rejects_keeping_the_pixels(keep):
    kept = []

    def postprocess(channel_idx, pixels):
        kept.append(keep(pixels))

    with pytest.raises(RuntimeError, match="kept a reference"):
        compressed.Image.read(np.float32, _IMAGE_PATH, postprocess=postprocess)


def test_allows_keeping_a_copy():
    kept = []
    compressed.Image.read(
        np.float32,
        _IMAGE_PATH,
        channel_names=["R"],
        postprocess=lambda channel_idx, pixels: kept.append(pixels.copy()))
    assert sum(pixels.size for pixels in kept) == _WIDTH * _HEIGHT


def test_allows_references_that_are_no_longer_in_use():
    def postprocess(channel_idx, pixels):
        # The list contains itself, so only the garbage collector frees it.
        cycle = [pixels]
        cycle.append(cycle)

    image = compressed.Image.read(np.float32, _IMAGE_PATH, channel_names=["R"], postprocess=postprocess)
    assert image.num_channels == 1


def test_passes_on_exceptions_without_the_pixels():
    class CustomError(Exception):
        pass

    def fail(pixels):
        raise ValueError("inner")

    def postprocess(channel_idx, pixels):
        try:
            fail(pixels)
        except ValueError:
            raise CustomError("outer")

    with pytest.raises(CustomError, match="outer") as info:
        compressed.Image.read(np.float32, _IMAGE_PATH, postprocess=postprocess)

    # The traceback names the functions, but none of them holds the pixels as they are freed by now.
    names = []
    for error in (info.value, info.value.__context__):
        for frame, _ in traceback.walk_tb(error.__traceback__):
            names.append(frame.f_code.co_name)
            if frame.f_code.co_name in ("postprocess", "fail"):
                assert "pixels" not in frame.f_locals
    assert "postprocess" in names and "fail" in names

    # Reading works as usual afterwards.
    assert compressed.Image.read(np.float32, _IMAGE_PATH, channel_names=["R"]).num_channels == 1
