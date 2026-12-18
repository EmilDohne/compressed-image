import pytest

import numpy as np
import numpy.typing as npt

import compressed_image as compressed

class TestCompressedChannel:
    
    def test_invalid_dtype(self):
        with pytest.raises(ValueError):
            compressed.Channel.zeros(np.bool, 1, 1)
        with pytest.raises(ValueError):
            compressed.Channel.full(np.bool, 1, 1, 100)
        with pytest.raises(ValueError):
            array = np.array((1, 1), np.bool)
            compressed.Channel(array, 1, 1)

# Parametrize over all supported dtypes by compressed.Channel as well as a
# variety of shapes to ensure we cover edge cases.
@pytest.mark.parametrize("width, height", [
    (64, 64),
    (123, 456),
    (2048, 16),
    (1920, 1080),
    (4096, 4096),
])
@pytest.mark.parametrize("dtype", 
    [
        np.uint8, 
        np.int8, 
        np.uint16, 
        np.int16, 
        np.uint32, 
        np.int32,
        np.float16,
        np.float32
    ]
)
class TestCompressedChannelParametrized:

    def test_initialization(self, width: int, height: int, dtype: npt.DTypeLike):
        arr = np.ndarray((height, width), dtype)
        channel = compressed.Channel(
            arr,
            width,
            height,
        )

    def test_initialization_with_small_chunksize(self, width: int, height: int, dtype: npt.DTypeLike):
        arr = np.ndarray((height, width), dtype)
        channel = compressed.Channel(
            arr,
            width,
            height,
            chunk_bytes = width * np.dtype(dtype).itemsize,
            codec = compressed.Codec.blosclz,
            level = 2,
        )

        assert channel.num_chunks() == height
        assert channel.chunk_bytes() == width * np.dtype(dtype).itemsize
        assert channel.height == height
        assert channel.width == width
        assert channel.shape == (height, width)

        assert channel.uncompressed_bytes() == width * height * np.dtype(dtype).itemsize
        assert channel.codec() == compressed.Codec.blosclz
        assert channel.level() == 2

    def test_full(self, width: int, height: int, dtype: npt.DTypeLike):
        channel = compressed.Channel.full(
            dtype,
            width,
            height,
            25,
            codec = compressed.Codec.blosclz,
            level = 2,
        )

        assert channel.height == height
        assert channel.width == width
        assert channel.shape == (height, width)

        assert channel.uncompressed_bytes() == width * height * np.dtype(dtype).itemsize
        assert channel.codec() == compressed.Codec.blosclz
        assert channel.level() == 2
        
        decompressed = channel.get_decompressed()
        assert decompressed.shape == channel.shape
        # Even though we compare floating point values, as we set these values
        # directly these should still be identical, no need to check for 
        # np.allclose
        assert np.array_equal(decompressed, np.full((height, width), 25, dtype))

    def test_zeros(self, width: int, height: int, dtype: npt.DTypeLike):
        channel = compressed.Channel.zeros(
            dtype,
            width,
            height,
            codec = compressed.Codec.blosclz,
            level = 2,
        )

        assert channel.height == height
        assert channel.width == width
        assert channel.shape == (height, width)

        assert channel.uncompressed_bytes() == width * height * np.dtype(dtype).itemsize
        assert channel.codec() == compressed.Codec.blosclz
        assert channel.level() == 2
        
        decompressed = channel.get_decompressed()
        assert decompressed.shape == channel.shape
        # Even though we compare floating point values, as we set these values
        # directly these should still be identical, no need to check for 
        # np.allclose
        assert np.array_equal(decompressed, np.full((height, width), 0, dtype))

    def test_full_like(self, width: int, height: int, dtype: npt.DTypeLike):
        arr = np.ndarray((height, width), dtype)
        channel_compare = compressed.Channel(
            arr,
            width,
            height,
        )

        channel = compressed.Channel.full_like(
            channel_compare,
            25
        )

        assert channel.height == channel_compare.height
        assert channel.width == channel_compare.width
        assert channel.shape == channel_compare.shape

        assert channel.uncompressed_bytes() == channel_compare.uncompressed_bytes()
        assert channel.codec() == channel_compare.codec()
        assert channel.level() == channel_compare.level()
        
        decompressed = channel.get_decompressed()
        assert decompressed.shape == channel.shape
        # Even though we compare floating point values, as we set these values
        # directly these should still be identical, no need to check for 
        # np.allclose
        assert np.array_equal(decompressed, np.full((height, width), 25, dtype))

    def test_zeros_like(self, width: int, height: int, dtype: npt.DTypeLike):
        arr = np.ndarray((height, width), dtype)
        channel_compare = compressed.Channel(
            arr,
            width,
            height,
        )

        channel = compressed.Channel.zeros_like(channel_compare)

        assert channel.height == channel_compare.height
        assert channel.width == channel_compare.width
        assert channel.shape == channel_compare.shape

        assert channel.uncompressed_bytes() == channel_compare.uncompressed_bytes()
        assert channel.codec() == channel_compare.codec()
        assert channel.level() == channel_compare.level()
        
        decompressed = channel.get_decompressed()
        assert decompressed.shape == channel.shape
        # Even though we compare floating point values, as we set these values
        # directly these should still be identical, no need to check for 
        # np.allclose
        assert np.array_equal(decompressed, np.full((height, width), 0, dtype))

    def test_modify_chunk(self, width: int, height: int, dtype: npt.DTypeLike):
        arr = np.zeros((height, width), dtype)
        channel = compressed.Channel(
            arr,
            width,
            height,
            chunk_bytes = width * np.dtype(dtype).itemsize,
        )

        chunk_0 = channel.get_chunk(0)
        assert channel.chunk_bytes() == width * np.dtype(dtype).itemsize
        assert chunk_0.dtype == dtype
        assert chunk_0.shape == (width,)
        assert np.array_equal(chunk_0, np.zeros_like(chunk_0, dtype))

        channel.set_chunk(0, np.full_like(chunk_0, 100, dtype))

        assert np.array_equal(channel.get_chunk(0), np.full_like(chunk_0, 100, dtype))

    def test_set_invalid_chunk_size(self, width: int, height: int, dtype: npt.DTypeLike):
        # Test that we can correctly handle invalid arguments being passed to the set_chunk
        # function
        arr = np.zeros((height, width), dtype)
        channel = compressed.Channel(
            arr,
            width,
            height,
            chunk_bytes = width * np.dtype(dtype).itemsize,
        )

        # Invalid shape dimensions but correct number of elements
        with pytest.raises(ValueError):
            channel.set_chunk(0, np.zeros((width, 1), dtype))

        # Incorrect number of elements
        with pytest.raises(ValueError):
            channel.set_chunk(0, np.zeros((width + 20), dtype))

        # Invalid chunk index
        with pytest.raises(IndexError):
            channel.set_chunk(height + 100, np.zeros((width), dtype))

    def test_iter_over_channel(self, width: int, height: int, dtype: npt.DTypeLike):
        arr = np.zeros((height, width), dtype)
        channel = compressed.Channel(
            arr,
            width,
            height,
        )
        
        buffer = np.ndarray((channel.chunk_elems(),), dtype= channel.dtype)
        for i in range(channel.num_chunks() - 1):
            channel.get_chunk(i, buffer)
            buffer[:] = i
            channel.set_chunk(i, buffer)

        final_buffer = channel.get_chunk(channel.num_chunks() -1)
        final_buffer[:] = channel.num_chunks() - 1
        channel.set_chunk(channel.num_chunks() -1, final_buffer)


        # check that it is all correct
        for i in range(channel.num_chunks()):
            chunk = channel.get_chunk(i)

            assert np.all(chunk == i)

def test_codec_defaults():
    # 1024 * 2 bytes divides every default chunk size, so the scanline alignment is a no-op.
    data = np.arange(1024 * 64, dtype=np.uint16).reshape(64, 1024)

    channel = compressed.Channel(data, 1024, 64, codec=compressed.Codec.zstd)
    assert channel.level() == 4
    assert channel.block_bytes() == 32 * 1024
    assert channel.chunk_bytes() == 16 * 1024 * 1024

    channel = compressed.Channel(
        data, 1024, 64, codec=compressed.Codec.zstd, level=2, block_bytes=16 * 1024, chunk_bytes=512 * 1024
    )
    assert channel.level() == 2
    assert channel.block_bytes() == 16 * 1024
    assert channel.chunk_bytes() == 512 * 1024

    image = compressed.Image(np.uint16, [data], 1024, 64, ["R"], codec=compressed.Codec.lz4)
    assert image.block_bytes() == 64 * 1024
    assert image.chunk_bytes() == 16 * 1024 * 1024
    # An added channel keeps the image's block/chunk size, its level follows its own codec.
    image.add_channel(data, 1024, 64, "G", codec=compressed.Codec.zstd)
    assert image.chunk_bytes() == 16 * 1024 * 1024
    assert image.channels()[1].level() == 4


def test_strided_chunk_buffers_are_rejected():
    # Chunks are copied contiguously, so a strided view would be misread (set_chunk) or overrun (get_chunk).
    channel = compressed.Channel(np.arange(64 * 64, dtype=np.float32).reshape(64, 64), 64, 64)
    strided = np.zeros(channel.chunk_elems(0) * 2, np.float32)[::2]
    with pytest.raises(ValueError):
        channel.set_chunk(0, strided)
    with pytest.raises(ValueError):
        channel.get_chunk(0, strided)


def test_compression_options_are_keyword_only():
    data = np.zeros((4, 8), np.float32)
    with pytest.raises(TypeError):
        compressed.Channel(data, 8, 4, compressed.Codec.zstd)
    channel = compressed.Channel.full(np.float32, 8, 4, 1.5, codec=compressed.Codec.zstd, level=3)
    assert channel.shape == (4, 8)
    assert channel.codec() == compressed.Codec.zstd
    assert channel.level() == 3
    assert np.all(channel.get_decompressed() == 1.5)
    with pytest.raises(ValueError):
        compressed.Channel(data, 8, 4, level=10)
