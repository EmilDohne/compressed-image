"""Compressing from and decompressing into GPU memory through ``__cuda_array_interface__``.

``DeviceArray`` below is a minimal interface provider backed by cudaMalloc from the cudart that ships with the
package, so these tests need neither CuPy nor PyTorch; interop tests for those run when they are installed.
"""
import ctypes
import glob
import os
import unittest

import numpy as np

import compressed_image


def _load_cudart():
    package_dir = os.path.dirname(compressed_image.__file__)
    patterns = ("cudart64_*.dll", "libcudart.so.*")
    for pattern in patterns:
        matches = glob.glob(os.path.join(package_dir, "**", pattern), recursive=True)
        if matches:
            return ctypes.CDLL(matches[0])
    return None


_CUDART = _load_cudart() if compressed_image.cuda.available() else None
_H2D, _D2H = 1, 2


class DeviceArray:
    """A C-contiguous device buffer exposing ``__cuda_array_interface__`` (test helper)."""

    def __init__(self, shape, dtype, stream=None, readonly=False):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.stream = stream
        self.readonly = readonly
        self.nbytes = int(np.prod(self.shape)) * self.dtype.itemsize
        self.ptr = ctypes.c_void_p()
        assert _CUDART.cudaMalloc(ctypes.byref(self.ptr), ctypes.c_size_t(self.nbytes)) == 0

    @classmethod
    def from_numpy(cls, array, **kwargs):
        array = np.ascontiguousarray(array)
        device = cls(array.shape, array.dtype, **kwargs)
        assert _CUDART.cudaMemcpy(device.ptr, array.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(device.nbytes), _H2D) == 0
        return device

    def to_numpy(self):
        _CUDART.cudaDeviceSynchronize()
        host = np.empty(self.shape, self.dtype)
        assert _CUDART.cudaMemcpy(host.ctypes.data_as(ctypes.c_void_p), self.ptr, ctypes.c_size_t(self.nbytes), _D2H) == 0
        return host

    @property
    def __cuda_array_interface__(self):
        return {
            "shape": self.shape,
            "typestr": self.dtype.str,
            "data": (self.ptr.value, self.readonly),
            "version": 3,
            "strides": None,
            "stream": self.stream,
        }

    def __del__(self):
        if _CUDART is not None and self.ptr:
            _CUDART.cudaFree(self.ptr)


def _pattern(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    height, width = shape
    ramp = np.add.outer(np.arange(height), np.arange(width)).astype(np.float64)
    if np.dtype(dtype).kind == "f":
        values = (ramp / ramp.max() + rng.normal(0, 0.01, shape)).astype(dtype)
        values.flat[::97] = np.nan  # NaNs must survive bit-exactly
        return values
    info = np.iinfo(dtype)
    return ((ramp + rng.integers(0, 4, shape)) % (info.max + 1)).astype(dtype)


def _bits(array):
    return np.ascontiguousarray(array).view(np.uint8)


SHAPE = (300, 700)
DTYPES = (np.float32, np.float16, np.uint16, np.uint32, np.uint8)
CODECS = (compressed_image.Codec.lz4_gpu, compressed_image.Codec.zstd_gpu, compressed_image.Codec.lz4)


@unittest.skipUnless(_CUDART is not None, "requires a usable CUDA device")
class TestCudaArrays(unittest.TestCase):

    def test_channel_round_trip(self):
        for dtype in DTYPES:
            for codec in CODECS:
                with self.subTest(dtype=np.dtype(dtype).name, codec=str(codec)):
                    source = _pattern(SHAPE, dtype, 1)
                    channel = compressed_image.Channel.from_cuda(
                        DeviceArray.from_numpy(source), codec=codec, chunk_bytes=65536
                    )
                    np.testing.assert_array_equal(_bits(channel.get_decompressed()), _bits(source))

                    out = DeviceArray(SHAPE, dtype)
                    channel.decompress_into(out)
                    np.testing.assert_array_equal(_bits(out.to_numpy()), _bits(source))

    def test_region_into_device_memory(self):
        x, y, w, h = 17, 41, 333, 150
        for codec in CODECS:
            with self.subTest(codec=str(codec)):
                channels = [_pattern(SHAPE, np.float32, 1), np.full(SHAPE, 3.0, np.float32)]
                image = compressed_image.Image(
                    np.float32, channels, SHAPE[1], SHAPE[0], ["R", "G"], codec=codec, chunk_bytes=65536
                )
                outs = [DeviceArray((h, w), np.float32) for _ in channels]
                image.decompress_into(outs, region=(x, y, w, h))
                for out, source in zip(outs, channels):
                    np.testing.assert_array_equal(_bits(out.to_numpy()), _bits(source[y:y + h, x:x + w]))

                out = DeviceArray((h, w), np.float32, stream=2)
                image["R"].decompress_into(out, region=(x, y, w, h))
                np.testing.assert_array_equal(_bits(out.to_numpy()), _bits(channels[0][y:y + h, x:x + w]))

    def test_image_round_trip_with_constant_channels(self):
        for dtype in DTYPES:
            with self.subTest(dtype=np.dtype(dtype).name):
                channels = [
                    _pattern(SHAPE, dtype, 1),
                    np.full(SHAPE, 7, dtype),
                    np.zeros(SHAPE, dtype),
                    _pattern(SHAPE, dtype, 2),
                ]
                image = compressed_image.Image.from_cuda(
                    [DeviceArray.from_numpy(c) for c in channels],
                    channel_names=["R", "G", "B", "A"],
                    codec=compressed_image.Codec.zstd_gpu,
                    chunk_bytes=65536,
                )
                self.assertEqual(image.get_channel_names(), ["R", "G", "B", "A"])
                outs = [DeviceArray(SHAPE, dtype) for _ in channels]
                image.decompress_into(outs)
                for out, expected in zip(outs, channels):
                    np.testing.assert_array_equal(_bits(out.to_numpy()), _bits(expected))

    def test_host_compressed_image_decompresses_into_device_memory(self):
        channels = [_pattern(SHAPE, np.float32, 3), np.full(SHAPE, 1.5, np.float32)]
        image = compressed_image.Image(
            np.float32, channels, SHAPE[1], SHAPE[0], codec=compressed_image.Codec.lz4_gpu
        )
        outs = [DeviceArray(SHAPE, np.float32, stream=2) for _ in channels]  # per-thread default stream: async
        image.decompress_into(outs)
        for out, expected in zip(outs, channels):
            np.testing.assert_array_equal(_bits(out.to_numpy()), _bits(expected))

    def test_numpy_decompress_into(self):
        for dtype in DTYPES:
            for codec in CODECS:
                with self.subTest(dtype=np.dtype(dtype).name, codec=str(codec)):
                    channels = [_pattern(SHAPE, dtype, 1), np.full(SHAPE, 7, dtype), _pattern(SHAPE, dtype, 2)]
                    image = compressed_image.Image(
                        dtype, channels, SHAPE[1], SHAPE[0], codec=codec, chunk_bytes=65536
                    )
                    outs = [np.empty(SHAPE, dtype) for _ in channels]
                    image.decompress_into(outs)
                    for out, expected in zip(outs, channels):
                        np.testing.assert_array_equal(_bits(out), _bits(expected))
                    image.decompress_into(outs)  # reused buffers
                    for out, expected in zip(outs, channels):
                        np.testing.assert_array_equal(_bits(out), _bits(expected))
                    for got, expected in zip(image.get_decompressed(), channels):
                        np.testing.assert_array_equal(_bits(got), _bits(expected))

                    out = np.empty(SHAPE, dtype)
                    image.channel(2).decompress_into(out)
                    np.testing.assert_array_equal(_bits(out), _bits(channels[2]))
                    np.testing.assert_array_equal(_bits(image.channel(2).get_decompressed()), _bits(channels[2]))

    def test_invalid_numpy_arguments(self):
        channels = [_pattern(SHAPE, np.float32, 5), _pattern(SHAPE, np.float32, 6)]
        image = compressed_image.Image(
            np.float32, channels, SHAPE[1], SHAPE[0], codec=compressed_image.Codec.zstd_gpu
        )
        channel = image.channel(0)
        with self.assertRaises(TypeError):
            channel.decompress_into(np.empty(SHAPE, np.float64))
        with self.assertRaises(ValueError):
            channel.decompress_into(np.empty((10, 10), np.float32))
        with self.assertRaises(ValueError):
            channel.decompress_into(np.empty((SHAPE[1], SHAPE[0]), np.float32).T)  # not C-contiguous
        readonly = np.empty(SHAPE, np.float32)
        readonly.flags.writeable = False
        with self.assertRaises(ValueError):
            channel.decompress_into(readonly)
        with self.assertRaises(ValueError):
            image.decompress_into([np.empty(SHAPE, np.float32)])  # one array for two channels
        with self.assertRaises(TypeError):
            image.decompress_into([np.empty(SHAPE, np.float32), DeviceArray(SHAPE, np.float32)])  # mixed

    def test_invalid_arguments(self):
        source = _pattern(SHAPE, np.float32, 4)
        with self.assertRaises(TypeError):
            compressed_image.Channel.from_cuda(source)  # a host numpy array
        channel = compressed_image.Channel.from_cuda(DeviceArray.from_numpy(source))
        with self.assertRaises(TypeError):
            channel.decompress_into(DeviceArray(SHAPE, np.uint16))
        with self.assertRaises(ValueError):
            channel.decompress_into(DeviceArray((10, 10), np.float32))
        with self.assertRaises(ValueError):
            channel.decompress_into(DeviceArray(SHAPE, np.float32, readonly=True))

        class HostPointer:
            __cuda_array_interface__ = {
                "shape": SHAPE, "typestr": "<f4", "data": (source.ctypes.data, False), "version": 3, "strides": None,
            }
        with self.assertRaises(ValueError):
            channel.decompress_into(HostPointer())


@unittest.skipUnless(_CUDART is not None, "requires a usable CUDA device")
class TestCudaLibraryInterop(unittest.TestCase):

    def test_cupy(self):
        try:
            import cupy
        except ImportError:
            self.skipTest("cupy is not installed")
        source = cupy.asarray(_pattern(SHAPE, np.float32, 5))
        channel = compressed_image.Channel.from_cuda(source)
        out = cupy.empty_like(source)
        channel.decompress_into(out)
        cupy.cuda.get_current_stream().synchronize()
        np.testing.assert_array_equal(_bits(cupy.asnumpy(out)), _bits(cupy.asnumpy(source)))

    def test_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        if not torch.cuda.is_available():
            self.skipTest("torch has no cuda")
        source = torch.from_numpy(_pattern(SHAPE, np.float32, 6)).cuda()
        channel = compressed_image.Channel.from_cuda(source)
        out = torch.empty_like(source)
        channel.decompress_into(out)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out.view(torch.int32), source.view(torch.int32)))


if __name__ == "__main__":
    unittest.main()
