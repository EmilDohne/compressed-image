import unittest

import compressed_image


class TestEnums(unittest.TestCase):

    def test_enums_are_registered(self):
        compressed_image.Codec.blosclz
        compressed_image.Codec.lz4
        compressed_image.Codec.lz4hc
        compressed_image.Codec.zstd

    def test_gpu_enums_are_registered(self):
        # These exist with and without a gpu.
        compressed_image.Codec.lz4_gpu
        compressed_image.Codec.snappy_gpu
        compressed_image.Codec.zstd_gpu
        compressed_image.Codec.deflate_gpu
        compressed_image.Codec.gdeflate_gpu
        compressed_image.Codec.cascaded_gpu
