import unittest

import compressed_image


class TestEnums(unittest.TestCase):

    def test_enums_are_registered(self):
        # Simply check that these were built/registered correctly, no additional testing is necessary
        compressed_image.Codec.blosclz
        compressed_image.Codec.lz4
        compressed_image.Codec.lz4hc
        compressed_image.Codec.zstd

    def test_gpu_enums_are_registered(self):
        # The nvcomp-backed GPU codecs must be selectable from python (they fall back to a CPU
        # equivalent when CUDA is unavailable).
        compressed_image.Codec.lz4_gpu
        compressed_image.Codec.snappy_gpu
        compressed_image.Codec.zstd_gpu
        compressed_image.Codec.deflate_gpu
        compressed_image.Codec.gdeflate_gpu
        compressed_image.Codec.cascaded_gpu
