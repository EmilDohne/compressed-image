import unittest

import compressed_image


class TestPublicNamespace(unittest.TestCase):

    def test_import_scaffolding_is_not_exposed(self):
        # The names that __init__.py uses to find the extension are not part of the public API.
        for name in ("os", "sys", "importlib", "Path", "TYPE_CHECKING", "lib", "lib64"):
            self.assertFalse(
                hasattr(compressed_image, name),
                f"compressed_image.{name} leaked into the public namespace",
            )

    def test_public_api_is_exported(self):
        for name in (
            "Codec",
            "Levels",
            "Channel",
            "Image",
            "cuda",
            "clear_scratch_pool",
            "scratch_pool_cached_bytes",
            "scratch_pool_cached_buffers",
        ):
            self.assertIn(name, compressed_image.__all__)
            self.assertTrue(hasattr(compressed_image, name))
