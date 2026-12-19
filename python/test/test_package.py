import unittest

import compressed_image


class TestPublicNamespace(unittest.TestCase):

    def test_import_scaffolding_is_not_exposed(self):
        # __init__.py has to import os/sys/pathlib to locate the extension, and the extension
        # itself lives in a private `lib`/`lib64` subdirectory. None of that belongs on
        # `compressed_image.` - it only clutters tab-completion and invites people to depend
        # on a layout that differs between the wheels and a local build.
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
