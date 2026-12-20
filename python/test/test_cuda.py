import os
import sys
import unittest

import compressed_image


class TestCudaSubmodule(unittest.TestCase):

    def test_importable_as_a_submodule(self):
        # `cuda` is a pybind11 submodule rather than a file on disk, so plain `import` only
        # works because __init__.py registers it in sys.modules. Guard that it stays that way.
        import compressed_image.cuda
        from compressed_image.cuda import available

        self.assertIs(compressed_image.cuda, sys.modules["compressed_image.cuda"])
        self.assertIs(available, compressed_image.cuda.available)


class TestCudaAvailability(unittest.TestCase):
    # Everything in this class must work on a machine with no gpu at all - diagnosing such a
    # machine is what these functions exist for - so nothing here is skipped when CUDA is absent.

    def test_available(self):
        self.assertIsInstance(compressed_image.cuda.available(), bool)

    def test_unavailable_reason_agrees_with_available(self):
        reason = compressed_image.cuda.unavailable_reason()
        if compressed_image.cuda.available():
            self.assertIsNone(reason)
        else:
            self.assertIsInstance(reason, str)
            self.assertTrue(reason)

    def test_will_use_gpu(self):
        available = compressed_image.cuda.available()
        # A cpu codec is never routed to the gpu, whatever the machine looks like.
        self.assertFalse(compressed_image.cuda.will_use_gpu(compressed_image.Codec.zstd))
        self.assertEqual(
            compressed_image.cuda.will_use_gpu(compressed_image.Codec.zstd_gpu), available
        )

    def test_versions(self):
        for version in (
            compressed_image.cuda.runtime_version(),
            compressed_image.cuda.driver_version(),
        ):
            self.assertEqual(len(version), 2)
            self.assertTrue(all(isinstance(part, int) for part in version))

        nvcomp = compressed_image.cuda.nvcomp_version()
        self.assertEqual(len(nvcomp), 3)
        # Compiled in from the headers, so it is known even with nothing installed.
        self.assertGreater(nvcomp[0], 0)

    def test_gpu_settings(self):
        settings = compressed_image.cuda.get_gpu_settings()
        original_lanes = settings.lanes
        settings.lanes = 1
        compressed_image.cuda.set_gpu_settings(settings)
        try:
            self.assertEqual(compressed_image.cuda.get_gpu_settings().lanes, 1)
        finally:
            settings.lanes = original_lanes
            compressed_image.cuda.set_gpu_settings(settings)
        settings.lanes = 5
        with self.assertRaises(ValueError):
            compressed_image.cuda.set_gpu_settings(settings)

    def test_filters_available(self):
        filters = compressed_image.cuda.filters_available()
        self.assertEqual(
            set(filters), {"bytedelta", "delta", "fmap", "shuffle", "xordelta", "zigzag", "signmag", "bitshuffle", "med", "hilbert", "planepack", "f2h", "med2", "q255", "q65535"}
        )
        self.assertTrue(all(isinstance(value, bool) for value in filters.values()))

    def test_library_paths(self):
        paths = compressed_image.cuda.library_paths()
        self.assertEqual(
            set(paths),
            {"cudart", "nvcomp", "bytedelta", "delta", "fmap", "shuffle", "xordelta", "zigzag", "signmag", "bitshuffle", "med", "hilbert", "planepack", "f2h", "med2", "q255", "q65535"},
        )
        for name, path in paths.items():
            self.assertTrue(path is None or isinstance(path, str), name)

    def test_library_paths_agree_with_filters_available(self):
        # A loaded plugin must have a path and a missing one must not; if these ever disagree
        # the diagnostic is lying about the thing it exists to diagnose.
        paths = compressed_image.cuda.library_paths()
        for name, loaded in compressed_image.cuda.filters_available().items():
            self.assertEqual(loaded, paths[name] is not None, name)

    def test_report(self):
        report = compressed_image.cuda.report()
        self.assertIsInstance(report, str)
        for section in ("available", "devices", "filter plugins", "resolved libraries"):
            self.assertIn(section, report)


class TestBuildVariant(unittest.TestCase):
    """The packaging contract of the three wheels (compressed-image, -cu12, -cu13).

    Runs on a machine with no gpu: loading cudart, nvcomp and the plugins only needs the
    files to be there (they attach to the driver lazily), so what these check is that the
    gpu wheels are self-contained and the cpu wheel never goes looking.
    """

    def test_build_variant(self):
        self.assertIn(compressed_image.cuda.build_variant(), ("cpu", "cu12", "cu13"))

    def test_cpu_variant_ships_nothing_and_says_so(self):
        if compressed_image.cuda.build_variant() != "cpu":
            self.skipTest("gpu variant")
        self.assertFalse(compressed_image.cuda.available())
        self.assertIn("cpu-only", compressed_image.cuda.unavailable_reason())
        self.assertEqual(compressed_image.cuda.device_count(), 0)
        self.assertFalse(any(compressed_image.cuda.filters_available().values()))
        self.assertTrue(all(path is None for path in compressed_image.cuda.library_paths().values()))

    def test_gpu_variant_resolves_everything_from_inside_the_package(self):
        variant = compressed_image.cuda.build_variant()
        if variant == "cpu":
            self.skipTest("cpu variant")

        package_dir = os.path.dirname(os.path.abspath(compressed_image.__file__))
        paths = compressed_image.cuda.library_paths()
        # cudart is only exercised here on the platforms it ships for.
        expected = {"cudart", "nvcomp", "bytedelta", "delta", "fmap", "shuffle", "xordelta", "zigzag", "signmag", "bitshuffle", "med", "hilbert", "planepack", "f2h", "med2", "q255", "q65535"}
        for name in expected:
            path = paths[name]
            self.assertIsNotNone(path, f"{name} did not load: {compressed_image.cuda.report()}")
            self.assertTrue(
                os.path.abspath(path).lower().startswith(package_dir.lower()),
                f"{name} resolved outside the package: {path}",
            )

        # The cudart that loaded has to be the major the extension was built against - that
        # is the whole point of shipping it. The name carries the major on both platforms.
        major = variant[2:]
        self.assertIn(major, os.path.basename(paths["cudart"]))
        # Windows cudart cannot report its version without a driver (the CI runners have none).
        if compressed_image.cuda.driver_version()[0]:
            self.assertEqual(compressed_image.cuda.runtime_version()[0], int(major))


class TestCudaDevices(unittest.TestCase):

    def test_counts_are_consistent(self):
        count = compressed_image.cuda.device_count()
        names = compressed_image.cuda.device_names()
        devices = compressed_image.cuda.devices()

        self.assertGreaterEqual(count, 0)
        self.assertEqual(len(names), count)
        self.assertEqual(len(devices), count)

        if count:
            self.assertGreaterEqual(compressed_image.cuda.current_device(), 0)
        else:
            self.assertEqual(compressed_image.cuda.current_device(), -1)

        # The device queries report what the CUDA runtime sees, which is a weaker condition than
        # the gpu path being usable: nvcomp can be the missing piece. The reverse cannot happen.
        if compressed_image.cuda.available():
            self.assertGreater(count, 0)

    def test_device_queries_raise_without_a_gpu(self):
        if compressed_image.cuda.device_count():
            self.skipTest("a gpu is present")
        # These have no meaningful sentinel to return, so they must fail loudly rather than
        # hand back something that looks like an answer.
        for call in (
            compressed_image.cuda.properties,
            compressed_image.cuda.name,
            compressed_image.cuda.memory_info,
        ):
            with self.assertRaises(RuntimeError):
                call()
        with self.assertRaises(RuntimeError):
            compressed_image.cuda.set_device(0)

    def test_properties(self):
        if not compressed_image.cuda.device_count():
            self.skipTest("no gpu available")

        props = compressed_image.cuda.properties()
        self.assertEqual(props.index, compressed_image.cuda.current_device())
        self.assertEqual(props.name, compressed_image.cuda.name())
        self.assertGreater(props.total_memory, 0)
        self.assertGreater(props.multiprocessor_count, 0)
        self.assertEqual(len(props.compute_capability), 2)
        self.assertIsInstance(props.integrated, bool)
        self.assertIn(props.name, repr(props))

        # The explicit-index form must agree with the default-to-current form.
        self.assertEqual(
            compressed_image.cuda.properties(props.index).name, props.name
        )
        self.assertEqual(
            [device.name for device in compressed_image.cuda.devices()],
            compressed_image.cuda.device_names(),
        )

    def test_memory_info(self):
        if not compressed_image.cuda.device_count():
            self.skipTest("no gpu available")

        free, total = compressed_image.cuda.memory_info()
        self.assertGreater(total, 0)
        self.assertGreaterEqual(total, free)
        self.assertEqual(
            compressed_image.cuda.memory_info(compressed_image.cuda.current_device())[1], total
        )

    def test_device_context_manager_restores_the_previous_device(self):
        if not compressed_image.cuda.device_count():
            self.skipTest("no gpu available")

        previous = compressed_image.cuda.current_device()
        target = compressed_image.cuda.device_count() - 1
        with compressed_image.cuda.device(target) as index:
            self.assertEqual(index, target)
            self.assertEqual(compressed_image.cuda.current_device(), target)
        self.assertEqual(compressed_image.cuda.current_device(), previous)

    def test_device_context_manager_restores_on_exception(self):
        if not compressed_image.cuda.device_count():
            self.skipTest("no gpu available")

        previous = compressed_image.cuda.current_device()
        with self.assertRaises(ValueError):
            with compressed_image.cuda.device(compressed_image.cuda.device_count() - 1):
                raise ValueError("boom")
        self.assertEqual(compressed_image.cuda.current_device(), previous)


class TestScratchPool(unittest.TestCase):

    def test_queries_and_clear(self):
        self.assertGreaterEqual(compressed_image.scratch_pool_cached_bytes(), 0)
        self.assertGreaterEqual(compressed_image.scratch_pool_cached_buffers(), 0)

        compressed_image.clear_scratch_pool()
        self.assertEqual(compressed_image.scratch_pool_cached_bytes(), 0)
        self.assertEqual(compressed_image.scratch_pool_cached_buffers(), 0)
