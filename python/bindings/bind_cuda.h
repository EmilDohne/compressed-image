#pragma once

#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>

#include "compressed/cuda/gpu.h"
#include "compressed/cuda/memory.h"
#include "compressed/enums.h"

namespace py = pybind11;


namespace compressed_py
{
    namespace detail
    {
        /// Throw a python-visible error when there is no cuda device to talk to.
        ///
        /// Used by the queries that cannot return a meaningful sentinel - there is no sensible "no
        /// device" answer to "how much memory does device 0 have". The purely informational queries
        /// deliberately do not call this: they have to keep working on a machine with no gpu, since
        /// diagnosing that machine is the entire point of them.
        ///
        /// Note this checks `has_devices` and not `is_available`: selecting a device or reading its
        /// memory does not involve nvcomp, so a missing nvcomp must not make them fail.
        inline void require_devices()
        {
            if (compressed::cuda::has_devices())
            {
                return;
            }
            // The runtime not being there at all (cpu build, cudart failed to load) is a better
            // answer than "no device"; a missing nvcomp on the other hand is irrelevant here.
            const bool runtime_missing =
                !compressed::cuda::build_has_gpu_support() || !compressed::cuda::cuda_api::instance().available();
            if (const auto reason = compressed::cuda::unavailable_reason(); reason && runtime_missing)
            {
                throw std::runtime_error("compressed_image.cuda: " + *reason);
            }
            throw std::runtime_error("compressed_image.cuda: the cuda runtime reports no usable device");
        }

        /// Resolve an optional device argument to an explicit index, defaulting to the active device.
        inline int resolve_device(const std::optional<int> device)
        {
            return device ? *device : compressed::cuda::current_device();
        }

        /// Wrapper around the `compressed::cuda::device_guard` context manager for python. Locks only on `enter`
        /// so constructing it in-place without a `with device(i)` does nothing.
        struct device_scope
        {
            explicit device_scope(const int device)
                : m_device(device)
            {
            }

            int enter()
            {
                detail::require_devices();
                m_guard.emplace(m_device);
                return m_device;
            }

            void exit()
            {
                m_guard.reset();
            }

            int device() const
            {
                return m_device;
            }

        private:
            int m_device;
            std::optional<compressed::cuda::device_guard> m_guard;
        };
    } // namespace detail


    /// Bind the `compressed_image.cuda` submodule: gpu availability, device selection and the
    /// diagnostics that explain a silent fallback to the cpu.
    void bind_cuda(py::module_& m)
    {
#if defined(_MSC_VER)
        // On the cpu variant `build_has_gpu_support()` is a compile-time false, so msvc can prove
        // that `require_devices()` always throws and flags everything after each call as
        // unreachable (C4702, an error under /WX). That is the intended behaviour of that
        // variant, not dead code to remove.
#pragma warning(push)
#pragma warning(disable : 4702)
#endif


        auto cuda = m.def_submodule("cuda", R"doc(
Module housing various cuda-related utility functions. These allow you to check whether a cuda-device is available
and its properties. If this is the CPU build of compressed-image these functions are still valid.
        )doc");

        cuda.attr("__name__") = "compressed_image.cuda";

        // --------------------------------------------------------------------------------------
        // Device properties
        // --------------------------------------------------------------------------------------

        py::class_<compressed::cuda::device_info>(cuda, "DeviceProperties", R"doc(
A flattened summary of one CUDA device.

A subset of `cudaDeviceProp` holding compression relevant fields of a given discrete GPU.
        )doc")
            .def_readonly(
                "index",
                &compressed::cuda::device_info::index,
                "The device index, as passed to :func:`set_device`.")
            .def_readonly(
                "name",
                &compressed::cuda::device_info::name,
                "Marketing name, e.g. 'NVIDIA GeForce RTX 5080'.")
            .def_readonly(
                "pci_bus_id",
                &compressed::cuda::device_info::pci_bus_id,
                "domain:bus:device, stable across reboots.")
            .def_readonly(
                "compute_capability",
                &compressed::cuda::device_info::compute_capability,
                "(major, minor) compute capability.")
            .def_readonly("total_memory", &compressed::cuda::device_info::total_memory, "Total device memory in bytes.")
            .def_readonly(
                "multiprocessor_count",
                &compressed::cuda::device_info::multiprocessor_count,
                "The number of streaming multiprocessors.")
            .def_readonly(
                "memory_bus_width",
                &compressed::cuda::device_info::memory_bus_width,
                "Global memory bus width in bits.")
            .def_readonly(
                "memory_clock_rate",
                &compressed::cuda::device_info::memory_clock_rate,
                "Peak memory clock in kHz.")
            .def_readonly("l2_cache_size", &compressed::cuda::device_info::l2_cache_size, "L2 cache size in bytes.")
            .def_readonly(
                "integrated",
                &compressed::cuda::device_info::integrated,
                "Whether the gpu shares its memory with the host.")
            .def(
                "__repr__",
                [](const compressed::cuda::device_info& self)
                {
                    return std::format(
                        "compressed_image.cuda.DeviceProperties(index={}, name='{}', "
                        "compute_capability=({}, {}), total_memory={})",
                        self.index,
                        self.name,
                        self.compute_capability.first,
                        self.compute_capability.second,
                        self.total_memory);
                });

        py::class_<detail::device_scope>(cuda, "device", R"doc(
Context manager that makes `index` the active CUDA device for the duration of a ``with`` block,
restoring the previously active device on exit.

.. code-block:: python

    with compressed_image.cuda.device(1):
        ...

:raises RuntimeError: if there is no usable CUDA device.
        )doc")
            .def(py::init<int>(), py::arg("index"))
            .def("__enter__", &detail::device_scope::enter)
            .def(
                "__exit__",
                [](detail::device_scope& self, const py::object&, const py::object&, const py::object&)
                {
                    self.exit();
                    return false;
                })
            .def(
                "__repr__",
                [](const detail::device_scope& self)
                { return std::format("compressed_image.cuda.device({})", self.device()); });

        // --------------------------------------------------------------------------------------
        // Availability
        // --------------------------------------------------------------------------------------

        cuda.def("build_variant", []() { return std::string(compressed::cuda::build_variant()); }, R"doc(
Which gpu variant of compressed-image this is: ``'cpu'``, ``'cu12'`` or ``'cu13'``.

The ``compressed-image`` package on PyPI is the cpu-only build: it ships none of the gpu components
and the ``*_gpu`` codecs always fall back to their cpu equivalents. ``compressed-image-cu12`` and
``compressed-image-cu13`` ship everything (the CUDA runtime, nvcomp, the filter kernels) and need
nothing but an nvidia driver new enough for that CUDA version - no toolkit install.

:returns: The variant name.
        )doc");

        cuda.def("available", []() { return compressed::cuda::is_available(); }, R"doc(
Check whether the CUDA runtime, the nvcomp library and at least one CUDA device are all available.

When this returns False, the ``*_gpu`` codecs still work but transparently fall back to their CPU
equivalents (see compressed_image.Codec). Use :func:`unavailable_reason` to find out which of the
three is missing.

:returns: True if compression/decompression can run on the GPU, otherwise False.
        )doc");

        cuda.def("unavailable_reason", []() { return compressed::cuda::unavailable_reason(); }, R"doc(
Explain why the gpu path is unavailable.

Distinguishes the three independent causes: the CUDA runtime not loading, nvcomp not loading, and
no usable device being present. Pair with :func:`library_paths` when the cause is a load failure.

:returns: A human-readable reason, or None when the gpu path is available.
        )doc");

        cuda.def(
            "will_use_gpu",
            [](const compressed::enums::codec codec) { return compressed::cuda::will_use_gpu(codec); },
            py::arg("codec"),
            R"doc(
Check whether a given codec will actually run on the gpu.

A cpu codec always answers False - it was never going to use the gpu - and a gpu codec answers
whether it will run as asked or silently fall back to its cpu equivalent.

:param codec: The compressed_image.Codec to check.
:returns: True if this codec will run on the GPU on this machine.
        )doc");

        // --------------------------------------------------------------------------------------
        // Devices
        // --------------------------------------------------------------------------------------

        cuda.def(
            "device_count",
            []() { return compressed::cuda::has_devices() ? compressed::cuda::device_count() : 0; },
            R"doc(
Count the CUDA devices the runtime reports.

This can be non-zero while :func:`available` is False - the gpu is there but nvcomp could not be
loaded - which is exactly the case :func:`unavailable_reason` is for.

:returns: The number of CUDA devices, or 0 if the CUDA runtime is missing or sees no device.
        )doc");

        cuda.def(
            "current_device",
            []() { return compressed::cuda::has_devices() ? compressed::cuda::current_device() : -1; },
            R"doc(
:returns: The index of the currently active CUDA device, or -1 if there is none.
        )doc");

        cuda.def(
            "set_device",
            [](const int index)
            {
                detail::require_devices();
                compressed::cuda::set_device(index);
            },
            py::arg("index"),
            R"doc(
Make `index` the active CUDA device for the calling thread.

Prefer the :class:`device` context manager where the change should be scoped; this is the
unscoped form.

:param index: The device index to activate.
:raises RuntimeError: if there is no usable CUDA device.
        )doc");

        cuda.def(
            "device_names",
            []() -> std::vector<std::string>
            {
                if (!compressed::cuda::has_devices())
                {
                    return {};
                }
                return compressed::cuda::device_names();
            },
            R"doc(
:returns: The names of all CUDA devices, or an empty list if there are none.
        )doc");

        cuda.def(
            "name",
            [](const std::optional<int> index)
            {
                detail::require_devices();
                return compressed::cuda::describe_device(detail::resolve_device(index)).name;
            },
            py::arg("index") = py::none(),
            R"doc(
:param index: The device index, or None for the currently active device.
:returns: The marketing name of that device.
:raises RuntimeError: if there is no usable CUDA device.
        )doc");

        cuda.def(
            "properties",
            [](const std::optional<int> index)
            {
                detail::require_devices();
                return compressed::cuda::describe_device(detail::resolve_device(index));
            },
            py::arg("index") = py::none(),
            R"doc(
:param index: The device index, or None for the currently active device.
:returns: A :class:`DeviceProperties` for that device.
:raises RuntimeError: if there is no usable CUDA device.
        )doc");

        cuda.def("devices", []() { return compressed::cuda::describe_devices(); }, R"doc(
:returns: A :class:`DeviceProperties` per CUDA device, or an empty list if there are none.
        )doc");

        cuda.def(
            "memory_info",
            [](const std::optional<int> index)
            {
                detail::require_devices();
                return index ? compressed::cuda::memory_info(*index) : compressed::cuda::memory_info();
            },
            py::arg("device") = py::none(),
            R"doc(
Retrieve the free and total memory of a CUDA device, in bytes.

Note that free memory is a live figure and includes whatever every other process on the machine is
holding, so treat it as a budget hint rather than a guarantee.

:param device: The device index, or None for the currently active device.
:returns: A (free, total) tuple, in bytes.
:raises RuntimeError: if there is no usable CUDA device.
        )doc");

        // --------------------------------------------------------------------------------------
        // Versions and provenance
        // --------------------------------------------------------------------------------------

        cuda.def("runtime_version", []() { return compressed::cuda::runtime_version(); }, R"doc(
:returns: The CUDA runtime version as a (major, minor) tuple, or (0, 0) if it is not loaded.
        )doc");

        cuda.def("driver_version", []() { return compressed::cuda::driver_version(); }, R"doc(
Retrieve the version of the installed NVIDIA driver.

A driver older than the runtime is a common cause of gpu support failing on an otherwise correctly
configured machine.

:returns: The driver version as a (major, minor) tuple, or (0, 0) if no driver is installed.
        )doc");

        cuda.def("nvcomp_version", []() { return compressed::cuda::nvcomp_version(); }, R"doc(
Retrieve the nvcomp version this build was compiled against.

nvcomp exposes no runtime version symbol, so this describes what the extension expects rather than
what is loaded - which is the relevant number when a symbol fails to resolve.

:returns: The nvcomp version as a (major, minor, patch) tuple.
        )doc");

        cuda.def("filters_available", []() { return compressed::cuda::filters_available(); }, R"doc(
Report which of the CUDA filter plugins were successfully loaded.

The filter pipeline is what makes the gpu codecs competitive on image data. A plugin that fails to
load is not an error - the pipeline skips that filter and carries on - so the only symptom is a
worse compression ratio. This makes it visible.

Note that calling this forces the plugins to be loaded, which otherwise happens lazily on first
gpu use.

:returns: A dict of filter name to whether its plugin is loaded.
        )doc");

        cuda.def("library_paths", []() { return compressed::cuda::library_paths(); }, R"doc(
Report where each dynamically loaded component was actually resolved from.

Every library involved is opened by bare name, so which file wins is decided by the platform
loader - AddDllDirectory registrations, PATH, RUNPATH. When gpu support misbehaves the answer is
usually here: a second CUDA toolkit on PATH, or plugins that were never copied next to the
extension.

:returns: A dict of component name to its resolved path, with None where it is not loaded.
        )doc");

        cuda.def("report", []() { return compressed::cuda::report(); }, R"doc(
Build a printable summary of everything in this module.

Intended for bug reports: it answers "is the gpu path on, and if not why" in one block, without
the caller having to know which query to run.

:returns: A multi-line report string.
        )doc");

        py::class_<compressed::cuda::gpu_settings>(cuda, "GpuSettings", R"doc(
Tuning of the gpu path, see `get_gpu_settings` / `set_gpu_settings`. The defaults were tuned on one
RTX 5080; lower them to trade speed for VRAM.
        )doc")
            .def(py::init<>())
            .def_readwrite(
                "lanes",
                &compressed::cuda::gpu_settings::lanes,
                "Batches in flight per device, 1-4. Each holds its codec's scratch (~420 MB for zstd) plus about "
                "3x its batch in device memory.")
            .def_readwrite(
                "compress_batch_bytes",
                &compressed::cuda::gpu_settings::compress_batch_bytes,
                "Input bytes per batched compress call; None: per codec (16-128 MB).")
            .def_readwrite(
                "decompress_batch_bytes",
                &compressed::cuda::gpu_settings::decompress_batch_bytes,
                "Output bytes per batched decompress call.")
            .def_readwrite(
                "staging_bytes",
                &compressed::cuda::gpu_settings::staging_bytes,
                "Bytes of each of the two pinned host staging slots per device and lane; fixed once they exist.")
            .def_readwrite(
                "f2h",
                &compressed::cuda::gpu_settings::f2h,
                "float32 chunks holding half data take the f2h filter instead of fmap, per colour group (default on; "
                "decoding them needs the f2h plugin).")
            .def_readwrite(
                "quant",
                &compressed::cuda::gpu_settings::quant,
                "float / half chunks holding an integer image read as float (levels k / 255 or k / 65535) take the "
                "q255 / "
                "q65535 filter instead of fmap, per colour group (default on; decoding them needs the quant plugin).")
            .def_readwrite(
                "parent_cache_bytes",
                &compressed::cuda::gpu_settings::parent_cache_bytes,
                "Device bytes of decoded cross-channel parents kept for the next calls that need them (reading a "
                "colour "
                "group one channel at a time, iterator write-backs); 0 turns the cache off (default 256 MB).");

        cuda.def("get_gpu_settings", &compressed::cuda::get_gpu_settings, R"doc(
The current gpu settings; each batched call reads them once when it starts.

:returns: A copy: change it and pass it to `set_gpu_settings`.
        )doc");

        cuda.def("set_gpu_settings", &compressed::cuda::set_gpu_settings, py::arg("settings"), R"doc(
Change the gpu settings for the calls that start afterwards.

:raises ValueError: for lanes outside 1-4, a zero batch or staging size, or another staging size once the
                    staging slots exist.
        )doc");

#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    }
} // namespace compressed_py
