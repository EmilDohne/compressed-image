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
        /// \brief Throw an exception if there is no cuda device. This does not require nvcomp.
        ///
        /// \throws std::runtime_error with the reason.
        inline void require_devices()
        {
            if (compressed::cuda::has_devices())
            {
                return;
            }
            // The reason may also be a missing nvcomp, which is not relevant here.
            const bool runtime_missing =
                !compressed::cuda::build_has_gpu_support() || !compressed::cuda::cuda_api::instance().available();
            if (const auto reason = compressed::cuda::unavailable_reason(); reason && runtime_missing)
            {
                throw std::runtime_error("compressed_image.cuda: " + *reason);
            }
            throw std::runtime_error("compressed_image.cuda: the cuda runtime reports no usable device");
        }

        /// \brief The index of the given device, or of the active one if not set.
        inline int resolve_device(const std::optional<int> device)
        {
            return device ? *device : compressed::cuda::current_device();
        }

        /// \brief A `compressed::cuda::device_guard` as a context manager. The device is only changed by `enter`.
        struct device_scope
        {
            explicit device_scope(const int device)
                : m_device(device)
            {
            }

            int enter()
            {
                compressed_py::detail::require_devices();
                this->m_guard.emplace(this->m_device);
                return this->m_device;
            }

            void exit()
            {
                this->m_guard.reset();
            }

            int device() const
            {
                return this->m_device;
            }

        private:
            int m_device;
            std::optional<compressed::cuda::device_guard> m_guard;
        };
    } // namespace detail


    /// \brief Bind the `compressed_image.cuda` submodule.
    inline void bind_cuda(py::module_& m)
    {
#if defined(_MSC_VER)
        // `require_devices` always throws in the cpu variant, so msvc warns about unreachable code after it (C4702).
#pragma warning(push)
#pragma warning(disable : 4702)
#endif


        auto cuda = m.def_submodule("cuda", R"doc(
Module housing various cuda-related utility functions. These allow you to check whether a cuda-device is available
and its properties. If this is the CPU build of compressed-image these functions are still valid.
        )doc");

        cuda.attr("__name__") = "compressed_image.cuda";

        // ##########################################################################
        // Device properties
        // ##########################################################################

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

        py::class_<compressed_py::detail::device_scope>(cuda, "device", R"doc(
Context manager that makes `index` the active CUDA device for the duration of a ``with`` block,
restoring the previously active device on exit.

.. code-block:: python

    with compressed_image.cuda.device(1):
        ...

:raises RuntimeError: if there is no usable CUDA device.
        )doc")
            .def(py::init<int>(), py::arg("index"))
            .def("__enter__", &compressed_py::detail::device_scope::enter)
            .def(
                "__exit__",
                [](compressed_py::detail::device_scope& self, const py::object&, const py::object&, const py::object&)
                {
                    self.exit();
                    return false;
                })
            .def(
                "__repr__",
                [](const compressed_py::detail::device_scope& self)
                { return std::format("compressed_image.cuda.device({})", self.device()); });

        // ##########################################################################
        // Availability
        // ##########################################################################

        cuda.def("build_variant", []() { return std::string(compressed::cuda::build_variant()); }, R"doc(
Which gpu variant of compressed-image this is: ``'cpu'``, ``'cu12'`` or ``'cu13'``.

The ``compressed-image`` package on PyPI is the cpu-only build, where the ``*_gpu`` codecs always fall
back to their cpu equivalents. ``compressed-image-cu12`` and ``compressed-image-cu13`` include the CUDA
runtime, nvcomp and the filter kernels, and only need an nvidia driver that supports this CUDA version.

:returns: The variant name.
        )doc");

        cuda.def("available", []() { return compressed::cuda::is_available(); }, R"doc(
Check whether the CUDA runtime, the nvcomp library and at least one CUDA device are all available.

When this returns False, the ``*_gpu`` codecs still work but fall back to their CPU equivalents
(see compressed_image.Codec). Use :func:`unavailable_reason` to find out which of the
three is missing.

:returns: True if compression/decompression can run on the GPU, otherwise False.
        )doc");

        cuda.def("unavailable_reason", []() { return compressed::cuda::unavailable_reason(); }, R"doc(
Explain why the gpu path is unavailable.

This is either the CUDA runtime or nvcomp not loading, or no usable device being present. Use
:func:`library_paths` to find out more about a library that does not load.

:returns: A human-readable reason, or None when the gpu path is available.
        )doc");

        cuda.def(
            "will_use_gpu",
            [](const compressed::enums::codec codec) { return compressed::cuda::will_use_gpu(codec); },
            py::arg("codec"),
            R"doc(
Check whether a given codec will actually run on the gpu.

This is always False for cpu codecs, and for gpu codecs that fall back to their cpu equivalent.

:param codec: The compressed_image.Codec to check.
:returns: True if this codec will run on the GPU on this machine.
        )doc");

        // ##########################################################################
        // Devices
        // ##########################################################################

        cuda.def(
            "device_count",
            []() { return compressed::cuda::has_devices() ? compressed::cuda::device_count() : 0; },
            R"doc(
Count the CUDA devices the runtime reports.

This can be non-zero while :func:`available` is False if nvcomp could not be loaded, see
:func:`unavailable_reason`.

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
                compressed_py::detail::require_devices();
                compressed::cuda::set_device(index);
            },
            py::arg("index"),
            R"doc(
Make `index` the active CUDA device for the calling thread.

Use the :class:`device` context manager to restore the previous device afterwards.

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
                compressed_py::detail::require_devices();
                return compressed::cuda::describe_device(compressed_py::detail::resolve_device(index)).name;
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
                compressed_py::detail::require_devices();
                return compressed::cuda::describe_device(compressed_py::detail::resolve_device(index));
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
                compressed_py::detail::require_devices();
                return index ? compressed::cuda::memory_info(*index) : compressed::cuda::memory_info();
            },
            py::arg("device") = py::none(),
            R"doc(
Retrieve the free and total memory of a CUDA device, in bytes.

Note that other processes use the memory of the device as well, so the free memory may change at any time.

:param device: The device index, or None for the currently active device.
:returns: A (free, total) tuple, in bytes.
:raises RuntimeError: if there is no usable CUDA device.
        )doc");

        // ##########################################################################
        // Versions and libraries
        // ##########################################################################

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

This may be different from the version that is loaded, which nvcomp does not provide.

:returns: The nvcomp version as a (major, minor, patch) tuple.
        )doc");

        cuda.def("filters_available", []() { return compressed::cuda::filters_available(); }, R"doc(
Report which of the CUDA filter plugins were successfully loaded.

A missing plugin is not an error. The filter is skipped, which leads to a worse compression ratio.

Note that calling this loads the plugins, which otherwise happens on first gpu use.

:returns: A dict of filter name to whether its plugin is loaded.
        )doc");

        cuda.def("library_paths", []() { return compressed::cuda::library_paths(); }, R"doc(
Report where each dynamically loaded library was found.

The libraries are loaded by name, so another CUDA toolkit on PATH may be used by accident.

:returns: A dict of component name to its resolved path, with None where it is not loaded.
        )doc");

        cuda.def("report", []() { return compressed::cuda::report(); }, R"doc(
Build a printable summary of everything in this module.

This is intended for bug reports.

:returns: A multi-line report string.
        )doc");

        py::class_<compressed::cuda::gpu_settings>(cuda, "GpuSettings", R"doc(
Tuning of the gpu path, see `get_gpu_settings` and `set_gpu_settings`. The defaults were tuned on an
RTX 5080. Lower values use less VRAM but are slower.
        )doc")
            .def(py::init<>())
            .def_readwrite(
                "lanes",
                &compressed::cuda::gpu_settings::lanes,
                "The number of batches in flight per device, between 1 and 4. Each needs about three times its batch in "
                "device memory and the scratch memory of its codec. When compressing with zstd, all lanes share the "
                "scratch memory (~420 MB).")
            .def_readwrite(
                "compress_batch_bytes",
                &compressed::cuda::gpu_settings::compress_batch_bytes,
                "Input bytes per batched compress call. None uses the default of the codec (16-128 MB).")
            .def_readwrite(
                "decompress_batch_bytes",
                &compressed::cuda::gpu_settings::decompress_batch_bytes,
                "Output bytes per batched decompress call.")
            .def_readwrite(
                "staging_bytes",
                &compressed::cuda::gpu_settings::staging_bytes,
                "Bytes of each of the two pinned host staging slots per device and lane. This cannot be changed once "
                "they exist.")
            .def_readwrite(
                "f2h",
                &compressed::cuda::gpu_settings::f2h,
                "Whether to use the f2h filter instead of fmap for float32 chunks that only hold half values. "
                "Decompressing these needs the f2h plugin. Enabled by default.")
            .def_readwrite(
                "quant",
                &compressed::cuda::gpu_settings::quant,
                "Whether to use the q255 or q65535 filter instead of fmap for float and half chunks of integer images "
                "(k / 255 or k / 65535). Decompressing these needs the quant plugin. Enabled by default.")
            .def_readwrite(
                "parent_cache_bytes",
                &compressed::cuda::gpu_settings::parent_cache_bytes,
                "Device bytes for keeping decompressed channels that others are predicted from, which makes reading "
                "them "
                "one at a time faster. 0 disables the cache. The default is 256 MB.");

        cuda.def("get_gpu_settings", &compressed::cuda::get_gpu_settings, R"doc(
The current gpu settings.

:returns: A copy, which can be modified and passed to `set_gpu_settings`.
        )doc");

        cuda.def("set_gpu_settings", &compressed::cuda::set_gpu_settings, py::arg("settings"), R"doc(
Change the gpu settings for the calls that start afterwards.

:raises ValueError: if `lanes` is not between 1 and 4, a batch or staging size is zero, or the staging size changes
                    once the staging slots exist.
        )doc");

#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    }
} // namespace compressed_py
