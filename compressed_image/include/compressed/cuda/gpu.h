#pragma once

#include <format>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "compressed/macros.h"
#include "compressed/enums.h"

#include "compressed/cuda/cuda_hook.h"
#include "compressed/cuda/nvcomp_hook.h"
#include "compressed/cuda/filters/bytedelta.h"
#include "compressed/cuda/filters/delta.h"
#include "compressed/cuda/filters/fmap.h"
#include "compressed/cuda/filters/shuffle.h"
#include "compressed/cuda/filters/xordelta.h"
#include "compressed/cuda/filters/zigzag.h"
#include "compressed/cuda/filters/signmag.h"
#include "compressed/cuda/filters/bitshuffle.h"
#include "compressed/cuda/filters/med.h"
#include "compressed/cuda/filters/med2.h"
#include "compressed/cuda/filters/hilbert.h"
#include "compressed/cuda/filters/planepack.h"
#include "compressed/cuda/filters/f2h.h"
#include "compressed/cuda/filters/quant.h"
#include "compressed/cuda/cross.h"
#include "compressed/cuda/gather.h"
#include "compressed/cuda/reduce.h"

// Set by the build (cmake/setup_cuda.cmake) to "cpu", "cu12" or "cu13". A build that
// somehow bypasses cmake is treated as a gpu build of whatever major its headers are,
// which is the behaviour before variants existed.
#if !defined(COMPRESSED_IMAGE_GPU_VARIANT)
#define COMPRESSED_IMAGE_GPU_VARIANT ""
#endif


namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief Which gpu variant this library was built as: "cpu", "cu12" or "cu13".
        ///
        /// The cpu variant ships none of the gpu components (cudart, nvcomp, the filter plugins)
        /// and never attempts to load them; the gpu codecs always fall back to their cpu
        /// equivalents there. The cuNN variants ship everything and need only an nvidia driver
        /// new enough for CUDA NN.
        inline std::string_view build_variant() noexcept
        {
            constexpr std::string_view variant = COMPRESSED_IMAGE_GPU_VARIANT;
            return variant.empty() ? std::string_view("cu") : variant;
        }

        /// \brief Whether this build ships gpu components at all, i.e. is not the cpu variant.
        inline bool build_has_gpu_support() noexcept
        {
            return build_variant() != "cpu";
        }

        /// \brief Check if CUDA runtime is available and at least one device exists.
        ///
        /// Never throws: a library that loads but lacks an expected symbol counts as unavailable, see
        /// \ref unavailable_reason for the why.
        inline bool is_available() noexcept
        {
            // The cpu variant does not even probe: there is no nvcomp and no plugins to find, and
            // loading whatever cudart the machine happens to have would only make the diagnostics
            // below look like a partially working gpu setup.
            if (!build_has_gpu_support())
            {
                return false;
            }
            try
            {
                return cuda_api::instance().available() && nvcomp_api::instance().available() &&
                    cuda_api::instance().has_device();
            }
            catch (...)
            {
                return false;
            }
        }

        /// \brief Get the number of available CUDA devices.
        /// \return Number of devices detected by the CUDA runtime.
        inline int device_count()
        {
            return cuda_api::instance().device_count();
        }

        /// \brief Get the index of the currently active CUDA device.
        /// \return Device index (0-based).
        inline int current_device()
        {
            return cuda_api::instance().current_device();
        }

        /// \brief Set the active CUDA device for the calling thread.
        /// \param device The index of the device to make current.
        inline void set_device(const int device)
        {
            cuda_api::instance().set_device(device);
        }

        /// \brief Retrieve full device property structures for all CUDA devices.
        /// \return A vector of \c cudaDeviceProp, one for each device.
        inline std::vector<cudaDeviceProp> devices()
        {
            std::vector<cudaDeviceProp> properties;
            for (int i = 0; i < device_count(); ++i)
            {
                properties.push_back(cuda_api::instance().device_properties(i));
            }
            return properties;
        }

        /// \brief Get the names of all available CUDA devices.
        /// \return A vector of device name strings.
        inline std::vector<std::string> device_names()
        {
            std::vector<std::string> names;
            for (int i = 0; i < device_count(); ++i)
            {
                names.emplace_back(cuda_api::instance().device_properties(i).name);
            }
            return names;
        }

        /// \brief RAII guard to temporarily switch CUDA devices.
        ///
        /// Saves the currently active device on construction, switches to the given
        /// device, and restores the previous device on destruction.
        struct device_guard
        {
            /// \brief Construct a guard and switch to the given device.
            /// \param new_device The device index to switch to.
            explicit device_guard(int new_device)
            {
                prev_device_ = current_device();
                set_device(new_device);
            }

            /// \brief Destructor restores the previous device.
            ~device_guard()
            {
                try { set_device(prev_device_); }
                catch (...)
                {
                }
            }

            device_guard(const device_guard&) = delete;
            device_guard& operator=(const device_guard&) = delete;

        private:
            int prev_device_{-1}; ///< Previously active device index.
        };

        // ===========================================================
        // Diagnostics
        //
        // The gpu codecs fall back to a cpu equivalent rather than failing, which means a
        // misconfigured machine looks exactly like a working one apart from the throughput. Everything
        // below exists to make that state inspectable, so none of it throws when things are broken.
        // ===========================================================

        /// \brief A flattened summary of one CUDA device.
        ///
        /// A hand-picked subset of \c cudaDeviceProp: the fields that inform a compression decision
        /// (how much memory, how many SMs, what the device is called) rather than the full struct,
        /// which is enormous and mostly kernel-launch trivia. Use \ref devices for the raw properties.
        struct device_info
        {
            int index{-1};                            ///< The device index, as passed to set_device.
            std::string name;                         ///< Marketing name, e.g. "NVIDIA GeForce RTX 5080".
            std::string pci_bus_id;                   ///< domain:bus:device, stable across reboots.
            std::pair<int, int> compute_capability{}; ///< (major, minor).
            size_t total_memory{};                    ///< Total device memory in bytes.
            int multiprocessor_count{};               ///< SM count.
            int memory_bus_width{};                   ///< Memory bus width in bits.
            int memory_clock_rate{};                  ///< Peak memory clock in kHz.
            size_t l2_cache_size{};                   ///< L2 cache size in bytes.
            bool integrated{};                        ///< Whether the gpu shares memory with the host.
        };

        /// \brief Summarize the device at `device`.
        ///
        /// \param device The device index.
        ///
        /// \return The flattened properties of that device.
        inline device_info describe_device(const int device)
        {
            const cudaDeviceProp prop = cuda_api::instance().device_properties(device);

            device_info info;
            info.index = device;
            info.name = prop.name;
            info.pci_bus_id = std::format("{:04x}:{:02x}:{:02x}", prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
            info.compute_capability = {prop.major, prop.minor};
            info.total_memory = prop.totalGlobalMem;
            info.multiprocessor_count = prop.multiProcessorCount;
            info.memory_bus_width = prop.memoryBusWidth;
            // cudaDeviceProp::memoryClockRate was removed in CUDA 13; the device attribute is the
            // portable spelling and is still present across the toolkit majors we load.
            info.memory_clock_rate = cuda_api::instance().device_attribute(cudaDevAttrMemoryClockRate, device);
            info.l2_cache_size = static_cast<size_t>(prop.l2CacheSize);
            info.integrated = prop.integrated != 0;
            return info;
        }

        /// \brief Whether the cuda runtime is loaded and reports at least one device.
        ///
        /// Deliberately weaker than \ref is_available - it does not require nvcomp. Device queries need
        /// this much and no more, so on a machine where only nvcomp is missing they keep working -
        /// and keep being useful, since seeing the gpu that is present is what tells you nvcomp is
        /// the actual problem.
        inline bool has_devices()
        {
            if (!build_has_gpu_support())
            {
                return false;
            }
            return cuda_api::instance().available() && cuda_api::instance().has_device();
        }

        /// \brief Summarize every CUDA device.
        ///
        /// \return One entry per device the cuda runtime reports, or an empty vector if there are
        ///         none. Note this can be non-empty while \ref is_available is false, when the gpu
        ///         exists but nvcomp could not be loaded.
        inline std::vector<device_info> describe_devices()
        {
            std::vector<device_info> infos;
            if (!has_devices())
            {
                return infos;
            }
            for (int i = 0; i < device_count(); ++i)
            {
                infos.push_back(describe_device(i));
            }
            return infos;
        }

        /// \brief Whether the installed driver is too old for the cuda runtime this build uses.
        ///
        /// cudart reports the newest CUDA version the driver supports; a driver older than the
        /// runtime is the single most common reason for a correctly installed gpu build to see
        /// no device (cudaErrorInsufficientDriver), so it gets its own diagnostic.
        inline bool driver_too_old()
        {
            if (!cuda_api::instance().available())
            {
                return false;
            }
            const auto [drv_major, drv_minor] = cuda_api::instance().driver_version();
            // (0, 0) means no driver at all, which "no usable device" already covers.
            return drv_major != 0 && drv_major < cuda_api::header_major();
        }

        /// \brief Explain why the gpu path is unavailable.
        ///
        /// \return A human-readable reason, or nullopt when the gpu path is available.
        inline std::optional<std::string> unavailable_reason()
        {
            if (!build_has_gpu_support())
            {
                return std::string(
                    "this is the cpu-only build of compressed-image; install the compressed-image-cu12 or "
                    "compressed-image-cu13 package (matching your nvidia driver) for gpu support"
                );
            }
            // A library that loads but lacks an expected symbol throws from its loader: report that, don't throw it.
            try
            {
                if (!cuda_api::instance().available())
                {
                    std::string candidates;
                    for (const auto candidate : cuda_api::library_candidates())
                    {
                        if (!candidates.empty())
                        {
                            candidates += ", ";
                        }
                        candidates += candidate;
                    }
                    return std::format("the cuda runtime could not be loaded (tried: {})", candidates);
                }
                if (!nvcomp_api::instance().available())
                {
                    return std::format("nvcomp ({}) could not be loaded", nvcomp_api::library_name());
                }
                if (driver_too_old())
                {
                    const auto [drv_major, drv_minor] = cuda_api::instance().driver_version();
                    return std::format(
                        "the nvidia driver only supports CUDA {}.{} but this build needs CUDA {}; update the "
                        "driver or install the compressed-image-cu{} package",
                        drv_major,
                        drv_minor,
                        cuda_api::header_major(),
                        drv_major
                    );
                }
                if (!cuda_api::instance().has_device())
                {
                    return std::string("the cuda runtime loaded but reports no usable device");
                }
            }
            catch (const std::exception& e)
            {
                return std::format("loading the gpu libraries failed: {}", e.what());
            }
            return std::nullopt;
        }

        /// \brief Whether the given codec will actually run on the gpu.
        ///
        /// A cpu codec always answers false - it was never going to use the gpu - and a gpu codec
        /// answers whether it will run as asked or silently fall back to its cpu equivalent.
        ///
        /// \param codec The codec to check.
        ///
        /// \note Qualified from the root namespace: `enums` alone resolves to `cuda::enums`, which is
        ///       the unrelated filter enum.
        inline bool will_use_gpu(const NAMESPACE_COMPRESSED_IMAGE::enums::codec codec)
        {
            return NAMESPACE_COMPRESSED_IMAGE::enums::is_gpu_codec(codec) && is_available();
        }

        /// \brief Free and total memory on the currently active device, in bytes.
        inline std::pair<size_t, size_t> memory_info()
        {
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            cuda_api::instance().mem_get_info(free_bytes, total_bytes);
            return {free_bytes, total_bytes};
        }

        /// \brief Free and total memory on `device`, in bytes.
        ///
        /// cudaMemGetInfo only ever reports the active device, so this switches for the duration of
        /// the query and switches back.
        ///
        /// \param device The device index to query.
        inline std::pair<size_t, size_t> memory_info(const int device)
        {
            const device_guard guard(device);
            return memory_info();
        }

        /// \brief The cuda runtime version, as (major, minor), or (0, 0) if it is not loaded.
        inline std::pair<int, int> runtime_version()
        {
            return build_has_gpu_support() ? cuda_api::instance().runtime_version() : std::pair{0, 0};
        }

        /// \brief The installed driver version, as (major, minor), or (0, 0) if there is none.
        inline std::pair<int, int> driver_version()
        {
            return build_has_gpu_support() ? cuda_api::instance().driver_version() : std::pair{0, 0};
        }

        /// \brief The nvcomp version this build compiled against, as (major, minor, patch).
        inline std::tuple<int, int, int> nvcomp_version() { return nvcomp_api::version(); }

        /// \brief Which filter plugins (and the helper plugins gather, reduce and cross) were successfully loaded.
        ///
        /// A missing filter plugin is not an error: the pipeline skips that filter and carries on, so the
        /// only symptom is a worse compression ratio. This makes that visible. Without gather the batches copy
        /// block by block; without cross, cross-channel prediction is off and decoding chunks that use it throws.
        ///
        /// \note Querying forces the plugins to be loaded, which otherwise happens lazily on first
        ///       gpu use.
        ///
        /// \return Filter name mapped to whether its plugin is loaded.
        inline std::map<std::string, bool> filters_available()
        {
            if (!build_has_gpu_support())
            {
                return {
                    {"bytedelta", false}, {"delta", false}, {"fmap", false}, {"shuffle", false}, {"xordelta", false},
                    {"zigzag", false}, {"signmag", false}, {"bitshuffle", false}, {"med", false},
                    {"hilbert", false}, {"planepack", false}, {"f2h", false}, {"med2", false}, {"q255", false}, {"q65535", false},
                    {"gather", false}, {"reduce", false}, {"cross", false},
                };
            }
            return {
                {"bytedelta", filter::bytedelta::instance().available()},
                {"delta", filter::delta::instance().available()},
                {"fmap", filter::fmap::instance().available()},
                {"shuffle", filter::shuffle::instance().available()},
                {"xordelta", filter::xordelta::instance().available()},
                {"zigzag", filter::zigzag::instance().available()},
                {"signmag", filter::signmag::instance().available()},
                {"bitshuffle", filter::bitshuffle::instance().available()},
                {"med", filter::med::instance().available()},
                {"hilbert", filter::hilbert::instance().available()},
                {"planepack", filter::planepack::instance().available()},
                {"f2h", filter::f2h::instance().available()},
                {"med2", filter::med2::instance().available()},
                {"q255", filter::q255::instance().available()},
                {"q65535", filter::q65535::instance().available()},
                {"gather", gather::instance().available()},
                {"reduce", reduce::instance().available()},
                {"cross", cross::instance().available()},
            };
        }

        /// \brief Where each dynamically loaded component was actually resolved from.
        ///
        /// Every library here is opened by bare name, so the file that wins is decided by the
        /// platform loader. When gpu support behaves unexpectedly this is usually the answer - a
        /// second cuda toolkit on PATH, or plugins that were never copied next to the binary.
        ///
        /// \return Component name mapped to its resolved path, or nullopt where it is not loaded.
        inline std::map<std::string, std::optional<std::string>> library_paths()
        {
            if (!build_has_gpu_support())
            {
                return {
                    {"cudart", std::nullopt},
                    {"nvcomp", std::nullopt},
                    {"bytedelta", std::nullopt},
                    {"delta", std::nullopt},
                    {"fmap", std::nullopt},
                    {"shuffle", std::nullopt},
                    {"xordelta", std::nullopt},
                    {"zigzag", std::nullopt},
                    {"signmag", std::nullopt},
                    {"bitshuffle", std::nullopt},
                    {"med", std::nullopt},
                    {"hilbert", std::nullopt},
                    {"planepack", std::nullopt},
                    {"f2h", std::nullopt},
                    {"med2", std::nullopt},
                    {"q255", std::nullopt},
                    {"q65535", std::nullopt},
                    {"gather", std::nullopt},
                    {"reduce", std::nullopt},
                    {"cross", std::nullopt},
                };
            }
            return {
                {"cudart", cuda_api::instance().library_path()},
                {"nvcomp", nvcomp_api::instance().library_path()},
                {"bytedelta", filter::bytedelta::instance().library_path()},
                {"delta", filter::delta::instance().library_path()},
                {"fmap", filter::fmap::instance().library_path()},
                {"shuffle", filter::shuffle::instance().library_path()},
                {"xordelta", filter::xordelta::instance().library_path()},
                {"zigzag", filter::zigzag::instance().library_path()},
                {"signmag", filter::signmag::instance().library_path()},
                {"bitshuffle", filter::bitshuffle::instance().library_path()},
                {"med", filter::med::instance().library_path()},
                {"hilbert", filter::hilbert::instance().library_path()},
                {"planepack", filter::planepack::instance().library_path()},
                {"f2h", filter::f2h::instance().library_path()},
                {"med2", filter::med2::instance().library_path()},
                {"q255", filter::q255::instance().library_path()},
                {"q65535", filter::q65535::instance().library_path()},
                {"gather", gather::instance().library_path()},
                {"reduce", reduce::instance().library_path()},
                {"cross", cross::instance().library_path()},
            };
        }

        /// \brief A printable summary of everything above.
        ///
        /// Intended to be pasted into a bug report: it answers "is the gpu path on, and if not why"
        /// in one block without the caller having to know which query to run.
        inline std::string report()
        {
            std::string out = "compressed-image gpu report\n";
            out += "===========================\n";

            const auto reason = unavailable_reason();
            out += std::format("build variant      : {}\n", build_variant());
            out += std::format("available          : {}\n", reason ? "no" : "yes");
            if (reason)
            {
                out += std::format("reason             : {}\n", *reason);
            }

            const auto [rt_major, rt_minor] = runtime_version();
            const auto [drv_major, drv_minor] = driver_version();
            const auto [nv_major, nv_minor, nv_patch] = nvcomp_version();
            out += std::format("cuda runtime       : {}.{}\n", rt_major, rt_minor);
            out += std::format("cuda driver        : {}.{}\n", drv_major, drv_minor);
            out += std::format("nvcomp (headers)   : {}.{}.{}\n", nv_major, nv_minor, nv_patch);

            out += "\ndevices\n-------\n";
            const auto infos = describe_devices();
            if (infos.empty())
            {
                out += "  (none)\n";
            }
            for (const auto& info : infos)
            {
                out += std::format(
                    "  [{}] {} (sm_{}{}, {} SMs, {:.1f} GiB, pci {})\n",
                    info.index,
                    info.name,
                    info.compute_capability.first,
                    info.compute_capability.second,
                    info.multiprocessor_count,
                    static_cast<double>(info.total_memory) / (1024.0 * 1024.0 * 1024.0),
                    info.pci_bus_id
                );
            }

            out += "\nplugins\n-------\n";
            for (const auto& [name, loaded] : filters_available())
            {
                out += std::format("  {:<10} {}\n", name, loaded ? "loaded" : "MISSING");
            }

            out += "\nresolved libraries\n------------------\n";
            for (const auto& [name, path] : library_paths())
            {
                out += std::format("  {:<10} {}\n", name, path ? *path : "(not loaded)");
            }

            return out;
        }
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
