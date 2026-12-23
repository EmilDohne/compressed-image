/*
The cuda runtime (cudart), loaded at runtime. `cuda_api` resolves every runtime function the library uses by name, so
that nothing links against cuda and the same binary also runs on machines without it.

Note: This header needs the cuda headers to compile, but neither a driver nor a gpu.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "compressed/cuda/hooks/proc_util.h"
#include "compressed/detail/scoped_timer.h"
#include "compressed/logger.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace detail
        {
            /// \brief Split a version as reported by cuda (1000 * major + 10 * minor) into (major, minor).
            constexpr std::pair<int, int> split_cuda_version(const int packed) noexcept
            {
                return {packed / 1000, (packed % 1000) / 10};
            }
        } // namespace detail


// The name a cudart function is exported by. The argument is expanded before it is stringified, as cuda_runtime.h maps
// some functions to a versioned export (cudaGetDeviceProperties is cudaGetDeviceProperties_v2 in CUDA 12).
#define COMPRESSED_STRINGIFY(text) #text
#define COMPRESSED_CUDART_NAME(function) COMPRESSED_STRINGIFY(function)

        /// \brief The functions of the cuda runtime, a process-wide singleton.
        ///
        /// Every function throws a std::runtime_error naming the cudart function if it fails or if the runtime is not
        /// loaded, unless documented otherwise.
        ///
        /// Usage:
        ///
        /// auto& api = compressed::cuda::cuda_api::instance();
        /// void* ptr = api.malloc(size);
        /// api.free(ptr);
        class cuda_api
        {
        public:
            using alloc_callback = std::function<void(void* ptr, size_t size)>;
            using free_callback = std::function<void(void* ptr)>;

            static cuda_api& instance()
            {
                static cuda_api api;
                return api;
            }

            cuda_api(const cuda_api&) = delete;
            cuda_api& operator=(const cuda_api&) = delete;
            cuda_api(cuda_api&&) = delete;
            cuda_api& operator=(cuda_api&&) = delete;

            // ##########################################################################
            // The loaded library
            // ##########################################################################

            /// \brief Whether the cuda runtime was loaded. This does not imply that there is a device.
            [[nodiscard]] bool available() const noexcept
            {
                return m_library.loaded();
            }

            /// \brief The CUDA major version of the headers this was compiled against.
            [[nodiscard]] static constexpr int header_major() noexcept
            {
                return CUDART_VERSION / 1000;
            }

            /// \brief The file name of the runtime library, e.g. "cudart64_13.dll". Empty on unsupported platforms.
            ///
            /// Only the major version of the headers is ever loaded. The layout of structs such as cudaDeviceProp
            /// differs between major versions, calling into another one would corrupt memory.
            [[nodiscard]] static std::string library_name()
            {
#if defined(_WIN32)
                return std::format("cudart64_{}.dll", cuda_api::header_major());
#elif defined(__linux__)
                return std::format("libcudart.so.{}", cuda_api::header_major());
#else
                return {};
#endif
            }

            /// \brief The file the runtime was loaded from, or nullopt if it is not loaded.
            [[nodiscard]] std::optional<std::string> library_path() const
            {
                return m_library.path();
            }

            /// \brief The version of the loaded runtime as (major, minor), (0, 0) if there is none. Never throws.
            [[nodiscard]] std::pair<int, int> runtime_version() const
            {
                return cuda_api::version_or_zero(m_runtime_get_version);
            }

            /// \brief The newest CUDA version the installed driver supports as (major, minor), (0, 0) if there is no
            /// driver. Never throws.
            [[nodiscard]] std::pair<int, int> driver_version() const
            {
                return cuda_api::version_or_zero(m_driver_get_version);
            }

            // ##########################################################################
            // Errors
            // ##########################################################################

            /// \brief The runtime's description of `error`, or its code if the runtime has none. Never throws.
            [[nodiscard]] std::string get_error_string(const cudaError_t error) const
            {
                const char* message = m_get_error_string.available() ? m_get_error_string(error) : nullptr;
                if (!message)
                {
                    return std::format("unknown cuda error {}", static_cast<int>(error));
                }
                return message;
            }

            /// \brief Throw a std::runtime_error naming `function_name` unless `error` is cudaSuccess.
            void throw_on_error(const cudaError_t error, const std::string_view function_name) const
            {
                if (error != cudaSuccess)
                {
                    throw std::runtime_error(
                        std::format("{} failed: {}", function_name, this->get_error_string(error)));
                }
            }

            // ##########################################################################
            // Devices
            // ##########################################################################

            [[nodiscard]] int device_count() const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                int count = 0;
                this->call(m_get_device_count, &count);
                return count;
            }

            [[nodiscard]] int current_device() const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                int device = -1;
                this->call(m_get_device, &device);
                return device;
            }

            void set_device(const int device) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                this->call(m_set_device, device);
            }

            /// \brief Whether the runtime is loaded and reports at least one device. Never throws.
            [[nodiscard]] bool has_device() const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                if (!this->available())
                {
                    return false;
                }

                try
                {
                    return this->device_count() > 0;
                }
                catch (const std::exception& e)
                {
                    NAMESPACE_COMPRESSED_IMAGE::get_logger()->warn(
                        std::format("Failed to retrieve the cuda device count: {}", e.what()));
                }
                return false;
            }

            [[nodiscard]] cudaDeviceProp device_properties(const int device) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                cudaDeviceProp properties{};
                this->call(m_get_device_properties, &properties, device);
                return properties;
            }

            [[nodiscard]] int device_attribute(const cudaDeviceAttr attribute, const int device) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                int value = 0;
                this->call(m_device_get_attribute, &value, attribute, device);
                return value;
            }

            // ##########################################################################
            // Memory management
            // ##########################################################################

            /// \brief Called after every device allocation, e.g. to track the device memory in use.
            void set_alloc_callback(alloc_callback callback)
            {
                m_on_alloc = std::move(callback);
            }

            /// \brief Called after every device deallocation.
            void set_free_callback(free_callback callback)
            {
                m_on_free = std::move(callback);
            }

            [[nodiscard]] void* malloc(const size_t size) const
            {
                void* ptr = nullptr;
                this->call(m_malloc, &ptr, size);
                if (m_on_alloc)
                {
                    m_on_alloc(ptr, size);
                }
                return ptr;
            }

            /// \brief Allocate page-locked host memory.
            [[nodiscard]] void* malloc_host(const size_t size) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                void* ptr = nullptr;
                this->call(m_malloc_host, &ptr, size);
                return ptr;
            }

            /// \brief Allocate device memory from the device's memory pool in the order of `stream`.
            [[nodiscard]] void* malloc_async(const size_t size, const cudaStream_t stream = cudaStreamPerThread) const
            {
                void* ptr = nullptr;
                this->call(m_malloc_async, &ptr, size, stream);
                if (m_on_alloc)
                {
                    m_on_alloc(ptr, size);
                }
                return ptr;
            }

            void free(void* ptr) const
            {
                this->call(m_free, ptr);
                if (m_on_free)
                {
                    m_on_free(ptr);
                }
            }

            void free_host(void* ptr) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                this->call(m_free_host, ptr);
            }

            void free_async(void* ptr, const cudaStream_t stream = cudaStreamPerThread) const
            {
                this->call(m_free_async, ptr, stream);
                if (m_on_free)
                {
                    m_on_free(ptr);
                }
            }

            /// \brief The memory of the current device in bytes, as (free, total).
            [[nodiscard]] std::pair<size_t, size_t> memory_info() const
            {
                size_t free_bytes = 0;
                size_t total_bytes = 0;
                this->call(m_mem_get_info, &free_bytes, &total_bytes);
                return {free_bytes, total_bytes};
            }

            /// \brief Set how many unused bytes the memory pool of `device` keeps instead of releasing them.
            void set_mem_pool_size(const int device, uint64_t threshold = std::numeric_limits<uint64_t>::max()) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                cudaMemPool_t pool{};
                this->call(m_device_get_default_mem_pool, &pool, device);
                this->call(m_mem_pool_set_attribute, pool, cudaMemPoolAttrReleaseThreshold, &threshold);
            }

            /// \brief Page-lock host memory that was allocated elsewhere.
            void host_register(void* ptr, const size_t size, const unsigned int flags = cudaHostRegisterDefault) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                this->call(m_host_register, ptr, size, flags);
            }

            void host_unregister(void* ptr) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                this->call(m_host_unregister, ptr);
            }

            /// \brief Whether `ptr` is device or managed memory, i.e. safe to hand to kernels and device copies.
            [[nodiscard]] bool is_device_pointer(const void* ptr) const
            {
                const auto type = this->memory_type(ptr);
                return type == cudaMemoryTypeDevice || type == cudaMemoryTypeManaged;
            }

            /// \brief Whether `ptr` is page-locked host memory, which copies reach by DMA without a staging copy.
            [[nodiscard]] bool is_pinned_host_pointer(const void* ptr) const
            {
                return this->memory_type(ptr) == cudaMemoryTypeHost;
            }

            // ##########################################################################
            // Copies
            // ##########################################################################

            void memcpy(void* dst, const void* src, const size_t count, const cudaMemcpyKind kind) const
            {
                this->call(m_memcpy, dst, src, count, kind);
            }

            void memcpy_async(
                void* dst,
                const void* src,
                const size_t count,
                const cudaMemcpyKind kind,
                const cudaStream_t stream = cudaStreamPerThread) const
            {
                this->call(m_memcpy_async, dst, src, count, kind, stream);
            }

            /// \brief Copy `height` rows of `width_bytes` bytes. Consecutive rows are `src_pitch` and `dst_pitch` bytes
            /// apart.
            void memcpy_2d_async(
                void* dst,
                const size_t dst_pitch,
                const void* src,
                const size_t src_pitch,
                const size_t width_bytes,
                const size_t height,
                const cudaMemcpyKind kind,
                const cudaStream_t stream = cudaStreamPerThread) const
            {
                this->call(m_memcpy_2d_async, dst, dst_pitch, src, src_pitch, width_bytes, height, kind, stream);
            }

            void memset_async(
                void* ptr,
                const int value,
                const size_t count,
                const cudaStream_t stream = cudaStreamPerThread) const
            {
                this->call(m_memset_async, ptr, value, count, stream);
            }

            // ##########################################################################
            // Streams and events
            // ##########################################################################

            /// \brief Block the host until all work on `stream` has completed.
            void stream_synchronize(const cudaStream_t stream) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                this->call(m_stream_synchronize, stream);
            }

            /// \brief Make `stream` wait for `event` without blocking the host.
            void stream_wait_event(const cudaStream_t stream, const cudaEvent_t event) const
            {
                this->call(m_stream_wait_event, stream, event, 0u);
            }

            /// \brief Create an event without timing information. See cuda::event for a RAII-managed one.
            [[nodiscard]] cudaEvent_t event_create() const
            {
                cudaEvent_t event = nullptr;
                this->call(m_event_create, &event, cudaEventDisableTiming);
                return event;
            }

            void event_record(const cudaEvent_t event, const cudaStream_t stream = cudaStreamPerThread) const
            {
                this->call(m_event_record, event, stream);
            }

            /// \brief Block the host until `event` has completed. Returns immediately if it was never recorded.
            void event_synchronize(const cudaEvent_t event) const
            {
                this->call(m_event_synchronize, event);
            }

            /// \brief Destroy an event, which may still have streams waiting for it.
            void event_destroy(const cudaEvent_t event) const
            {
                this->call(m_event_destroy, event);
            }

        private:
            cuda_api() = default;

            /// \brief Call a cudart function and throw if it fails.
            template<typename Signature, typename... Args>
            void call(const proc::dynamic_function<Signature>& function, Args&&... args) const
            {
                this->throw_on_error(function(std::forward<Args>(args)...), function.name());
            }

            template<typename Signature>
            [[nodiscard]] static std::pair<int, int> version_or_zero(
                const proc::dynamic_function<Signature>& get_version)
            {
                int packed = 0;
                if (!get_version.available() || get_version(&packed) != cudaSuccess)
                {
                    return {0, 0};
                }
                return cuda::detail::split_cuda_version(packed);
            }

            /// \brief The kind of memory `ptr` points to, or nullopt if the runtime does not know the pointer.
            [[nodiscard]] std::optional<cudaMemoryType> memory_type(const void* ptr) const
            {
                cudaPointerAttributes attributes{};
                if (!ptr || !m_pointer_get_attributes.available() ||
                    m_pointer_get_attributes(&attributes, ptr) != cudaSuccess)
                {
                    return std::nullopt;
                }
                return attributes.type;
            }

            // The library has to be declared before the functions as these are resolved from it on construction.
            proc::dynamic_library m_library{cuda_api::library_name()};

            alloc_callback m_on_alloc;
            free_callback m_on_free;

            // The signature is spelled out where cuda_runtime.h overloads the function, decltype would be ambiguous.
            template<typename Signature>
            using function = proc::dynamic_function<Signature>;

            function<decltype(cudaGetErrorString)> m_get_error_string{
                m_library,
                COMPRESSED_CUDART_NAME(cudaGetErrorString)};
            function<decltype(cudaRuntimeGetVersion)> m_runtime_get_version{
                m_library,
                COMPRESSED_CUDART_NAME(cudaRuntimeGetVersion)};
            function<decltype(cudaDriverGetVersion)> m_driver_get_version{
                m_library,
                COMPRESSED_CUDART_NAME(cudaDriverGetVersion)};

            function<decltype(cudaGetDeviceCount)> m_get_device_count{
                m_library,
                COMPRESSED_CUDART_NAME(cudaGetDeviceCount)};
            function<decltype(cudaGetDevice)> m_get_device{m_library, COMPRESSED_CUDART_NAME(cudaGetDevice)};
            function<decltype(cudaSetDevice)> m_set_device{m_library, COMPRESSED_CUDART_NAME(cudaSetDevice)};
            function<decltype(cudaGetDeviceProperties)> m_get_device_properties{
                m_library,
                COMPRESSED_CUDART_NAME(cudaGetDeviceProperties)};
            function<decltype(cudaDeviceGetAttribute)> m_device_get_attribute{
                m_library,
                COMPRESSED_CUDART_NAME(cudaDeviceGetAttribute)};

            function<cudaError_t(void**, size_t)> m_malloc{m_library, COMPRESSED_CUDART_NAME(cudaMalloc)};
            function<cudaError_t(void**, size_t)> m_malloc_host{m_library, COMPRESSED_CUDART_NAME(cudaMallocHost)};
            function<cudaError_t(void**, size_t, cudaStream_t)> m_malloc_async{
                m_library,
                COMPRESSED_CUDART_NAME(cudaMallocAsync)};
            function<decltype(cudaFree)> m_free{m_library, COMPRESSED_CUDART_NAME(cudaFree)};
            function<decltype(cudaFreeHost)> m_free_host{m_library, COMPRESSED_CUDART_NAME(cudaFreeHost)};
            function<decltype(cudaFreeAsync)> m_free_async{m_library, COMPRESSED_CUDART_NAME(cudaFreeAsync)};

            function<decltype(cudaMemGetInfo)> m_mem_get_info{m_library, COMPRESSED_CUDART_NAME(cudaMemGetInfo)};
            function<decltype(cudaDeviceGetDefaultMemPool)> m_device_get_default_mem_pool{
                m_library,
                COMPRESSED_CUDART_NAME(cudaDeviceGetDefaultMemPool)};
            function<decltype(cudaMemPoolSetAttribute)> m_mem_pool_set_attribute{
                m_library,
                COMPRESSED_CUDART_NAME(cudaMemPoolSetAttribute)};
            function<decltype(cudaHostRegister)> m_host_register{m_library, COMPRESSED_CUDART_NAME(cudaHostRegister)};
            function<decltype(cudaHostUnregister)> m_host_unregister{
                m_library,
                COMPRESSED_CUDART_NAME(cudaHostUnregister)};
            function<cudaError_t(cudaPointerAttributes*, const void*)> m_pointer_get_attributes{
                m_library,
                COMPRESSED_CUDART_NAME(cudaPointerGetAttributes)};

            function<decltype(cudaMemcpy)> m_memcpy{m_library, COMPRESSED_CUDART_NAME(cudaMemcpy)};
            function<cudaError_t(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t)> m_memcpy_async{
                m_library,
                COMPRESSED_CUDART_NAME(cudaMemcpyAsync)};
            function<cudaError_t(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t)>
                m_memcpy_2d_async{m_library, COMPRESSED_CUDART_NAME(cudaMemcpy2DAsync)};
            function<cudaError_t(void*, int, size_t, cudaStream_t)> m_memset_async{
                m_library,
                COMPRESSED_CUDART_NAME(cudaMemsetAsync)};

            function<decltype(cudaStreamSynchronize)> m_stream_synchronize{
                m_library,
                COMPRESSED_CUDART_NAME(cudaStreamSynchronize)};
            function<cudaError_t(cudaStream_t, cudaEvent_t, unsigned int)> m_stream_wait_event{
                m_library,
                COMPRESSED_CUDART_NAME(cudaStreamWaitEvent)};
            function<cudaError_t(cudaEvent_t*, unsigned int)> m_event_create{
                m_library,
                COMPRESSED_CUDART_NAME(cudaEventCreateWithFlags)};
            function<cudaError_t(cudaEvent_t, cudaStream_t)> m_event_record{
                m_library,
                COMPRESSED_CUDART_NAME(cudaEventRecord)};
            function<cudaError_t(cudaEvent_t)> m_event_synchronize{
                m_library,
                COMPRESSED_CUDART_NAME(cudaEventSynchronize)};
            function<cudaError_t(cudaEvent_t)> m_event_destroy{m_library, COMPRESSED_CUDART_NAME(cudaEventDestroy)};
        };

#undef COMPRESSED_CUDART_NAME
#undef COMPRESSED_STRINGIFY


        /// \brief A RAII-managed cuda event: a point in the work of a stream that the host or another stream waits for.
        class event
        {
        public:
            event()
                : m_event(cuda_api::instance().event_create())
            {
            }

            /// \brief Mark the current end of the work on `stream`.
            void record(const cudaStream_t stream = cudaStreamPerThread) const
            {
                cuda_api::instance().event_record(m_event.get(), stream);
            }

            /// \brief Block the host until the recorded work has completed. Returns immediately if nothing was
            /// recorded.
            void synchronize() const
            {
                cuda_api::instance().event_synchronize(m_event.get());
            }

            /// \brief Make `stream` wait for the recorded work without blocking the host.
            void wait_on(const cudaStream_t stream = cudaStreamPerThread) const
            {
                cuda_api::instance().stream_wait_event(stream, m_event.get());
            }

        private:
            struct deleter
            {
                void operator()(const cudaEvent_t handle) const noexcept
                {
                    try
                    {
                        cuda_api::instance().event_destroy(handle);
                    }
                    catch (...)
                    {
                        // Destructors must not throw. The driver releases the event at the end of the process.
                    }
                }
            };

            std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, deleter> m_event;
        };


        /// \brief Make `waiter` wait for all work enqueued on `producer` so far, without blocking the host.
        inline void stream_wait_stream(const cudaStream_t waiter, const cudaStream_t producer)
        {
            if (waiter == producer)
            {
                return;
            }

            // The wait keeps the event alive, it may be destroyed as soon as the wait is enqueued.
            const event produced;
            produced.record(producer);
            produced.wait_on(waiter);
        }
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
