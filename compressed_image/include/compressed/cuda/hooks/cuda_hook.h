/*
Dynamic function hook for cuda that loads the library at runtime and hooks various functions such as
cudaMalloc, cudaFree, etc.

Unfortunately, it doesn't seem as though there's an open source library so we do the minimal hooking here.

Note: This header should only ever be included on a machine that also has the cuda libraries!
*/

#pragma once

#include <array>
#include <cstddef>
#include <cuda_runtime.h>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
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
            /// Build "cudart64_<major>.dll" / "libcudart.so.<major>" at compile time from the header
            /// version, so the probed name can never drift from what the code was compiled against.
            struct cudart_library_name
            {
                char data_[32]{};
                std::size_t size_{0};

                constexpr cudart_library_name(const char* prefix, const int major, const char* suffix)
                {
                    for (const char* c = prefix; *c; ++c)
                        data_[size_++] = *c;
                    // The major is at most two digits for any release this compiles against.
                    if (major >= 10)
                        data_[size_++] = static_cast<char>('0' + major / 10);
                    data_[size_++] = static_cast<char>('0' + major % 10);
                    for (const char* c = suffix; *c; ++c)
                        data_[size_++] = *c;
                    data_[size_] = '\0';
                }

                constexpr std::string_view view() const noexcept
                {
                    return {data_, size_};
                }
            };

            inline constexpr cudart_library_name cudart_library_name_windows{
                "cudart64_",
                CUDART_VERSION / 1000,
                ".dll"};
            inline constexpr cudart_library_name cudart_library_name_linux{"libcudart.so.", CUDART_VERSION / 1000, ""};
        } // namespace detail

        /// \brief Singleton class for dynamically loading CUDA functions at runtime.
        ///
        /// This allows calling CUDA functions like cudaMalloc/cudaFree
        /// without linking against CUDA at compile time.
        ///
        /// Usage:
        ///
        /// compressed::cuda::cuda_api::instance().malloc(ptr, size);
        /// compressed::cuda::cuda_api::instance().free(ptr);
        /// \brief Singleton for dynamically loading CUDA runtime functions.
        class cuda_api
        {
        public:
            /// Access the singleton instance
            static cuda_api& instance()
            {
                static cuda_api inst;
                return inst;
            }

            using alloc_callback_t = std::function<void(void* ptr, size_t size)>;
            using free_callback_t = std::function<void(void* ptr)>;

            // --- Callback Registration ---
            void set_alloc_callback(alloc_callback_t cb)
            {
                alloc_cb_ = std::move(cb);
            }
            void set_free_callback(free_callback_t cb)
            {
                free_cb_ = std::move(cb);
            }

            // --- Runtime queries ---
            bool available() const noexcept
            {
                return handle_ != nullptr;
            }
            std::string get_error_string(const cudaError_t error) const;
            int device_count() const;
            int current_device() const;
            void set_device(int device);
            bool has_device() const;
            cudaDeviceProp device_properties(int device) const;
            int device_attribute(cudaDeviceAttr attr, int device) const;

            // --- Provenance and versions ---

            /// \brief The CUDA major this translation unit's headers belong to (e.g. 13).
            ///
            /// The runtime is only ever loaded at this major, see \ref library_candidates.
            static constexpr int header_major() noexcept
            {
                return CUDART_VERSION / 1000;
            }

            /// \brief The library file names probed at load time, in order.
            ///
            /// Only the major the headers were compiled against is probed - never "whatever cuda
            /// happens to be installed". The runtime api is not ABI-stable across majors: the
            /// layout of `cudaDeviceProp` changed in both 12 and 13, and CUDA 12 silently redirects
            /// `cudaGetDeviceProperties` to a `_v2` export by macro, which resolving by string name
            /// bypasses. A 13-header build calling into cudart 12 would fill a 13-layout struct
            /// through a 12-layout function. The shipped builds carry the matching cudart next to
            /// the binary precisely so this pin never costs anyone gpu support.
            ///
            /// Exposed so a diagnostic can say what was looked for without duplicating the list.
            static constexpr auto library_candidates() noexcept
            {
#if defined(_WIN32)
                // The 64-bit runtime api dll carries the major in its name: cudart64_13.dll.
                return std::array<std::string_view, 1>{detail::cudart_library_name_windows.view()};
#elif defined(__linux__)
                // The soname only: toolkit installs have it too, and the unversioned development symlink
                // may point at another major.
                return std::array<std::string_view, 1>{detail::cudart_library_name_linux.view()};
#else
                return std::array<std::string_view, 0>{};
#endif
            }

            /// \brief The library file name that was successfully loaded, e.g. "cudart64_13.dll".
            ///
            /// Empty when the runtime could not be loaded. The name matters because the candidates are
            /// probed newest-first, so it identifies which toolkit major is actually in the process.
            const std::string& library_name() const noexcept
            {
                return library_name_;
            }

            /// \brief The full path the cuda runtime was resolved from, or nullopt if unavailable.
            std::optional<std::string> library_path() const
            {
                return proc::module_path(handle_);
            }

            /// \brief The cuda runtime version the loaded library reports, as (major, minor).
            std::pair<int, int> runtime_version() const;

            /// \brief The cuda driver version the installed driver reports, as (major, minor).
            ///
            /// A driver older than the runtime is a common cause of gpu support failing on an
            /// otherwise correctly configured machine. Returns (0, 0) if no driver is installed.
            std::pair<int, int> driver_version() const;

            // --- Memory management ---
            void malloc(void*& ptr, size_t size) const;
            void malloc_host(void*& ptr, size_t size) const;
            void malloc_async(void*& ptr, size_t size, cudaStream_t stream = cudaStreamPerThread);
            void free(void* ptr) const;
            void free_host(void* ptr) const;
            void free_async(void* ptr, cudaStream_t stream = cudaStreamPerThread);

            // --- Memory Queries ---
            void mem_get_info(size_t& free_bytes, size_t& total_bytes) const;
            uint64_t pool_allocated_bytes(int device) const;

            // --- Page-locking (Pinning) ---
            void host_register(void* ptr, size_t size, unsigned int flags = cudaHostRegisterDefault) const;
            void host_unregister(void* ptr) const;

            // --- Data transfer ---
            void memcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
            void memcpy_async(
                void* dst,
                const void* src,
                size_t count,
                cudaMemcpyKind kind,
                cudaStream_t stream = cudaStreamPerThread);
            /// `height` rows of `width_bytes` each, from rows `src_pitch` bytes apart to rows `dst_pitch` bytes apart.
            void memcpy_2d_async(
                void* dst,
                size_t dst_pitch,
                const void* src,
                size_t src_pitch,
                size_t width_bytes,
                size_t height,
                cudaMemcpyKind kind,
                cudaStream_t stream = cudaStreamPerThread);

            void memset_async(void* ptr, int value, size_t count, cudaStream_t stream = cudaStreamPerThread);


            // --- Streams & Pools ---
            void stream_synchronize(cudaStream_t stream) const;

            /// \brief Make `waiter` wait for all work enqueued on `producer` so far, without blocking the host.
            void stream_wait_stream(cudaStream_t waiter, cudaStream_t producer);
            /// \brief Create a stream that does not synchronize with the legacy default stream.
            cudaStream_t stream_create();

            // --- Events (for host <-> device staging pipelines) ---
            /// \brief Create an event without timing (cheaper to record and wait on).
            cudaEvent_t event_create();
            /// \brief Record `event` on `stream`.
            void event_record(cudaEvent_t event, cudaStream_t stream = cudaStreamPerThread);
            /// \brief Block the host until `event` has completed (returns at once if it was never recorded).
            void event_synchronize(cudaEvent_t event);
            /// \brief Make `stream` wait for `event` without blocking the host.
            void stream_wait_event(cudaStream_t stream, cudaEvent_t event);
            /// \brief Destroy an event from event_create (safe while waits on it are still pending).
            void event_destroy(cudaEvent_t event);

            /// \brief Whether `ptr` is device (or managed) memory, i.e. safe to hand to kernels and device copies.
            bool is_device_pointer(const void* ptr) const;
            /// \brief Whether `ptr` is page-locked host memory (cudaMallocHost / cudaHostAlloc / cudaHostRegister),
            /// which copies reach by DMA without a staging copy.
            bool is_pinned_host_pointer(const void* ptr) const;
            void set_mem_pool_size(int device, uint64_t threshold = std::numeric_limits<uint64_t>::max());

            // Non-copyable
            cuda_api(const cuda_api&) = delete;
            cuda_api& operator=(const cuda_api&) = delete;
            cuda_api(cuda_api&&) = delete;
            cuda_api& operator=(cuda_api&&) = delete;

        private:
            mutable alloc_callback_t alloc_cb_;
            mutable free_callback_t free_cb_;

            // Private constructor
            cuda_api();

            template<typename Func, typename... Args>
            static void cuda_call(Func func, std::string_view func_name, Args&&... args);

            // CUDA library handle
            proc::library_handle handle_ = nullptr;
            // The candidate name that actually loaded; kept so it can be reported.
            std::string library_name_;

            // --- Function pointer typedefs ---
            using cuda_malloc_t = cudaError_t (*)(void**, size_t);
            using cuda_malloc_async_t = cudaError_t (*)(void**, size_t, cudaStream_t);
            using cuda_free_t = decltype(&cudaFree);
            using cuda_free_async_t = decltype(&cudaFreeAsync);
            using cuda_malloc_host_t = cudaError_t (*)(void**, size_t);
            using cuda_free_host_t = decltype(&cudaFreeHost);

            using cuda_mem_get_info_t = decltype(&cudaMemGetInfo);

            using cuda_host_register_t = decltype(&cudaHostRegister);
            using cuda_host_unregister_t = decltype(&cudaHostUnregister);
            ;

            using cuda_memcpy_t = decltype(&cudaMemcpy);
            // Spelled out rather than deduced with decltype: as of CUDA 13 cuda_runtime.h adds a
            // templated `cudaMemcpyAsync` overload taking cudaMemcpyAttributes*, so the name is an
            // overload set and `&cudaMemcpyAsync` has no unique type to deduce from.
            using cuda_memcpy_async_t =
                cudaError_t(CUDARTAPI*)(void*, const void*, size_t, enum cudaMemcpyKind, cudaStream_t);
            using cuda_memcpy_2d_async_t = cudaError_t(
                CUDARTAPI*)(void*, size_t, const void*, size_t, size_t, size_t, enum cudaMemcpyKind, cudaStream_t);
            using cuda_stream_sync_t = decltype(&cudaStreamSynchronize);
            // Spelled out: several of these gain C++ overloads or per-thread-stream variants in cuda_runtime.h.
            using cuda_memset_async_t = cudaError_t(CUDARTAPI*)(void*, int, size_t, cudaStream_t);
            using cuda_event_create_t = cudaError_t(CUDARTAPI*)(cudaEvent_t*, unsigned int);
            using cuda_event_record_t = cudaError_t(CUDARTAPI*)(cudaEvent_t, cudaStream_t);
            using cuda_event_destroy_t = cudaError_t(CUDARTAPI*)(cudaEvent_t);
            using cuda_stream_wait_event_t = cudaError_t(CUDARTAPI*)(cudaStream_t, cudaEvent_t, unsigned int);
            using cuda_stream_create_t = cudaError_t(CUDARTAPI*)(cudaStream_t*, unsigned int);
            using cuda_pointer_attributes_t = cudaError_t(CUDARTAPI*)(cudaPointerAttributes*, const void*);

            using cuda_get_mempool_t = decltype(&cudaDeviceGetDefaultMemPool);
            using cuda_set_mempool_t = decltype(&cudaMemPoolSetAttribute);

            using cuda_set_device_t = decltype(&cudaSetDevice);
            using cuda_get_device_count_t = decltype(&cudaGetDeviceCount);
            using cuda_get_props_t = decltype(&cudaGetDeviceProperties);
            using cuda_get_device_t = decltype(&cudaGetDevice);
            using cuda_get_attr_t = decltype(&cudaDeviceGetAttribute);

            using cuda_get_error_str_t = decltype(&cudaGetErrorString);

            using cuda_runtime_version_t = decltype(&cudaRuntimeGetVersion);
            using cuda_driver_version_t = decltype(&cudaDriverGetVersion);

            // --- Function pointers ---
            cuda_malloc_t malloc_fn_ = nullptr;
            cuda_malloc_host_t malloc_host_fn_ = nullptr;
            cuda_malloc_async_t malloc_async_fn_ = nullptr;
            cuda_free_t free_fn_ = nullptr;
            cuda_free_host_t free_host_fn_ = nullptr;
            cuda_free_async_t free_async_fn_ = nullptr;

            cuda_mem_get_info_t mem_get_info_fn_ = nullptr;

            cuda_host_register_t host_register_fn_ = nullptr;
            cuda_host_unregister_t host_unregister_fn_ = nullptr;

            cuda_memcpy_t memcpy_fn_ = nullptr;
            cuda_memcpy_async_t memcpy_async_fn_ = nullptr;
            cuda_memcpy_2d_async_t memcpy_2d_async_fn_ = nullptr;
            cuda_stream_sync_t stream_sync_fn_ = nullptr;
            cuda_memset_async_t memset_async_fn_ = nullptr;
            cuda_event_create_t event_create_fn_ = nullptr;
            cuda_event_record_t event_record_fn_ = nullptr;
            cuda_event_destroy_t event_destroy_fn_ = nullptr;
            using cuda_event_synchronize_t = cudaError_t(CUDARTAPI*)(cudaEvent_t);
            cuda_event_synchronize_t event_synchronize_fn_ = nullptr;
            cuda_stream_wait_event_t stream_wait_event_fn_ = nullptr;
            cuda_stream_create_t stream_create_fn_ = nullptr;
            cuda_pointer_attributes_t pointer_attributes_fn_ = nullptr;

            cuda_get_mempool_t get_mempool_fn_ = nullptr;
            cuda_set_mempool_t set_mempool_fn_ = nullptr;

            cuda_set_device_t set_device_fn_ = nullptr;
            cuda_get_device_count_t get_count_fn_ = nullptr;
            cuda_get_props_t get_props_fn_ = nullptr;
            cuda_get_device_t get_device_fn_ = nullptr;
            cuda_get_attr_t get_attr_fn_ = nullptr;

            cuda_get_error_str_t get_error_str_fn_ = nullptr;

            cuda_runtime_version_t runtime_version_fn_ = nullptr;
            cuda_driver_version_t driver_version_fn_ = nullptr;
        };

        // ===========================================================
        // Implementation
        // ===========================================================

        inline std::string cuda_api::get_error_string(const cudaError_t error) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            if (!get_error_str_fn_)
            {
                throw std::runtime_error(
                    "CUDA function 'cudaGetErrorString' is unavailable (library or entrypoint not loaded).");
            }

            try
            {
                return std::string(get_error_str_fn_(error));
            }
            catch (...)
            {
                return std::format(
                    "unknown error or missing driver string table. Cuda code {}",
                    static_cast<int>(error));
            }
        }

        inline int cuda_api::device_count() const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            int count = 0;
            cuda_call(get_count_fn_, "cudaGetDeviceCount", &count);
            return count;
        }

        inline int cuda_api::current_device() const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            int dev = -1;
            cuda_call(get_device_fn_, "cudaGetDevice", &dev);
            return dev;
        }

        inline void cuda_api::set_device(int device)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            cuda_call(set_device_fn_, "cudaSetDevice", device);
        }

        inline bool cuda_api::has_device() const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            if (!available())
                return false;

            try
            {
                return device_count() > 0;
            }
            catch (const std::exception& e)
            {
                NAMESPACE_COMPRESSED_IMAGE::get_logger()->warn(
                    std::format("Unhandled exception while trying to retrieve the cuda device count: {}", e.what()));
            }

            return false;
        }

        inline cudaDeviceProp cuda_api::device_properties(int device) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            cudaDeviceProp prop{};
            cuda_call(get_props_fn_, "cudaGetDeviceProperties", &prop, device);
            return prop;
        }

        inline int cuda_api::device_attribute(cudaDeviceAttr attr, int device) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            int value = 0;
            cuda_call(get_attr_fn_, "cudaDeviceGetAttribute", &value, attr, device);
            return value;
        }

        inline void cuda_api::mem_get_info(size_t& free_bytes, size_t& total_bytes) const
        {
            cuda_call(mem_get_info_fn_, "cudaMemGetInfo", &free_bytes, &total_bytes);
        }

        namespace detail
        {
            /// Split the packed integer cuda reports versions as (1000 * major + 10 * minor).
            constexpr std::pair<int, int> split_cuda_version(int packed) noexcept
            {
                return {packed / 1000, (packed % 1000) / 10};
            }
        } // namespace detail

        inline std::pair<int, int> cuda_api::runtime_version() const
        {
            // Deliberately not routed through cuda_call: these are diagnostics, and a diagnostic that
            // throws when things are broken is useless precisely when it is needed.
            if (!runtime_version_fn_)
            {
                return {0, 0};
            }
            int packed = 0;
            if (runtime_version_fn_(&packed) != cudaSuccess)
            {
                return {0, 0};
            }
            return detail::split_cuda_version(packed);
        }

        inline std::pair<int, int> cuda_api::driver_version() const
        {
            if (!driver_version_fn_)
            {
                return {0, 0};
            }
            int packed = 0;
            // Reports 0 rather than an error when no driver is installed.
            if (driver_version_fn_(&packed) != cudaSuccess)
            {
                return {0, 0};
            }
            return detail::split_cuda_version(packed);
        }


        inline void cuda_api::malloc(void*& ptr, size_t size) const
        {
            cuda_call(malloc_fn_, "cudaMalloc", &ptr, size);
            if (this->alloc_cb_)
            {
                alloc_cb_(ptr, size);
            }
        }

        inline void cuda_api::malloc_host(void*& ptr, size_t size) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            cuda_call(malloc_host_fn_, "cudaMallocHost", &ptr, size);
        }

        inline void cuda_api::malloc_async(void*& ptr, size_t size, cudaStream_t stream)
        {
            cuda_call(malloc_async_fn_, "cudaMallocAsync", &ptr, size, stream);
            if (this->alloc_cb_)
            {
                alloc_cb_(ptr, size);
            }
        }

        inline void cuda_api::free(void* ptr) const
        {
            cuda_call(free_fn_, "cudaFree", ptr);
            if (this->free_cb_)
            {
                free_cb_(ptr);
            }
        }

        inline void cuda_api::free_host(void* ptr) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            cuda_call(free_host_fn_, "cudaFreeHost", ptr);
        }

        inline void cuda_api::free_async(void* ptr, cudaStream_t stream)
        {
            cuda_call(free_async_fn_, "cudaFreeAsync", ptr, stream);
            if (this->free_cb_)
            {
                free_cb_(ptr);
            }
        }

        inline void cuda_api::host_register(void* ptr, size_t size, unsigned int flags) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            cuda_call(host_register_fn_, "cudaHostRegister", ptr, size, flags);
        }

        inline void cuda_api::host_unregister(void* ptr) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            cuda_call(host_unregister_fn_, "cudaHostUnregister", ptr);
        }

        inline void cuda_api::memcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind)
        {
            cuda_call(memcpy_fn_, "cudaMemcpy", dst, src, count, kind);
        }

        inline void cuda_api::memcpy_async(
            void* dst,
            const void* src,
            size_t count,
            cudaMemcpyKind kind,
            cudaStream_t stream)
        {
            cuda_call(memcpy_async_fn_, "cudaMemcpyAsync", dst, src, count, kind, stream);
        }

        inline void cuda_api::memcpy_2d_async(
            void* dst,
            size_t dst_pitch,
            const void* src,
            size_t src_pitch,
            size_t width_bytes,
            size_t height,
            cudaMemcpyKind kind,
            cudaStream_t stream)
        {
            cuda_call(
                memcpy_2d_async_fn_,
                "cudaMemcpy2DAsync",
                dst,
                dst_pitch,
                src,
                src_pitch,
                width_bytes,
                height,
                kind,
                stream);
        }

        inline cudaEvent_t cuda_api::event_create()
        {
            cudaEvent_t event = nullptr;
            cuda_call(event_create_fn_, "cudaEventCreateWithFlags", &event, cudaEventDisableTiming);
            return event;
        }

        inline void cuda_api::event_record(cudaEvent_t event, cudaStream_t stream)
        {
            cuda_call(event_record_fn_, "cudaEventRecord", event, stream);
        }

        inline void cuda_api::event_synchronize(cudaEvent_t event)
        {
            cuda_call(event_synchronize_fn_, "cudaEventSynchronize", event);
        }

        inline void cuda_api::memset_async(void* ptr, int value, size_t count, cudaStream_t stream)
        {
            cuda_call(memset_async_fn_, "cudaMemsetAsync", ptr, value, count, stream);
        }

        inline void cuda_api::stream_wait_event(cudaStream_t stream, cudaEvent_t event)
        {
            cuda_call(stream_wait_event_fn_, "cudaStreamWaitEvent", stream, event, 0u);
        }

        inline cudaStream_t cuda_api::stream_create()
        {
            cudaStream_t stream = nullptr;
            cuda_call(stream_create_fn_, "cudaStreamCreateWithFlags", &stream, cudaStreamNonBlocking);
            return stream;
        }

        inline void cuda_api::event_destroy(cudaEvent_t event)
        {
            cuda_call(event_destroy_fn_, "cudaEventDestroy", event);
        }

        inline void cuda_api::stream_wait_stream(cudaStream_t waiter, cudaStream_t producer)
        {
            if (waiter == producer)
            {
                return;
            }
            cudaEvent_t event{};
            cuda_call(event_create_fn_, "cudaEventCreateWithFlags", &event, cudaEventDisableTiming);
            cuda_call(event_record_fn_, "cudaEventRecord", event, producer);
            cuda_call(stream_wait_event_fn_, "cudaStreamWaitEvent", waiter, event, 0u);
            // Destroying right away is fine: the wait is already enqueued and keeps the event alive.
            cuda_call(event_destroy_fn_, "cudaEventDestroy", event);
        }

        inline bool cuda_api::is_device_pointer(const void* ptr) const
        {
            if (!ptr || !pointer_attributes_fn_)
            {
                return false;
            }
            cudaPointerAttributes attributes{};
            if (pointer_attributes_fn_(&attributes, ptr) != cudaSuccess)
            {
                return false;
            }
            return attributes.type == cudaMemoryTypeDevice || attributes.type == cudaMemoryTypeManaged;
        }

        inline bool cuda_api::is_pinned_host_pointer(const void* ptr) const
        {
            if (!ptr || !pointer_attributes_fn_)
            {
                return false;
            }
            cudaPointerAttributes attributes{};
            if (pointer_attributes_fn_(&attributes, ptr) != cudaSuccess)
            {
                return false;
            }
            return attributes.type == cudaMemoryTypeHost;
        }

        inline void cuda_api::stream_synchronize(cudaStream_t stream) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            cuda_call(stream_sync_fn_, "cudaStreamSynchronize", stream);
        }

        inline void cuda_api::set_mem_pool_size(int device, uint64_t threshold)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            cudaMemPool_t mempool{};
            cuda_call(get_mempool_fn_, "cudaDeviceGetDefaultMemPool", &mempool, device);
            cuda_call(set_mempool_fn_, "cudaMemPoolSetAttribute", mempool, cudaMemPoolAttrReleaseThreshold, &threshold);
        }

        // --- private helpers ---
        template<typename Func, typename... Args>
        void cuda_api::cuda_call(Func func, std::string_view func_name, Args&&... args)
        {
            if (!func)
            {
                throw std::runtime_error(
                    std::format("CUDA function '{}' is unavailable (library or entrypoint not loaded).", func_name));
            }

            const cudaError_t err = func(std::forward<Args>(args)...);
            if (err != cudaSuccess)
            {
                auto& inst = instance();
                const char* raw_msg = inst.get_error_str_fn_ ? inst.get_error_str_fn_(err) : nullptr;
                std::string invalid_msg =
                    std::format("unknown error or missing driver string table. Cuda code {}", static_cast<int>(err));

                std::string_view msg = raw_msg ? std::string_view(raw_msg) : invalid_msg;

                throw std::runtime_error(std::format("{} failed: {}", func_name, msg));
            }
        }

        inline cuda_api::cuda_api()
        {
            constexpr auto cuda_candidates = library_candidates();

            std::string cuda_name;
            for (const auto candidate : cuda_candidates)
            {
                handle_ = proc::load_library(std::string(candidate), /* quiet */ true);
                if (handle_)
                {
                    cuda_name = candidate;
                    library_name_ = cuda_name;
                    break;
                }
            }

            if (!handle_)
            {
                NAMESPACE_COMPRESSED_IMAGE::get_logger()->warn(
                    "Failed to load the cuda runtime library; gpu compression will be unavailable.");
                return;
            }

// The name is stringified after macro expansion, so it is the export the header itself resolves to: CUDA 12 maps
// cudaGetDeviceProperties to cudaGetDeviceProperties_v2 by macro, and the unversioned export fills an older struct
// layout. `#fn` alone would stringify the unexpanded name.
#define COMPRESSED_CUDA_SYMBOL_NAME_IMPL(fn) #fn
#define COMPRESSED_CUDA_SYMBOL_NAME(fn) COMPRESSED_CUDA_SYMBOL_NAME_IMPL(fn)
#define LOAD(fn, member)                                                                                               \
    member = proc::get_symbol<decltype(member)>(handle_, COMPRESSED_CUDA_SYMBOL_NAME(fn), cuda_name)

            LOAD(cudaMalloc, malloc_fn_);
            LOAD(cudaMallocHost, malloc_host_fn_);
            LOAD(cudaMallocAsync, malloc_async_fn_);
            LOAD(cudaFree, free_fn_);
            LOAD(cudaFreeHost, free_host_fn_);
            LOAD(cudaFreeAsync, free_async_fn_);

            LOAD(cudaMemGetInfo, mem_get_info_fn_);

            LOAD(cudaHostRegister, host_register_fn_);
            LOAD(cudaHostUnregister, host_unregister_fn_);

            LOAD(cudaMemcpy, memcpy_fn_);
            LOAD(cudaMemcpyAsync, memcpy_async_fn_);
            LOAD(cudaMemcpy2DAsync, memcpy_2d_async_fn_);
            LOAD(cudaStreamSynchronize, stream_sync_fn_);
            LOAD(cudaMemsetAsync, memset_async_fn_);
            LOAD(cudaEventCreateWithFlags, event_create_fn_);
            LOAD(cudaEventRecord, event_record_fn_);
            LOAD(cudaEventDestroy, event_destroy_fn_);
            LOAD(cudaEventSynchronize, event_synchronize_fn_);
            LOAD(cudaStreamWaitEvent, stream_wait_event_fn_);
            LOAD(cudaStreamCreateWithFlags, stream_create_fn_);
            LOAD(cudaPointerGetAttributes, pointer_attributes_fn_);

            LOAD(cudaDeviceGetDefaultMemPool, get_mempool_fn_);
            LOAD(cudaMemPoolSetAttribute, set_mempool_fn_);

            LOAD(cudaSetDevice, set_device_fn_);
            LOAD(cudaGetDeviceCount, get_count_fn_);
            LOAD(cudaGetDeviceProperties, get_props_fn_);
            LOAD(cudaGetDevice, get_device_fn_);
            LOAD(cudaDeviceGetAttribute, get_attr_fn_);

            LOAD(cudaGetErrorString, get_error_str_fn_);

            LOAD(cudaRuntimeGetVersion, runtime_version_fn_);
            LOAD(cudaDriverGetVersion, driver_version_fn_);

#undef LOAD
#undef COMPRESSED_CUDA_SYMBOL_NAME
#undef COMPRESSED_CUDA_SYMBOL_NAME_IMPL
        }
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
