/*
Wrapper around cuda memory allocation/deallocation using std::unique_ptr to manage freeing memory appropriately
again instead of having to do this by hand

This header file includes the following structs:

scoped_host_pinner
    A RAII struct for pinning a buffer to gpu memory for quicker gpu <-> cpu memory transfers. This should be used only
    for staging buffers (like a chunk buffer). Doing this for big buffers often causes performance degradation so use
    with care.

cuda_device_buffer
    A RAII-managed GPU buffer allocated using CUDAs non-async memory functions.

cuda_device_buffer_async
    A RAII-managed GPU buffer allocated using CUDAs async memory functions.

pinned_staging
    Persistent pinned slots for pipelined host <-> device copies of pageable memory.
*/
#pragma once

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <execution>
#include <format>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/macros.h"
#include "compressed/util.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace detail
        {
            struct device_deleter
            {
                void operator()(void* ptr) const noexcept
                {
                    if (ptr)
                    {
                        try
                        {
                            cuda_api::instance().free(ptr);
                        }
                        catch (...)
                        {
                            // suppress exceptions in destructors
                        }
                    }
                }
            };

            struct device_deleter_async
            {
                // Must be the same stream used for construction, use the factory functions to ensure this holds
                cudaStream_t stream = cudaStreamPerThread;

                void operator()(void* ptr) const noexcept
                {
                    if (ptr)
                    {
                        try
                        {
                            cuda_api::instance().free_async(ptr, stream);
                        }
                        catch (...)
                        {
                            // suppress exceptions in destructors
                        }
                    }
                }
            };

            struct host_deleter
            {
                void operator()(void* ptr) const noexcept
                {
                    if (ptr)
                    {
                        try
                        {
                            cuda_api::instance().free_host(ptr);
                        }
                        catch (...)
                        {
                            // suppress exceptions in destructors
                        }
                    }
                }
            };
        } // namespace detail


        /// \brief A RAII wrapper for registering and deregistering host memory.
        ///
        /// Automatically pins the cpu-memory for gpu-operations. The `scoped_host_pinner` holds a thin view over the
        /// registered memory, meaning it is not valid for the `scoped_host_pinner` to exceed the lifespan of the held
        /// memory.
        struct scoped_host_pinner
        {
            void* ptr = nullptr;
            size_t bytes = 0;

            scoped_host_pinner(void* p, const size_t b, const unsigned int flags = cudaHostRegisterDefault)
                : ptr(p)
                , bytes(b)
            {
                if (ptr && bytes > 0)
                {
                    cuda_api::instance().host_register(ptr, bytes, flags);
                }
            }

            ~scoped_host_pinner() noexcept
            {
                if (ptr && bytes > 0)
                {
                    try
                    {
                        cuda_api::instance().host_unregister(ptr);
                    }
                    catch (...)
                    {
                        // Suppress exceptions inside destructors during unwinding
                    }
                }
            }

            // The scoped_host_pinner is move-only to ensure we don't deregister the same memory multiple times.
            scoped_host_pinner(const scoped_host_pinner&) = delete;
            scoped_host_pinner& operator=(const scoped_host_pinner&) = delete;

            scoped_host_pinner(scoped_host_pinner&& other) noexcept
                : ptr(std::exchange(other.ptr, nullptr))
                , bytes(std::exchange(other.bytes, 0))
            {
            }

            scoped_host_pinner& operator=(scoped_host_pinner&& other) noexcept
            {
                if (this != &other)
                {
                    if (ptr && bytes > 0)
                    {
                        try
                        {
                            cuda_api::instance().host_unregister(ptr);
                        }
                        catch (...)
                        {
                        }
                    }
                    ptr = std::exchange(other.ptr, nullptr);
                    bytes = std::exchange(other.bytes, 0);
                }
                return *this;
            }
        };

        // ##########################################################################
        // Smart pointer aliases (void*, untyped)
        // ##########################################################################
        using cuda_device_mem = std::unique_ptr<void, detail::device_deleter>;
        using cuda_device_mem_async = std::unique_ptr<void, detail::device_deleter_async>;
        using cuda_host_mem = std::unique_ptr<void, detail::host_deleter>;

        // ##########################################################################
        // Allocation helpers (typed)
        // ##########################################################################
        template<typename T>
        using cuda_device_ptr = std::unique_ptr<T, detail::device_deleter>;

        /// \brief RAII wrapper around a gpu memory buffer allocated using synchronous APIs.
        template<typename T>
        struct cuda_device_buffer
        {
            /// \brief the underlying raw device ptr.
            cuda_device_ptr<T> data = nullptr;
            /// \brief the number of elements in the device buffer (expressed as a multiple of T)
            size_t size{};

            T* get() noexcept
            {
                return this->data.get();
            }
            const T* get() const noexcept
            {
                return this->data.get();
            }
            void* get_raw() noexcept
            {
                return static_cast<void*>(this->get());
            }
            [[nodiscard]] const void* get_raw() const noexcept
            {
                return static_cast<const void*>(this->get());
            }

            [[nodiscard]] size_t bytes() const noexcept
            {
                return this->size * sizeof(T);
            }
        };

        template<typename T>
        using cuda_device_ptr_async = std::unique_ptr<T, detail::device_deleter_async>;

        /// \brief RAII wrapper around a gpu memory buffer allocated using synchronous APIs.
        template<typename T>
        struct cuda_device_buffer_async
        {
            /// \brief the underlying raw device ptr.
            cuda_device_ptr_async<T> data = nullptr;
            /// \brief the number of elements in the device buffer (expressed as a multiple of T)
            size_t size{};

            /// \brief Generate a device buffer (using asynchronous memory ops) from a host buffer copying the data.
            ///
            /// \param buffer The buffer to use as a size reference and to generate the device pointer from
            static cuda_device_buffer_async from_host(std::span<const T> buffer)
            {
                _COMPRESSED_PROFILE_FUNCTION();
                void* raw = nullptr;

                cuda_api::instance().malloc_async(raw, buffer.size() * sizeof(T), cudaStreamPerThread);

                auto gpu_buffer = cuda_device_buffer_async<T>{
                    cuda_device_ptr_async<T>(static_cast<T*>(raw), detail::device_deleter_async{cudaStreamPerThread}),
                    buffer.size()};

                cuda_api::instance().memcpy_async(
                    static_cast<void*>(gpu_buffer.data.get()),
                    buffer.data(),
                    gpu_buffer.bytes(),
                    cudaMemcpyHostToDevice);

                return gpu_buffer;
            }

            static cuda_device_buffer_async from_host(std::vector<T>& buffer)
            {
                return cuda_device_buffer_async::from_host(std::span<T>(buffer.begin(), buffer.end()));
            }

            /// \brief Allocate an independent device buffer of the same size and copy this one into it.
            ///
            /// This exists because the buffer owns its device allocation and is therefore move-only
            [[nodiscard]] cuda_device_buffer_async clone() const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                if (!this->data)
                {
                    return cuda_device_buffer_async{};
                }

                void* raw = nullptr;
                cuda_api::instance().malloc_async(raw, this->bytes(), cudaStreamPerThread);

                auto copy = cuda_device_buffer_async<T>{
                    cuda_device_ptr_async<T>(static_cast<T*>(raw), detail::device_deleter_async{cudaStreamPerThread}),
                    this->size};

                cuda_api::instance()
                    .memcpy_async(copy.get_raw(), this->get_raw(), this->bytes(), cudaMemcpyDeviceToDevice);

                return copy;
            }

            /// \brief memcpy the gpu buffer into `buffer`.
            ///
            /// \throws std::invalid_argument if the size of `buffer` does not match the size of the gpu buffer.
            void to_host(std::span<T> buffer)
            {
                _COMPRESSED_PROFILE_FUNCTION();
                if (buffer.size() != this->size)
                {
                    throw std::invalid_argument(
                        std::format(
                            "Cuda: Invalid buffer passed to `to_host` function. Expected exactly {} elements but "
                            "instead"
                            " got {}.",
                            this->size,
                            buffer.size()));
                }

                cuda_api::instance().memcpy_async(
                    static_cast<void*>(buffer.data()),
                    this->get_raw(),
                    this->size * sizeof(T),
                    cudaMemcpyDeviceToHost);
            }

            /// \brief allocate and memcpy the compressed data back to the host.
            NAMESPACE_COMPRESSED_IMAGE::util::default_init_vector<T> to_host()
            {
                util::default_init_vector<T> buffer(this->size);
                this->to_host(std::span<T>(buffer.begin(), buffer.end()));
                return buffer;
            }

            T* get() noexcept
            {
                return this->data.get();
            }
            const T* get() const noexcept
            {
                return this->data.get();
            }
            void* get_raw() noexcept
            {
                return static_cast<void*>(this->get());
            }
            [[nodiscard]] const void* get_raw() const noexcept
            {
                return static_cast<const void*>(this->get());
            }

            [[nodiscard]] size_t bytes() const noexcept
            {
                return this->size * sizeof(T);
            }
        };

        template<typename T>
        using cuda_host_ptr = std::unique_ptr<T, detail::host_deleter>;

        /// \brief A non-owning view of `size()` elements of T in device (gpu) memory.
        ///
        /// Deliberately a different type from std::span: device memory must never be passed where host memory is
        /// expected, so the overloads taking a device_span are the explicit way in and out of gpu memory.
        template<typename T>
        struct device_span
        {
            T* ptr = nullptr;
            size_t count = 0;

            device_span() = default;
            device_span(T* data, size_t size) noexcept
                : ptr(data)
                , count(size)
            {
            }

            /// A device_span<T> converts to a device_span<const T>.
            template<typename U>
                requires std::is_same_v<const U, T> && (!std::is_same_v<U, T>)
            device_span(device_span<U> other) noexcept
                : ptr(other.data())
                , count(other.size())
            {
            }

            [[nodiscard]] T* data() const noexcept
            {
                return ptr;
            }
            [[nodiscard]] size_t size() const noexcept
            {
                return count;
            }
            [[nodiscard]] size_t size_bytes() const noexcept
            {
                return count * sizeof(T);
            }
            [[nodiscard]] bool empty() const noexcept
            {
                return count == 0;
            }
            [[nodiscard]] device_span subspan(size_t offset, size_t n) const noexcept
            {
                return {ptr + offset, n};
            }
        };

        /// \brief One chunk that is a rectangle of a larger row-major buffer (host memory, see device_pitched_span).
        ///
        /// The chunk holds `width` x `height` elements row by row. Its first `rows` rows hold `row_elems` elements
        /// each, read from (compression) or written to (decompression) `data + r * pitch`. The rest of the chunk is
        /// padding: compression repeats the last column and then the last row into it, decompression drops it.
        /// This is how a tile of a tiled channel is cut from (and put back into) the channel's scanlines inside the
        /// copies the engine makes anyway, with no tiled copy of the image.
        template<typename T>
        struct pitched_span
        {
            T* data = nullptr;
            size_t row_elems = 0;
            size_t rows = 0;
            size_t pitch = 0;
            size_t width = 0;
            size_t height = 0;

            /// A plain run of `count` elements: one row, no padding.
            static pitched_span contiguous(T* begin, const size_t count) noexcept
            {
                return {begin, count, 1, count, count, 1};
            }

            [[nodiscard]] size_t size() const noexcept
            {
                return width * height;
            }
            [[nodiscard]] size_t size_bytes() const noexcept
            {
                return this->size() * sizeof(T);
            }
            [[nodiscard]] bool empty() const noexcept
            {
                return this->size() == 0;
            }
            /// Whether the chunk is exactly `size()` consecutive elements at `data`.
            [[nodiscard]] bool is_contiguous() const noexcept
            {
                return rows * row_elems == this->size() && (rows <= 1 || pitch == row_elems);
            }
        };

        /// \brief A pitched_span over device (gpu) memory. A separate type for the same reason as device_span.
        template<typename T>
        struct device_pitched_span : pitched_span<T>
        {
        };

        /// \brief Check a user-provided device buffer before any work touches it.
        ///
        /// \throws std::invalid_argument if the size is not `expected_size` or the memory is not device memory
        ///         (a host pointer here would otherwise mean silent memory corruption).
        template<typename T>
        void validate_device_span(const device_span<T>& span, const size_t expected_size, std::string_view what)
        {
            if (span.size() != expected_size)
            {
                throw std::invalid_argument(
                    std::format(
                        "{}: expected a device buffer of {} elements, got {}",
                        what,
                        expected_size,
                        span.size()));
            }
            if (expected_size > 0 && !cuda_api::instance().is_device_pointer(span.data()))
            {
                throw std::invalid_argument(std::format("{}: the buffer is not device (gpu) memory", what));
            }
        }

        // ##########################################################################
        // Factory functions, use these whenever possible!
        // ##########################################################################
        template<typename T = void>
        inline cuda_device_ptr<T> make_device_mem(size_t count)
        {
            void* raw = nullptr;
            cuda_api::instance().malloc(raw, count * sizeof(T));
            return cuda_device_ptr<T>(static_cast<T*>(raw));
        }

        template<typename T = void>
        inline cuda_device_buffer<T> make_device_buffer(size_t count)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            auto managed_ptr = make_device_mem<T>(count);
            return cuda_device_buffer<T>{std::move(managed_ptr), count};
        }

        template<typename T = void>
        inline cuda_device_ptr_async<T> make_device_mem_async(size_t count, cudaStream_t stream = cudaStreamPerThread)
        {
            void* raw = nullptr;
            cuda_api::instance().malloc_async(raw, count * sizeof(T), stream);
            return cuda_device_ptr_async<T>(static_cast<T*>(raw), detail::device_deleter_async{stream});
        }

        template<typename T = void>
        inline cuda_device_buffer_async<T> make_device_buffer_async(
            size_t count,
            cudaStream_t stream = cudaStreamPerThread)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            auto managed_ptr = make_device_mem_async<T>(count, stream);
            return cuda_device_buffer_async<T>{std::move(managed_ptr), count};
        }

        template<typename T = void>
        inline cuda_host_ptr<T> make_host_mem(size_t count)
        {
            void* raw = nullptr;
            cuda_api::instance().malloc_host(raw, count * sizeof(T));
            return cuda_host_ptr<T>(static_cast<T*>(raw));
        }

        /// \brief Tuning of the gpu path: the batches in flight and the batch and staging sizes.
        ///
        /// The defaults were tuned on an RTX 5080 and may need further tweaking on smaller GPUs or multi-gpu setups
        struct gpu_settings
        {
            /// Batches in flight per device, 1-4. Each holds its codec's scratch (~420 MB for zstd, less for all
            /// others) plus about 3x its batch in device memory. With two, one batch uploads and filters while the
            /// other's kernels run which allows for efficient overlap.
            size_t lanes = 2;
            /// Input bytes per batched compress call.
            /// When unset:
            ///     per codec (zstd 128 MB, lz4 4096 blocks up to 128 MB, snappy/deflate/gdeflate 64 MB, cascaded 16
            ///     MB).
            std::optional<size_t> compress_batch_bytes;
            /// Output bytes per batched decompress call.
            size_t decompress_batch_bytes = size_t{64} << 20;
            /// Bytes of each of the two pinned host staging slots per device and lane. Fixed once the first slots are
            /// allocated: they live for the rest of the process.
            size_t staging_bytes = size_t{16} << 20;
            /// float32 host chunks holding half data (all of 4096 sampled elements convert to half and back exactly)
            /// take `f2h` instead of `fmap` at the head of the pipeline, decided per colour group (see compress_group).
            /// Off: every chunk takes the default pipeline. Decoding f2h chunks needs the f2h plugin.
            bool f2h = true;
            /// Float host chunks holding an integer image read as float or half (all of 4096 sampled elements are
            /// levels k * float(1 / N), N = 255 or 65535, see plugins/common/quant.cuh) take `q255` / `q65535` instead
            /// of `fmap` (and zigzag instead of signmag), decided per colour group. Off: never. Decoding them needs the
            /// quant plugin.
            bool quant = true;
            /// Device bytes of decoded cross-channel parents kept for the next batches that need them (reading a colour
            /// group one channel per call, the channel iterator's write-backs). 0 turns the cache off. Held until
            /// replaced or until their chunks are freed and another batch makes room, see detail::parent_cache.
            size_t parent_cache_bytes = size_t{256} << 20;
        };

        namespace detail
        {
            struct gpu_settings_state
            {
                std::mutex mutex;
                gpu_settings settings;
                bool staging_allocated = false;
            };

            inline gpu_settings_state& gpu_settings_storage()
            {
                static gpu_settings_state state;
                return state;
            }

            /// The staging size for new staging slots, which fixes it (the slots are never freed).
            inline size_t fix_staging_bytes()
            {
                auto& state = gpu_settings_storage();
                std::scoped_lock lock(state.mutex);
                state.staging_allocated = true;
                return state.settings.staging_bytes;
            }
        } // namespace detail

        /// \brief The current gpu settings. Each batched call reads them once when it starts.
        inline gpu_settings get_gpu_settings()
        {
            auto& state = detail::gpu_settings_storage();
            std::scoped_lock lock(state.mutex);
            return state.settings;
        }

        /// \brief Change the gpu settings for the calls that start afterwards.
        ///
        /// \throws std::invalid_argument for lanes outside 1-4, a zero batch or staging size, or another staging size
        ///         once the staging slots exist.
        inline void set_gpu_settings(const gpu_settings& settings)
        {
            if (settings.lanes < 1 || settings.lanes > 4)
            {
                throw std::invalid_argument(
                    std::format("gpu_settings: lanes must be between 1 and 4, got {}.", settings.lanes));
            }
            if (settings.compress_batch_bytes == size_t{0} || settings.decompress_batch_bytes == 0 ||
                settings.staging_bytes == 0)
            {
                throw std::invalid_argument("gpu_settings: the batch and staging sizes must be greater than zero.");
            }
            auto& state = detail::gpu_settings_storage();
            std::scoped_lock lock(state.mutex);
            if (state.staging_allocated && settings.staging_bytes != state.settings.staging_bytes)
            {
                throw std::invalid_argument(
                    "gpu_settings: the staging size cannot change once the staging slots are allocated.");
            }
            state.settings = settings;
        }

        /// \brief Two persistent pinned slots per device for pipelined copies between pageable host memory and the gpu.
        ///
        /// A pageable cudaMemcpyAsync makes the calling thread stage every byte through a driver buffer (~8 GB/s
        /// measured) while holding the stream. Here host threads copy one slot in parallel while the DMA engine drains
        /// (or fills) the other, so both run at full speed and overlap. The slots are allocated once per device and
        /// intentionally never freed (process lifetime, like the blosc2 pool): pinning per call costs 50-130 ms.
        ///
        /// Not thread-safe: callers hold the lane's mutex (see detail::run_lanes).
        class pinned_staging
        {
        public:
            /// \brief The staging slots of one batch lane of `device`, created on first use.
            ///
            /// Callers hold that lane's mutex, so creation and use never race for the same instance.
            static pinned_staging& for_lane(const int device, const size_t lane)
            {
                static std::array<std::array<pinned_staging*, 4>, 16> instances{};
                auto& instance = instances[static_cast<size_t>(device) % 16][lane % 4];
                if (!instance)
                {
                    instance = new pinned_staging();
                }
                return *instance;
            }

            /// \brief How a piece maps to host memory when it is a rectangle of a larger buffer (see pitched_span):
            /// `rows` host rows of `row_bytes`, `pitch` bytes apart, are the first rows of the piece, whose rows are
            /// `piece_pitch` bytes. `row_bytes == 0`: the piece is contiguous host memory.
            struct pitch2d
            {
                size_t row_bytes = 0;
                size_t rows = 0;
                size_t pitch = 0;
                size_t piece_pitch = 0;
                size_t elem_bytes = 0;
            };

            /// \brief One host input destined for `device_base + offset` (see upload). A 2D one has its padding (the
            /// last column, then the last row, repeated) filled in the slot.
            struct piece
            {
                size_t offset;
                const std::byte* data;
                size_t bytes;
                pitch2d layout{};
            };

            /// \brief One host output taken from `device_base + offset` (see download). a 2D one drops its padding.
            struct out_piece
            {
                size_t offset;
                std::byte* data;
                size_t bytes;
                pitch2d layout{};
            };


            /// \brief Upload pageable host pieces into one device buffer of `total_bytes`, enqueued on `stream`.
            ///
            /// Each slot mirrors a window of the device buffer: every piece overlapping the window is copied in at its
            /// offset (in parallel), then the window goes up in one DMA. Gaps between pieces are sent as-is (the
            /// destination is padding). Returns once the last window is enqueued, the sources may be reused then.
            void upload(
                std::byte* device_base,
                const size_t total_bytes,
                std::span<const piece> pieces,
                cudaStream_t stream)
            {
                auto& api = cuda_api::instance();
                size_t first = 0; // first piece that may still overlap the current window
                std::vector<copy_task> tasks;

                for (size_t window = 0; window < total_bytes; window += m_slot_bytes)
                {
                    const size_t window_end = std::min(window + m_slot_bytes, total_bytes);
                    auto& slot = m_slots[m_next++ % m_slots.size()];
                    api.event_synchronize(slot.drained); // its previous upload has left the slot
                    tasks.clear();
                    size_t used = 0;
                    for (size_t i = first; i < pieces.size() && pieces[i].offset < window_end; ++i)
                    {
                        const size_t begin = std::max(pieces[i].offset, window);
                        const size_t end = std::min(pieces[i].offset + pieces[i].bytes, window_end);
                        if (end <= begin)
                        {
                            first = i + 1;
                            continue;
                        }
                        if (pieces[i].layout.row_bytes == 0)
                        {
                            this->split_task(
                                slot.data + (begin - window),
                                pieces[i].data + (begin - pieces[i].offset),
                                end - begin,
                                tasks);
                        }
                        else
                        {
                            this->split_task_2d(
                                slot.data + (begin - window),
                                pieces[i].data,
                                pieces[i].layout,
                                begin - pieces[i].offset,
                                end - begin,
                                true,
                                tasks);
                        }
                        used = end - window;
                        if (end == pieces[i].offset + pieces[i].bytes)
                        {
                            first = i + 1;
                        }
                    }
                    if (used == 0)
                    {
                        continue;
                    }
                    this->run_tasks(tasks);
                    api.memcpy_async(device_base + window, slot.data, used, cudaMemcpyHostToDevice, stream);
                    api.event_record(slot.drained, stream);
                }
            }

            /// \brief Download a device buffer of `total_bytes` (ready in `stream` order) into pageable host pieces.
            ///
            /// The mirror of upload: each window of the device buffer comes down in one DMA, then the pieces
            /// overlapping it are copied out in parallel while the next window is in flight. Returns once every host
            /// piece is complete.
            void download(
                const std::byte* device_base,
                const size_t total_bytes,
                std::span<const out_piece> pieces,
                cudaStream_t stream)
            {
                auto& api = cuda_api::instance();
                const size_t windows = (total_bytes + m_slot_bytes - 1) / m_slot_bytes;
                auto enqueue = [&](const size_t w)
                {
                    auto& slot = m_slots[w % m_slots.size()];
                    const size_t begin = w * m_slot_bytes;
                    api.memcpy_async(
                        slot.data,
                        device_base + begin,
                        std::min(m_slot_bytes, total_bytes - begin),
                        cudaMemcpyDeviceToHost,
                        stream);
                    api.event_record(slot.drained, stream);
                };
                for (size_t w = 0; w < windows && w < m_slots.size(); ++w)
                {
                    api.event_synchronize(m_slots[w % m_slots.size()].drained); // a pending upload from this slot
                    enqueue(w);
                }
                // The gpu is still decompressing this batch: take the host outputs' page faults meanwhile.
                prefault(pieces);
                size_t first = 0;
                std::vector<copy_task> tasks;
                for (size_t w = 0; w < windows; ++w)
                {
                    auto& slot = m_slots[w % m_slots.size()];
                    const size_t window = w * m_slot_bytes;
                    const size_t window_end = std::min(window + m_slot_bytes, total_bytes);
                    tasks.clear();
                    for (size_t i = first; i < pieces.size() && pieces[i].offset < window_end; ++i)
                    {
                        const size_t begin = std::max(pieces[i].offset, window);
                        const size_t end = std::min(pieces[i].offset + pieces[i].bytes, window_end);
                        if (end > begin && pieces[i].layout.row_bytes == 0)
                        {
                            this->split_task(
                                pieces[i].data + (begin - pieces[i].offset),
                                slot.data + (begin - window),
                                end - begin,
                                tasks);
                        }
                        else if (end > begin)
                        {
                            this->split_task_2d(
                                pieces[i].data,
                                slot.data + (begin - window),
                                pieces[i].layout,
                                begin - pieces[i].offset,
                                end - begin,
                                false,
                                tasks);
                        }
                        if (end == pieces[i].offset + pieces[i].bytes || end <= begin)
                        {
                            first = i + 1;
                        }
                    }
                    api.event_synchronize(slot.drained);
                    this->run_tasks(tasks);
                    if (w + m_slots.size() < windows)
                    {
                        enqueue(w + m_slots.size());
                    }
                }
            }

        private:
            struct slot
            {
                std::byte* data = nullptr;
                cudaEvent_t drained = nullptr;
            };

            pinned_staging()
            {
                m_slot_bytes = detail::fix_staging_bytes();
                for (auto& s : m_slots)
                {
                    void* raw = nullptr;
                    cuda_api::instance().malloc_host(raw, m_slot_bytes);
                    s.data = static_cast<std::byte*>(raw);
                    s.drained = cuda_api::instance().event_create();
                }
            }

            /// A plain copy, or (`layout` set) the piece bytes [begin, begin + bytes) of a 2D piece: `upload` from the
            /// host rectangle at `src` into the slot at `dst`, else from the slot at `src` into the rectangle at `dst`.
            struct copy_task
            {
                std::byte* dst;
                const std::byte* src;
                size_t bytes;
                const pitch2d* layout = nullptr;
                size_t begin = 0;
                bool upload = false;
            };

            /// Split a copy into <= 1 MB tasks: one thread tops out well below the link speed.
            static void split_task(
                std::byte* dst,
                const std::byte* src,
                const size_t bytes,
                std::vector<copy_task>& tasks)
            {
                constexpr size_t step = size_t{1} << 20;
                for (size_t done = 0; done < bytes; done += step)
                {
                    tasks.push_back({dst + done, src + done, std::min(step, bytes - done)});
                }
            }

            /// The 2D form of split_task: <= 1 MB tasks over the piece bytes [begin, begin + bytes) (many short rows
            /// per task rather than one task per row).
            static void split_task_2d(
                std::byte* dst,
                const std::byte* src,
                const pitch2d& layout,
                const size_t begin,
                const size_t bytes,
                const bool upload,
                std::vector<copy_task>& tasks)
            {
                constexpr size_t step = size_t{1} << 20;
                for (size_t done = 0; done < bytes; done += step)
                {
                    const size_t n = std::min(step, bytes - done);
                    if (upload)
                    {
                        tasks.push_back({dst + done, src, n, &layout, begin + done, true});
                    }
                    else
                    {
                        tasks.push_back({dst, src + done, n, &layout, begin + done, false});
                    }
                }
            }

            /// Run a 2D task row by row: host bytes past the rectangle are padding (filled from the last element of
            /// the row and the last row on upload, skipped on download).
            static void run_task_2d(const copy_task& t)
            {
                const pitch2d& l = *t.layout;
                const size_t end = t.begin + t.bytes;
                for (size_t at = t.begin; at < end;)
                {
                    const size_t row = at / l.piece_pitch;
                    const size_t column = at % l.piece_pitch;
                    const size_t stop = std::min(end, (row + 1) * l.piece_pitch) - row * l.piece_pitch;
                    const size_t valid = std::min(stop, l.row_bytes);
                    if (t.upload)
                    {
                        std::byte* slot = t.dst + (at - t.begin);
                        const std::byte* host = t.src + std::min(row, l.rows - 1) * l.pitch;
                        if (column < valid)
                        {
                            std::memcpy(slot, host + column, valid - column);
                        }
                        // The padding repeats the row's last element: one period byte by byte (the task may start
                        // inside an element), then doubling copies whose offsets stay multiples of the element.
                        const std::byte* last = host + l.row_bytes - l.elem_bytes;
                        const size_t pad_begin = std::max(column, l.row_bytes);
                        const size_t pad = stop > pad_begin ? stop - pad_begin : 0;
                        std::byte* fill = slot + (pad_begin - column);
                        for (size_t c = 0; c < std::min(pad, l.elem_bytes); ++c)
                        {
                            fill[c] = last[(pad_begin + c - l.row_bytes) % l.elem_bytes];
                        }
                        for (size_t filled = l.elem_bytes; filled < pad; filled *= 2)
                        {
                            std::memcpy(fill + filled, fill, std::min(filled, pad - filled));
                        }
                    }
                    else if (row < l.rows && column < valid)
                    {
                        std::memcpy(t.dst + row * l.pitch + column, t.src + (at - t.begin), valid - column);
                    }
                    at = row * l.piece_pitch + stop;
                }
            }

            /// Write once into every page of the host pieces, in parallel, so fresh (never touched) outputs take their
            /// first-touch page faults here - overlapped with the gpu work still in flight - instead of inside the
            /// window copies. Each write stays inside its own piece: chunk edges are not page aligned, and the rest of
            /// a shared page may belong to a piece another lane is copying out right now. The bytes written are
            /// overwritten by the copies that follow.
            static void prefault(std::span<const out_piece> pieces)
            {
                // TODO: this is garbage, we should not be hardcoding a page size.
                constexpr size_t page = 4096;
                std::vector<copy_task> tasks;
                for (const auto& piece : pieces)
                {
                    if (piece.layout.row_bytes == 0)
                    {
                        pinned_staging::split_task(piece.data, piece.data, piece.bytes, tasks);
                        continue;
                    }
                    for (size_t row = 0; row < piece.layout.rows; ++row)
                    {
                        std::byte* line = piece.data + row * piece.layout.pitch;
                        pinned_staging::split_task(line, line, piece.layout.row_bytes, tasks);
                    }
                }
                std::for_each(
                    std::execution::par,
                    tasks.begin(),
                    tasks.end(),
                    [](const copy_task& t)
                    {
                        auto* bytes = static_cast<volatile std::byte*>(t.dst);
                        for (size_t offset = 0; offset < t.bytes; offset += page)
                        {
                            bytes[offset] = std::byte{0};
                        }
                    });
            }

            static void run_tasks(const std::vector<copy_task>& tasks)
            {
                const auto run = [](const copy_task& t)
                {
                    if (t.layout)
                    {
                        run_task_2d(t);
                    }
                    else
                    {
                        std::memcpy(t.dst, t.src, t.bytes);
                    }
                };
                if (tasks.size() == 1)
                {
                    run(tasks[0]);
                    return;
                }
                std::for_each(std::execution::par, tasks.begin(), tasks.end(), run);
            }

            std::array<slot, 2> m_slots{};
            size_t m_slot_bytes = 0;
            size_t m_next = 0;
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
