/*
Iterating over the chunks of a channel from python.

This header file includes the following:

chunk_iterator
    The python class, which returns the chunks as numpy arrays.

typed_chunk_iterator
    Its implementation for the type of a channel.
*/

#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <span>
#include <type_traits>
#include <utility>

#include "compressed/iterators/channel.h"
#include "util/npy_half.h"

namespace py = pybind11;

namespace compressed_py
{
    /// \brief Returns the chunks of a channel as 1D numpy arrays.
    class chunk_iterator
    {
    public:
        virtual ~chunk_iterator() = default;

        /// \brief Store the previous chunk if the iterator is writable and return the next one.
        ///
        /// \throws py::stop_iteration if there are no more chunks.
        virtual py::array next() = 0;

        /// \brief Store the current chunk if the iterator is writable and end the iteration.
        virtual void close() = 0;
    };

    /// \brief The `chunk_iterator` for channels of the type `T`, which is const if the chunks are read-only.
    ///
    /// The arrays refer to the memory of the iterator, which is not reused while an array or a view of it exists.
    template<typename T>
    class typed_chunk_iterator final : public chunk_iterator
    {
    public:
        typed_chunk_iterator(compressed::channel_iterator<T> begin, compressed::channel_iterator<T> end)
            : m_iterator(std::move(begin))
            , m_end(std::move(end))
        {
        }

        typed_chunk_iterator(const typed_chunk_iterator&) = delete;
        typed_chunk_iterator& operator=(const typed_chunk_iterator&) = delete;

        /// \brief Store the current chunk. Errors are only logged, unlike in `close`.
        ~typed_chunk_iterator() override
        {
            this->lock_chunk();
            const py::gil_scoped_release release;
            m_iterator = {};
        }

        py::array next() override
        {
            this->lock_chunk();

            std::span<T> pixels;
            std::shared_ptr<const void> owner;
            {
                const py::gil_scoped_release release;
                const std::scoped_lock lock(m_mutex);
                if (std::exchange(m_started, true) && m_iterator != m_end)
                {
                    ++m_iterator;
                }
                if (m_iterator != m_end)
                {
                    const auto chunk = *m_iterator;
                    pixels = std::span<T>(chunk.data(), chunk.size());
                    owner = m_iterator.chunk_owner();
                    // Python may read the channel before it asks for the next chunk.
                    m_iterator.wait_for_stores();
                }
            }
            if (!owner)
            {
                throw py::stop_iteration();
            }

            const py::capsule base(
                new std::shared_ptr<const void>(std::move(owner)),
                [](void* pointer) { delete static_cast<std::shared_ptr<const void>*>(pointer); });
            m_chunk = py::array_t<std::remove_const_t<T>>(static_cast<py::ssize_t>(pixels.size()), pixels.data(), base);
            if constexpr (std::is_const_v<T>)
            {
                this->lock_chunk();
            }
            return m_chunk;
        }

        void close() override
        {
            this->lock_chunk();
            const py::gil_scoped_release release;
            const std::scoped_lock lock(m_mutex);
            if (m_iterator != m_end)
            {
                auto iterator = std::exchange(m_iterator, m_end);
                iterator.store();
            }
        }

    private:
        /// \brief Make the current array read-only, as changes to it would not be stored anymore.
        void lock_chunk() noexcept
        {
            if (m_chunk)
            {
                py::detail::array_proxy(m_chunk.ptr())->flags &= ~py::detail::npy_api::NPY_ARRAY_WRITEABLE_;
            }
        }

        compressed::channel_iterator<T> m_iterator;
        compressed::channel_iterator<T> m_end;
        /// Whether `next` was called before.
        bool m_started = false;
        /// Held while the GIL is released, as several threads may use the same iterator.
        std::mutex m_mutex{};
        /// The array that was returned last.
        py::object m_chunk{};
    };
} // namespace compressed_py
