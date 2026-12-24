/*
Loading shared libraries at runtime and resolving their functions by name.

This header file includes the following classes:

dynamic_library
    A RAII-managed dll/so opened by name. Empty if the library could not be found.

dynamic_function
    One function of a dynamic_library, typed by its signature.

Note: Only windows and linux are supported, as these are the only platforms with a cuda runtime. This is an
      implementation detail of compressed-image and not intended as a generic dll/so wrapper.
*/

#pragma once

#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#if defined(__linux__)
// For dlinfo and link_map, which tell us which file a library was resolved from.
#include <link.h>
#endif

#include "compressed/cuda/exceptions.h"
#include "compressed/logger.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace proc
        {
            namespace detail
            {
                /// \brief The platform's library handle type.
#if defined(_WIN32)
                using native_handle = HMODULE;
#else
                using native_handle = void*;
#endif

                /// \brief Closes a library handle on destruction of its unique_ptr.
                struct library_deleter
                {
                    void operator()(native_handle handle) const noexcept
                    {
#if defined(_WIN32)
                        FreeLibrary(handle);
#else
                        dlclose(handle);
#endif
                    }
                };
            } // namespace detail


            /// \brief A shared library opened by name, closed again on destruction.
            ///
            /// A library that cannot be found is not an error, it leaves the object empty (see `loaded`).
            class dynamic_library
            {
            public:
                /// \brief An empty library.
                dynamic_library() = default;

                /// \brief Load the library `name`.
                ///
                /// \param name The library file name, resolved by the platform loader. Empty loads nothing.
                explicit dynamic_library(std::string name)
                    : m_name(std::move(name))
                    , m_handle(dynamic_library::open(m_name))
                {
                    if (!this->loaded() && !m_name.empty())
                    {
                        NAMESPACE_COMPRESSED_IMAGE::get_logger()->warn(
                            std::format("Failed to load library: {}", m_name));
                    }
                }

                [[nodiscard]] bool loaded() const noexcept
                {
                    return m_handle != nullptr;
                }

                /// \brief The file name the library was looked up by.
                [[nodiscard]] const std::string& name() const noexcept
                {
                    return m_name;
                }

                /// \brief The file the library was loaded from, or nullopt if it is not loaded.
                ///
                /// Libraries are opened by name only, so the directories known to the platform loader decide which file
                /// ends up in the process.
                [[nodiscard]] std::optional<std::string> path() const
                {
                    if (!this->loaded())
                    {
                        return std::nullopt;
                    }

#if defined(_WIN32)
                    // The path may be longer than MAX_PATH, grow the buffer until it fits.
                    std::string buffer(MAX_PATH, '\0');
                    while (true)
                    {
                        const DWORD written =
                            GetModuleFileNameA(m_handle.get(), buffer.data(), static_cast<DWORD>(buffer.size()));
                        if (written == 0)
                        {
                            return std::nullopt;
                        }
                        if (written < buffer.size())
                        {
                            buffer.resize(written);
                            return buffer;
                        }
                        buffer.resize(buffer.size() * 2);
                    }
#elif defined(__linux__)
                    const link_map* map = nullptr;
                    if (dlinfo(m_handle.get(), RTLD_DI_LINKMAP, &map) != 0 || !map || !map->l_name || !*map->l_name)
                    {
                        return std::nullopt;
                    }
                    return std::string(map->l_name);
#else
                    return std::nullopt;
#endif
                }

                /// \brief The address of the exported function `function_name`.
                ///
                /// \throws std::invalid_argument if the library is not loaded.
                /// \throws symbol_not_found if the library does not export the function.
                template<typename Signature>
                [[nodiscard]] Signature* symbol(const std::string& function_name) const
                {
                    if (!this->loaded())
                    {
                        throw std::invalid_argument(
                            std::format(
                                "Internal: tried to retrieve the function {} from the library {} which is not loaded.",
                                function_name,
                                m_name));
                    }

                    Signature* function = nullptr;
#if defined(_WIN32)
                    function = reinterpret_cast<Signature*>(GetProcAddress(m_handle.get(), function_name.c_str()));
#elif defined(__linux__)
                    function = reinterpret_cast<Signature*>(dlsym(m_handle.get(), function_name.c_str()));
#endif

                    if (!function)
                    {
                        throw symbol_not_found(
                            std::format("Unable to find the function {} in library {}.", function_name, m_name));
                    }
                    return function;
                }

            private:
                using handle =
                    std::unique_ptr<std::remove_pointer_t<proc::detail::native_handle>, proc::detail::library_deleter>;

                static handle open([[maybe_unused]] const std::string& name)
                {
                    proc::detail::native_handle library = nullptr;
#if defined(_WIN32)
                    // LOAD_LIBRARY_SEARCH_DEFAULT_DIRS covers the directories registered with AddDllDirectory, which is
                    // what python's os.add_dll_directory does. It does not cover PATH, the second lookup does.
                    if (!name.empty())
                    {
                        library = LoadLibraryExA(name.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                    }
                    if (!library && !name.empty())
                    {
                        library = LoadLibraryA(name.c_str());
                    }
#elif defined(__linux__)
                    if (!name.empty())
                    {
                        library = dlopen(name.c_str(), RTLD_GLOBAL | RTLD_LAZY);
                    }
#endif
                    return handle(library);
                }

                std::string m_name;
                handle m_handle;
            };


            template<typename Signature>
            class dynamic_function;

            /// \brief A function of a library loaded at runtime.
            ///
            /// Unavailable while its library is not loaded. Calling it then throws instead of dereferencing a nullptr.
            template<typename Result, typename... Parameters>
            class dynamic_function<Result(Parameters...)>
            {
            public:
                /// \brief Resolve the function `name` if `library` is loaded.
                ///
                /// \throws symbol_not_found if the loaded library does not export the function.
                dynamic_function(const dynamic_library& library, std::string name)
                    : m_name(std::move(name))
                    , m_function(library.loaded() ? library.symbol<Result(Parameters...)>(m_name) : nullptr)
                {
                }

                [[nodiscard]] bool available() const noexcept
                {
                    return m_function != nullptr;
                }

                /// \brief The name the function is exported by.
                [[nodiscard]] const std::string& name() const noexcept
                {
                    return m_name;
                }

                /// \throws std::runtime_error if the function is unavailable.
                Result operator()(Parameters... arguments) const
                {
                    if (!this->available())
                    {
                        throw std::runtime_error(
                            std::format("The function '{}' is unavailable as its library is not loaded.", m_name));
                    }
                    return m_function(arguments...);
                }

            private:
                std::string m_name;
                Result (*m_function)(Parameters...) = nullptr;
            };
        } // namespace proc
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
