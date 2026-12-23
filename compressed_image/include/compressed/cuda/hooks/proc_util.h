/*
Header for various procutils such as finding symbols in a file and raising the appropriate error if it cannot be located.

Note: This expects windows/linux as it is part of the cuda subfolder which only support windows and linux. It is not 
	  intended to be a generic dll/so module. It is an implementation detail of compressed-image and should not be used
	  outside of it!
*/

#pragma once

#include <format>
#include <memory>
#include <optional>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#if defined(__linux__)
// For dlinfo/link_map, used to report which file a library was actually resolved from (linux only, as is
// their use below; macOS has neither).
#include <link.h>
#endif

#include "compressed/macros.h"
#include "compressed/cuda/exceptions.h"


namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace proc
        {
            // Platform-independent handle type
#if defined(_WIN32)
            // HMODULE decays down to PVOID which is void* but for ease of use later we alias it directly.
            using library_handle_impl_ = HMODULE;
#else
            using library_handle_impl_ = void*;
#endif

            /// Custom deleter for unique_ptr freeing/closing a dll/so automatically on destruction.
            struct library_deleter
            {
                void operator()(library_handle_impl_ handle) const
                {
                    if (!handle) return;
#if defined(_WIN32)
                    FreeLibrary(handle);
#else
                    dlclose(handle);
#endif
                }
            };

            /// Unique-ptr wrapped handle pointer, is automatically freed on destruction.
            using library_handle = std::unique_ptr<std::remove_pointer_t<library_handle_impl_>, library_deleter>;

            /// Function to load a library and return a unique_ptr-managed handle
            ///
            /// \param name The library file name to load.
            /// \param quiet Suppress the warning when the library cannot be loaded. Used when probing
            ///              several candidate names, where a miss is expected and only the final
            ///              failure is worth reporting.
            inline library_handle load_library(std::string name, bool quiet = false)
            {
                library_handle_impl_ handle = nullptr;

#if defined(_WIN32)
                // LOAD_LIBRARY_SEARCH_DEFAULT_DIRS makes the loader honour directories registered
                // through AddDllDirectory - which is what python's os.add_dll_directory does, and the
                // only way a plugin sitting next to a .pyd is ever found (the "application directory"
                // for an extension module is python.exe's, not the module's). A plain LoadLibrary
                // ignores those registrations entirely.
                //
                // That search does not cover PATH, so fall back to the default search afterwards for
                // setups that rely on it - e.g. the cuda toolkit's bin directory supplying cudart.
                handle = LoadLibraryExA(name.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                if (!handle)
                {
                    handle = LoadLibraryA(name.c_str());
                }
#elif defined(__linux__)
                handle = dlopen(name.c_str(), RTLD_GLOBAL | RTLD_LAZY);
#endif

                if (!handle)
                {
                    if (!quiet)
                    {
                        NAMESPACE_COMPRESSED_IMAGE::get_logger()->warn(std::format("Failed to load library: {}", name));
                    }
                    return nullptr;
                }

                return library_handle(handle);
            }

            /// \brief Resolve the file a loaded library was actually mapped from.
            ///
            /// Everything here is opened by bare name and resolved by the platform loader, so which
            /// file ends up in the process is not knowable from the call site - it depends on
            /// AddDllDirectory registrations, PATH, RUNPATH and whatever else the loader consults.
            /// Reporting the resolved path is what makes "which cudart/plugin did I actually get"
            /// answerable, and that is normally the question behind a machine silently falling back
            /// to the cpu.
            ///
            /// \param handle The loaded library handle. A null handle yields no path.
            ///
            /// \return The absolute (windows) or loader-recorded (linux) path, or nullopt if it
            ///         cannot be determined.
            inline std::optional<std::string> module_path(const library_handle& handle)
            {
                if (!handle)
                {
                    return std::nullopt;
                }

#if defined(_WIN32)
                // The path can exceed MAX_PATH, so grow until it fits rather than truncating - a
                // silently truncated path is worse than no path at all in a diagnostic.
                std::string buffer(MAX_PATH, '\0');
                while (true)
                {
                    const DWORD written = GetModuleFileNameA(
                        handle.get(),
                        buffer.data(),
                        static_cast<DWORD>(buffer.size())
                    );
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
                // l_name is whatever the loader recorded for the object. It is empty for the main
                // executable, which is never one of ours, but guard against it anyway.
                const struct link_map* map = nullptr;
                if (dlinfo(handle.get(), RTLD_DI_LINKMAP, &map) != 0 || !map || !map->l_name || !*map->l_name)
                {
                    return std::nullopt;
                }
                return std::string(map->l_name);
#else
                return std::nullopt;
#endif
            }

            /// \brief retrieves the symbol `symbol_name` from the given library handle
            ///
            /// \param handle The library handle to load the symbol from
            /// \param symbol_name The symbol name to load
            /// \param object_name The name of the library handle. may be left empty, only used for error messages.
            template <typename func_sig>
            func_sig get_symbol(library_handle& handle, std::string symbol_name, std::string object_name)
            {
                if (!handle)
                {
                    throw std::invalid_argument(
                        std::format(
                            "Internal: passed empty library handle while retrieving symbol of name {} from object {}",
                            symbol_name,
                            object_name
                        )
                    );
                }

#if defined(_WIN32)
                func_sig func_ptr = reinterpret_cast<func_sig>(GetProcAddress(handle.get(), symbol_name.c_str()));
#elif defined(__linux__)
                func_sig func_ptr = reinterpret_cast<func_sig>(dlsym(handle.get(), symbol_name.c_str()));
#else
                func_sig func_ptr = nullptr;
                throw symbol_not_found(
                    std::format(
                        "Unable to find symbol {} in library {} as we are on an unsupported platform for CUDA.",
                        symbol_name,
                        object_name
                    )
                );
#endif

                if (!func_ptr)
                {
                    throw symbol_not_found(
                        std::format(
                            "Unable to find symbol {} in library {} while dynamically loading it.",
                            symbol_name,
                            object_name
                        )
                    );
                }
                return func_ptr;
            }
        } // namespace proc
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
