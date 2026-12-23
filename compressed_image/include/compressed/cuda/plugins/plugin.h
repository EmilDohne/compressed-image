/*
The base class of the hooks that load a CUDA plugin and call its functions.
*/

#pragma once

#include <cuda_runtime.h>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/cuda/hooks/proc_util.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace detail
        {
            /// \brief The file name of the CUDA plugin `name`, i.e. of the cmake target `compressed_<name>_plugin`.
            [[nodiscard]] inline std::string plugin_file_name(const std::string_view name)
            {
#if defined(_WIN32)
                return std::format("compressed_{}_plugin.dll", name);
#else
                return std::format("libcompressed_{}_plugin.so", name);
#endif
            }

            /// \brief A CUDA plugin, loaded when the hook is constructed.
            ///
            /// A plugin that cannot be found is not an error, the hook is unavailable then. A plugin that was found has
            /// to export every function its hook declares.
            class plugin_library
            {
            public:
                plugin_library(const plugin_library&) = delete;
                plugin_library& operator=(const plugin_library&) = delete;
                plugin_library(plugin_library&&) = delete;
                plugin_library& operator=(plugin_library&&) = delete;

                [[nodiscard]] bool available() const noexcept
                {
                    return m_library.loaded();
                }

                /// \brief The file the plugin was loaded from, or nullopt if it is not loaded.
                [[nodiscard]] std::optional<std::string> library_path() const
                {
                    return m_library.path();
                }

                /// \brief The file name of the plugin, e.g. compressed_delta_plugin.dll.
                [[nodiscard]] const std::string& file_name() const noexcept
                {
                    return m_library.name();
                }

            protected:
                explicit plugin_library(const std::string_view name)
                    : m_library(plugin_file_name(name))
                {
                }

                ~plugin_library() = default;

                /// \brief The library to resolve the functions of the hook from.
                [[nodiscard]] const proc::dynamic_library& library() const noexcept
                {
                    return m_library;
                }

                /// \brief Call a function of the plugin.
                ///
                /// \throws std::runtime_error naming the function if it fails or if the plugin is not loaded.
                template<typename Signature, typename... Args>
                static void call(const proc::dynamic_function<Signature>& function, Args&&... args)
                {
                    cuda_api::instance().throw_on_error(function(std::forward<Args>(args)...), function.name());
                }

            private:
                proc::dynamic_library m_library;
            };
        } // namespace detail
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
