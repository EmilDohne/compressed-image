#pragma once

#include <cuda_runtime.h>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/cuda/hooks/proc_util.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda::detail
    {
        /// \brief The file name of the CUDA plugin `name`, as cmake/load_cuda_plugins.cmake builds it
        /// (target `compressed_<name>_plugin`).
        inline std::string plugin_file_name(const std::string_view name)
        {
#if defined(_WIN32)
            return std::format("compressed_{}_plugin.dll", name);
#else
            return std::format("libcompressed_{}_plugin.so", name);
#endif
        }

        /// \brief One dynamically loaded CUDA plugin: the base of every plugin hook.
        ///
        /// The library is looked up by name on the search path when the hook is constructed. A plugin failing to load
        /// is not an error (pipelines skip the filter), so `available()` and `library_path()` are the only way to tell
        /// a skipped filter from an applied one. Once loaded, every symbol a hook asks for is required.
        class plugin_library
        {
        public:
            [[nodiscard]] bool available() const noexcept
            {
                return m_handle != nullptr;
            }

            /// \brief The file the plugin was resolved from, or nullopt if it is not loaded.
            [[nodiscard]] std::optional<std::string> library_path() const
            {
                return proc::module_path(m_handle);
            }

            /// \brief The plugin's file name, e.g. compressed_delta_plugin.dll.
            [[nodiscard]] const std::string& file_name() const noexcept
            {
                return m_file;
            }

            /// Singletons, so no copy or move.
            plugin_library(const plugin_library&) = delete;
            plugin_library& operator=(const plugin_library&) = delete;
            plugin_library(plugin_library&&) = delete;
            plugin_library& operator=(plugin_library&&) = delete;

        protected:
            explicit plugin_library(const std::string_view name)
                : m_file(plugin_file_name(name))
                , m_handle(proc::load_library(m_file))
            {
            }

            ~plugin_library() = default;

            /// \brief The entry point `name` of the loaded plugin; throws if it is missing. Only call when available().
            template<typename Fn>
            Fn symbol(const std::string& name)
            {
                return proc::get_symbol<Fn>(m_handle, name, m_file);
            }

            /// \brief Call the entry point `fn` (named `name` in errors) and throw if it is not loaded or fails.
            template<typename Fn, typename... Args>
            void call(const Fn fn, const std::string_view name, Args&&... args) const
            {
                if (!fn)
                {
                    throw std::runtime_error(
                        std::format("Plugin function '{}' is unavailable (plugin '{}' not loaded).", name, m_file));
                }
                if (const cudaError_t err = fn(std::forward<Args>(args)...); err != cudaSuccess)
                {
                    throw std::runtime_error(
                        std::format("{} failed: {}", name, cuda_api::instance().get_error_string(err)));
                }
            }

        private:
            std::string m_file;
            proc::library_handle m_handle;
        };
    } // namespace cuda::detail
} // namespace NAMESPACE_COMPRESSED_IMAGE
