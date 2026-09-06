cmake_minimum_required(VERSION 3.15...3.26)
# SKBUILD_PROJECT_NAME is only defined under scikit-build-core. Without a fallback this
# expands to `project(LANGUAGES CXX)`, which cmake parses as a project literally named
# "LANGUAGES" (and warns about it).
set(_ci_py_project_name "${SKBUILD_PROJECT_NAME}")
if (NOT _ci_py_project_name)
    set(_ci_py_project_name compressed_image_python)
endif ()
project(${_ci_py_project_name} LANGUAGES CXX)

include(GNUInstallDirs)

set(PYBIND11_FINDPYTHON ON)
pybind11_add_module(compressed_image_py bindings/main.cpp)
# Ensure we build as compressed_image and not compressed_image_py
set_target_properties(compressed_image_py PROPERTIES OUTPUT_NAME compressed_image)
target_include_directories(compressed_image_py PRIVATE compressed_image bindings)
target_link_libraries(compressed_image_py PUBLIC nlohmann_json pybind11_json py_image_util compressed_image)

install(TARGETS compressed_image_py
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})

# The filter plugins and nvcomp are dlopen'd by bare name from inside the extension
# (see compressed/cuda/proc_util.h). On linux glibc resolves a slash-free dlopen name
# against the *calling* object's DT_RUNPATH, and the call site is compiled into the
# extension itself - so $ORIGIN is what lets it find the libraries sitting next to it.
# Not gated on SKBUILD: auditwheel expects $ORIGIN anyway and appends its own entry.
if (UNIX AND NOT APPLE)
    set_target_properties(compressed_image_py PROPERTIES
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN")
endif ()

# ------------------------------------------------------------------------------
# Local development layout.
#
# A plain `cmake --build` used to drop a bare `compressed_image.<ext>` into the
# build dir, with none of the package wrapper and none of the runtime libraries,
# so developers had to hand-copy files around after every rebuild. Instead we
# assemble a complete, importable package in the build tree that mirrors the
# wheel layout:
#
#   <build>/python/[<Config>/]compressed_image/
#       __init__.py, py.typed, _stubs/...
#       lib/compressed_image.<ext>
#       lib/compressed_<filter>_plugin.<dll|so>      (if the CUDA kernels are on)
#       lib/nvcomp64_5.dll | libnvcomp.so
#
# `<build>/python` is then all that needs to be on sys.path - which is what the
# repo-root conftest.py and docs/conf.py do automatically.
#
# Skipped under scikit-build-core: there the wheel is assembled from the install()
# rules above and delvewheel's --add-path is pinned to the default output dir, so
# the wheel build stays byte-for-byte what it was.
# ------------------------------------------------------------------------------
if (NOT SKBUILD)
    get_property(_ci_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if (_ci_multi_config)
        # A generator expression in the OUTPUT_DIRECTORY suppresses cmake's automatic
        # per-config subdirectory, so we place it ourselves and keep the package root
        # (rather than the extension) as the innermost per-config element.
        set(_ci_py_stage_root "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>")
    else ()
        set(_ci_py_stage_root "${CMAKE_CURRENT_BINARY_DIR}")
    endif ()
    set(_ci_py_package_dir "${_ci_py_stage_root}/compressed_image")

    # Hard-coded `lib` rather than ${CMAKE_INSTALL_LIBDIR}: GNUInstallDirs resolves to
    # lib64 on RHEL-family distros, and the dev tree layout should not vary per distro.
    # __init__.py accepts lib, lib64 and a flat layout, so both this and the manylinux
    # wheel (lib64) work.
    set_target_properties(compressed_image_py PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${_ci_py_package_dir}/lib")

    # Keep the windows import library (.lib/.exp) out of the staged package.
    set_target_properties(compressed_image_py PROPERTIES
            ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

    # Stage the pure-python half of the package. This deliberately is *not* a POST_BUILD
    # step on compressed_image_py: editing only __init__.py or a .pyi leaves the extension
    # up to date, the link step never runs, and a POST_BUILD command would never fire.
    add_custom_target(compressed_image_py_module ALL
            COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/py_module/compressed_image"
            "${_ci_py_package_dir}"
            COMMENT "Staging the compressed_image python package into the build tree"
            VERBATIM)
    add_dependencies(compressed_image_py compressed_image_py_module)

    # Runtime dependencies have to sit in the same directory as the extension, mirroring
    # what test/ and benchmark/ already do for their executables. The plugin targets only
    # exist when COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS is on, hence the guard.
    foreach (_ci_plugin IN ITEMS bytedelta delta xordelta shuffle fmap)
        if (TARGET compressed_${_ci_plugin}_plugin)
            add_dependencies(compressed_image_py compressed_${_ci_plugin}_plugin)
            copy_plugin_to_target(compressed_image_py compressed_${_ci_plugin}_plugin)
        endif ()
    endforeach ()

    if (NVCOMP_RUNTIME_BINARIES)
        add_custom_command(
                TARGET compressed_image_py POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${NVCOMP_RUNTIME_BINARIES}
                $<TARGET_FILE_DIR:compressed_image_py>
                COMMENT "Syncing nvcomp runtime dependencies next to the python extension..."
        )
    endif ()
endif ()

# ------------------------------------------------------------------------------
# Optional: regenerate the .pyi type stubs from the freshly built module so they
# cannot silently drift out of sync with the bindings. This is opt-in (not part
# of ALL) because it needs the module's runtime dependencies (nvcomp, the filter
# plugins and OpenImageIO) importable, plus `pip install pybind11-stubgen`.
#
#   cmake --build <build-dir> --target compressed_image_stubs
#
# It writes the generated stub tree under _stubs/_generated so you can diff it
# against the hand-maintained _stubs/_compressed_image.pyi and copy across what
# changed (the package uses a custom _stubs layout that stubgen does not mirror
# 1:1, so this is a review aid rather than a drop-in overwrite).
#
# PYTHONPATH points at the directory holding the extension (not the staged package
# root) so stubgen introspects the raw pybind11 module, which is what
# _stubs/_compressed_image.pyi describes.
# ------------------------------------------------------------------------------
find_program(PYBIND11_STUBGEN_EXECUTABLE pybind11-stubgen)
if (PYBIND11_STUBGEN_EXECUTABLE)
    add_custom_target(compressed_image_stubs
        COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=$<TARGET_FILE_DIR:compressed_image_py>"
                ${PYBIND11_STUBGEN_EXECUTABLE} compressed_image
                -o ${CMAKE_CURRENT_SOURCE_DIR}/py_module/compressed_image/_stubs/_generated
        DEPENDS compressed_image_py
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        COMMENT "Regenerating .pyi stubs via pybind11-stubgen (into _stubs/_generated for review)"
        VERBATIM)
else ()
    message(STATUS "pybind11-stubgen not found; 'compressed_image_stubs' target unavailable "
                   "(pip install pybind11-stubgen to enable stub regeneration).")
endif ()
