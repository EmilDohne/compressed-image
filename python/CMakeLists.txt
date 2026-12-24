cmake_minimum_required(VERSION 3.15...3.26)
# SKBUILD_PROJECT_NAME is only defined by scikit-build-core.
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

# Let the extension find the filter plugins, nvcomp and cudart next to it.
if (UNIX AND NOT APPLE)
    set_target_properties(compressed_image_py PROPERTIES
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN")
endif ()

# ##############################################################################
# Assemble an importable package in the build directory
# ##############################################################################
# This has the same layout as the wheel:
#
#   <build>/python/[<Config>/]compressed_image/
#       __init__.py, py.typed, _stubs/...
#       lib/compressed_image.<ext>
#       lib/compressed_<filter>_plugin.<dll|so>      (gpu variants only)
#       lib/nvcomp64_5.dll | libnvcomp.so.5          (gpu variants only)
#       lib/cudart64_<N>.dll | libcudart.so.<N>      (gpu variants only)
#
# conftest.py and docs/conf.py add `<build>/python` to sys.path. Wheels are assembled from the install rules above instead.
if (NOT SKBUILD)
    get_property(_ci_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if (_ci_multi_config)
        set(_ci_py_stage_root "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>")
    else ()
        set(_ci_py_stage_root "${CMAKE_CURRENT_BINARY_DIR}")
    endif ()
    set(_ci_py_package_dir "${_ci_py_stage_root}/compressed_image")

    # This is always lib in the build directory, while CMAKE_INSTALL_LIBDIR may be lib64.
    set_target_properties(compressed_image_py PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${_ci_py_package_dir}/lib")

    # Keep the import library out of the package.
    set_target_properties(compressed_image_py PROPERTIES
            ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

    # Copy the python files. This is a target of its own, as a POST_BUILD step would not run if only these were modified.
    add_custom_target(compressed_image_py_module ALL
            COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/py_module/compressed_image"
            "${_ci_py_package_dir}"
            COMMENT "Staging the compressed_image python package into the build tree"
            VERBATIM)
    add_dependencies(compressed_image_py compressed_image_py_module)

    compressed_stage_gpu_runtime(compressed_image_py)
endif ()

# ##############################################################################
# Generate the type stubs from the extension
# ##############################################################################
# This writes them to _stubs/_generated for comparing them with _stubs/_compressed_image.pyi, which is maintained by hand. It
# needs `pip install pybind11-stubgen` and is not built by default:
#
#   cmake --build <build-dir> --target compressed_image_stubs
#
# PYTHONPATH is the directory of the extension so that the stubs describe it instead of the package.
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
    message(STATUS "pybind11-stubgen not found, 'compressed_image_stubs' target unavailable "
                   "(pip install pybind11-stubgen to enable stub regeneration).")
endif ()
