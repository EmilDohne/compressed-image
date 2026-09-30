#########################################################################################
# Base configuration
#########################################################################################

cmake_minimum_required(VERSION 3.19)
set(VCPKG_LIBRARY_LINKAGE static)

if (POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif ()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
set(CMAKE_CXX_STANDARD 20)
project(CompressedImageBuild)

#########################################################################################
# Options
#########################################################################################

# If we are compiling from this source tree, automatically turn on all the options. This behavior can be disabled
# by passing -D_COMPRESSED_MAIN_PROJECT=OFF while compiling.
set(_COMPRESSED_MAIN_PROJECT OFF)
option(
        COMPRESSED_DETERMINE_MAIN_PROJECT
        "Whether to automatically determine if we are building this module as main project"
        ON
)
if (CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR AND COMPRESSED_DETERMINE_MAIN_PROJECT)
    message("Compiling compressed-image as main project")
    set(_COMPRESSED_MAIN_PROJECT ON)
else ()
    set(_COMPRESSED_MAIN_PROJECT OFF)
endif ()

if (_COMPRESSED_MAIN_PROJECT)
    set(COMPRESSED_IMAGE_USE_VCPKG ON)
    set(COMPRESSED_IMAGE_BUILD_TESTS ON)
    set(COMPRESSED_IMAGE_BUILD_EXAMPLES ON)
    set(COMPRESSED_IMAGE_BUILD_PYTHON ON)
    set(COMPRESSED_IMAGE_BUILD_DOCS ON)
    set(COMPRESSED_IMAGE_BUILD_BENCHMARKS ON)
    set(COMPRESSED_IMAGE_EXTENDED_WARNINGS ON)
    set(COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS ON)
endif ()

option(COMPRESSED_IMAGE_USE_VCPKG "Whether to use the submodule version of vcpkg to resolve the dependencies instead of system libraries." OFF)
option(COMPRESSED_IMAGE_EXTENDED_WARNINGS "Whether to compile with extended warnings (-Wextra, -Werror etc.)" OFF)
option(COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS "Whether to compile the CUDA filter kernels ran prior to compression/decompression." ON)
option(COMPRESSED_IMAGE_BUILD_TESTS OFF)
option(COMPRESSED_IMAGE_BUILD_EXAMPLES OFF)
option(COMPRESSED_IMAGE_BUILD_DOCS OFF)
option(COMPRESSED_IMAGE_BUILD_BENCHMARKS OFF)
option(COMPRESSED_IMAGE_BUILD_PYTHON OFF)

option(_COMPRESSED_IMAGE_SANITIZE_FLAGS "Internal CI flag for enabling sanitizer builds" OFF)


#########################################################################################
# Third-party libraries
#########################################################################################

# Include the local vcpkg toolchain, if requested, otherwise it is up to the user
# to provide a valid OpenImageIO library (that can be found via find_package)
if (COMPRESSED_IMAGE_USE_VCPKG)
    include("${CMAKE_CURRENT_LIST_DIR}/thirdparty/vcpkg/scripts/buildsystems/vcpkg.cmake")
endif ()

#########################################################################################
# Third-party libraries - CPU Compression
#########################################################################################

# C-Blosc2, this is our main cpu compression/decompression library
set(DEACTIVATE_ZLIB ON)
set(BUILD_TESTS OFF)
set(BUILD_FUZZERS OFF)
set(BUILD_BENCHMARKS OFF)
set(BUILD_EXAMPLES OFF)
add_subdirectory(thirdparty/c-blosc2)

add_library(compressed__blosc2_include INTERFACE)
target_include_directories(compressed__blosc2_include SYSTEM INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/c-blosc2/include>
        $<INSTALL_INTERFACE:include>
)
add_library(compressed::blosc2_include ALIAS compressed__blosc2_include)

#########################################################################################
# Third-party libraries - GPU Compression
#########################################################################################

# Resolve the gpu variant (cpu / cu12 / cu13), the CUDA runtime headers and, for the
# gpu variants, the toolkit + GPU architectures. Defines COMPRESSED_IMAGE_GPU_VARIANT,
# COMPRESSED_IMAGE_CUDA_MAJOR, compressed::cudart_headers and CUDART_RUNTIME_BINARIES,
# and may switch COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS off (cpu variant).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/setup_cuda.cmake)

# Nvcomp, this is our CUDA accelerated gpu compression/decompression library
include(${CMAKE_CURRENT_LIST_DIR}/cmake/fetch_nvcomp.cmake)
# Expose `copy_plugin_to_target` / `compressed_stage_gpu_runtime` to put the cuda filter
# plugins and runtime libraries next to a target.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/load_cuda_plugins.cmake)

#########################################################################################
# Third-party libraries - Utilities
#########################################################################################

# Add custom target for bs::thread_pool as it does not define a CMakeLists.txt. Includes the single header
add_library(compressed__bs_thread_pool INTERFACE)
target_include_directories(compressed__bs_thread_pool SYSTEM INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/thread-pool/include>
        $<INSTALL_INTERFACE:include>
)
add_library(compressed::bs_thread_pool ALIAS compressed__bs_thread_pool)

# JSON module for parsing/storing image metadata.
add_subdirectory(thirdparty/json)

# spdlog for logging.
set(SPDLOG_USE_STD_FORMAT ON)
add_subdirectory(thirdparty/spdlog)

# OpenImageIO, optional dependency for read/write.
find_package(OpenImageIO CONFIG QUIET)
if (OpenImageIO_FOUND)
    message(STATUS "Found OpenImageIO")
    set(COMPRESSED_IMAGE_HAVE_OIIO TRUE)
else ()
    message(WARNING "OpenImageIO not found, some features will not be available")
    set(COMPRESSED_IMAGE_HAVE_OIIO FALSE)
endif ()

#########################################################################################
# Projects
#########################################################################################
add_subdirectory(compressed_image)


if (COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS)
    foreach (_ci_plugin IN LISTS COMPRESSED_IMAGE_CUDA_FILTER_PLUGINS)
        add_subdirectory(plugins/${_ci_plugin})
        # plugins/common: the segment table every filter plugin shares (common/segments.cuh).
        target_include_directories(compressed_${_ci_plugin}_plugin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/plugins)
    endforeach ()
endif ()

if (COMPRESSED_IMAGE_BUILD_TESTS)
    add_library(doctest INTERFACE)
    target_include_directories(doctest SYSTEM INTERFACE thirdparty/doctest/doctest)

    add_subdirectory(test)
endif ()

if (COMPRESSED_IMAGE_BUILD_EXAMPLES)
    add_subdirectory(examples/read_from_file)
    add_subdirectory(examples/read_with_postprocess)
    add_subdirectory(examples/lazy_channels)
    add_subdirectory(examples/modifying_image)
    add_subdirectory(examples/gpu_compression)
endif ()

if (COMPRESSED_IMAGE_BUILD_BENCHMARKS)
    set(BENCHMARK_ENABLE_INSTALL OFF)
    set(BENCHMARK_INSTALL_DOCS OFF)
    set(BENCHMARK_ENABLE_TESTING OFF)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF)
    add_subdirectory(thirdparty/benchmark)
    add_subdirectory(benchmark)
endif ()

if (COMPRESSED_IMAGE_BUILD_DOCS)
    add_subdirectory(docs)
endif ()

if (COMPRESSED_IMAGE_BUILD_PYTHON)
    # Only include these dependencies if python bindings are to be built. Otherwise skip them.
    add_subdirectory(thirdparty/pybind11)
    add_subdirectory(thirdparty/pybind11_image_util)
    add_subdirectory(thirdparty/pybind11_json)
    add_subdirectory(python)
endif ()
