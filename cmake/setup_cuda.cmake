# Selects which gpu variant is built, where the CUDA runtime headers come from and which GPU architectures the device code
# targets.
#
# The library, the python extension and the tests only need the CUDA runtime headers, which are downloaded if there is no
# toolkit. They do not link against CUDA as cudart, nvcomp and the filter plugins are all loaded at runtime (see
# compressed/cuda/hooks/proc_util.h). Only the filter plugins need nvcc.
#
# Options:
#   COMPRESSED_IMAGE_GPU_VARIANT   AUTO (default), cpu, cu12 or cu13
#                                  cpu needs no toolkit and ships no gpu components. The gpu codecs fall back to the cpu at
#                                  runtime. The others need a toolkit of that CUDA version and ship its cudart, the matching
#                                  nvcomp and the filter plugins. They run with any nvidia driver that supports it.
#                                  AUTO picks the version of the installed toolkit, or cpu if there is none.
#   CMAKE_CUDA_ARCHITECTURES       The GPU architectures to compile device code for, e.g. "75;86;120" or "all-major". The
#                                  default "native" detects the local GPU, so this has to be set on a machine without one.
#
# Provides to the rest of the build:
#   COMPRESSED_IMAGE_GPU_VARIANT   The resolved variant, which is also passed to the library as a compile definition.
#   COMPRESSED_IMAGE_CUDA_MAJOR    The CUDA version the host code is compiled against.
#   compressed::cudart_headers     The CUDA runtime headers.
#   CUDART_RUNTIME_BINARIES        The cudart library to ship next to the binaries, empty for the cpu variant.
#   CMAKE_CUDA_ARCHITECTURES       As above, always set.

# ##############################################################################
# Locate a toolkit, if there is one
# ##############################################################################
find_package(CUDAToolkit QUIET)

if (CUDAToolkit_FOUND)
   message(STATUS
      "compressed-image: found CUDA Toolkit ${CUDAToolkit_VERSION} "
      "(nvcc: ${CUDAToolkit_NVCC_EXECUTABLE})")
endif ()

# ##############################################################################
# Resolve the variant
# ##############################################################################
set(COMPRESSED_IMAGE_GPU_VARIANT "AUTO" CACHE STRING
   "GPU variant to build: AUTO, cpu, cu12 or cu13. See cmake/setup_cuda.cmake.")
set_property(CACHE COMPRESSED_IMAGE_GPU_VARIANT PROPERTY STRINGS AUTO cpu cu12 cu13)

set(_ci_supported_majors 12 13)

if (COMPRESSED_IMAGE_GPU_VARIANT STREQUAL "AUTO")
   if (CUDAToolkit_FOUND AND CUDAToolkit_VERSION_MAJOR IN_LIST _ci_supported_majors)
      set(_ci_variant "cu${CUDAToolkit_VERSION_MAJOR}")
   else ()
      set(_ci_variant "cpu")
      if (CUDAToolkit_FOUND)
         message(WARNING
            "compressed-image: CUDA Toolkit ${CUDAToolkit_VERSION} is not a supported major "
            "(12 or 13), building the cpu-only variant.")
      else ()
         message(STATUS "compressed-image: no CUDA Toolkit found, building the cpu-only variant.")
      endif ()
   endif ()
else ()
   set(_ci_variant "${COMPRESSED_IMAGE_GPU_VARIANT}")
endif ()

if (NOT _ci_variant MATCHES "^(cpu|cu12|cu13)$")
   message(FATAL_ERROR
      "compressed-image: unsupported COMPRESSED_IMAGE_GPU_VARIANT='${_ci_variant}' "
      "(expected AUTO, cpu, cu12 or cu13).")
endif ()

# This hides the cache entry, so the rest of the build never sees AUTO.
set(COMPRESSED_IMAGE_GPU_VARIANT "${_ci_variant}")
message(STATUS "compressed-image: gpu variant = ${COMPRESSED_IMAGE_GPU_VARIANT}")

# ##############################################################################
# Headers and the cudart runtime binary
# ##############################################################################
set(CUDART_RUNTIME_BINARIES "")

if (COMPRESSED_IMAGE_GPU_VARIANT STREQUAL "cpu")
   if (COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS)
      message(STATUS "compressed-image: not building the CUDA filter kernels for the cpu variant.")
      set(COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS OFF)
   endif ()

   # The host code still needs the runtime headers. Use those of an installed toolkit or download them otherwise.
   if (CUDAToolkit_FOUND AND CUDAToolkit_VERSION_MAJOR IN_LIST _ci_supported_majors)
      set(COMPRESSED_IMAGE_CUDA_MAJOR "${CUDAToolkit_VERSION_MAJOR}")
      set(_ci_cudart_include_dirs "${CUDAToolkit_INCLUDE_DIRS}")
   else ()
      include(${CMAKE_CURRENT_LIST_DIR}/fetch_cudart.cmake)
      set(COMPRESSED_IMAGE_CUDA_MAJOR "${CUDART_FETCHED_MAJOR}")
      set(_ci_cudart_include_dirs "${CUDART_FETCHED_INCLUDE_DIRS}")
   endif ()
else ()
   string(REGEX REPLACE "^cu" "" COMPRESSED_IMAGE_CUDA_MAJOR "${COMPRESSED_IMAGE_GPU_VARIANT}")

   if (NOT CUDAToolkit_FOUND)
      message(FATAL_ERROR
         "compressed-image: COMPRESSED_IMAGE_GPU_VARIANT=${COMPRESSED_IMAGE_GPU_VARIANT} needs a "
         "CUDA ${COMPRESSED_IMAGE_CUDA_MAJOR} toolkit (nvcc) and none was found. Install one, "
         "point CUDAToolkit_ROOT at it, or build the cpu variant.")
   endif ()
   if (NOT CUDAToolkit_VERSION_MAJOR STREQUAL COMPRESSED_IMAGE_CUDA_MAJOR)
      message(FATAL_ERROR
         "compressed-image: COMPRESSED_IMAGE_GPU_VARIANT=${COMPRESSED_IMAGE_GPU_VARIANT} but the "
         "CUDA Toolkit found is ${CUDAToolkit_VERSION}. The variant, the headers, the shipped "
         "cudart and nvcomp all have to agree on the major, so point CUDAToolkit_ROOT at a "
         "CUDA ${COMPRESSED_IMAGE_CUDA_MAJOR} install.")
   endif ()

   set(_ci_cudart_include_dirs "${CUDAToolkit_INCLUDE_DIRS}")

   # The cudart library to ship next to our binaries. cuda_hook.h loads the one with the CUDA version it was compiled against.
   # This is not cached so switching to another toolkit works.
   unset(_ci_cudart_dll CACHE)
   if (WIN32)
      # CUDA 13 moved the runtime dlls into bin/x64, CUDA 12 has them directly in bin.
      find_file(_ci_cudart_dll "cudart64_${COMPRESSED_IMAGE_CUDA_MAJOR}.dll"
         PATHS "${CUDAToolkit_BIN_DIR}" "${CUDAToolkit_BIN_DIR}/x64"
         NO_DEFAULT_PATH)
   else ()
      find_file(_ci_cudart_dll "libcudart.so.${COMPRESSED_IMAGE_CUDA_MAJOR}"
         PATHS "${CUDAToolkit_LIBRARY_DIR}"
         NO_DEFAULT_PATH)
   endif ()
   if (NOT _ci_cudart_dll)
      message(FATAL_ERROR
         "compressed-image: could not find the cudart shared library of CUDA Toolkit "
         "${CUDAToolkit_VERSION} (looked under ${CUDAToolkit_BIN_DIR} / ${CUDAToolkit_LIBRARY_DIR}).")
   endif ()
   # Resolve symlinks, as these would be stored as another copy in a wheel.
   get_filename_component(_ci_cudart_dll "${_ci_cudart_dll}" REALPATH)
   set(CUDART_RUNTIME_BINARIES "${_ci_cudart_dll}")
   message(STATUS "compressed-image: shipping cudart from ${_ci_cudart_dll}")
endif ()

add_library(compressed_cudart_headers INTERFACE)
target_include_directories(compressed_cudart_headers SYSTEM INTERFACE ${_ci_cudart_include_dirs})
add_library(compressed::cudart_headers ALIAS compressed_cudart_headers)

# The name to install the cudart library as. On linux the file may be called libcudart.so.13.3.29 while cuda_hook.h loads
# libcudart.so.13.
if (CUDART_RUNTIME_BINARIES)
   if (WIN32)
      set(CUDART_RUNTIME_INSTALL_NAME "cudart64_${COMPRESSED_IMAGE_CUDA_MAJOR}.dll")
   else ()
      set(CUDART_RUNTIME_INSTALL_NAME "libcudart.so.${COMPRESSED_IMAGE_CUDA_MAJOR}")
   endif ()
endif ()

# ##############################################################################
# GPU architecture selection (device code only, i.e. the filter plugins)
# ##############################################################################
if (COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS)
   # Reset a malformed value in the CMake cache.
   if (DEFINED CMAKE_CUDA_ARCHITECTURES AND CMAKE_CUDA_ARCHITECTURES MATCHES "CACHE|STRING")
      message(WARNING
         "Resetting malformed CMAKE_CUDA_ARCHITECTURES='${CMAKE_CUDA_ARCHITECTURES}' back to 'native'.")
      unset(CMAKE_CUDA_ARCHITECTURES CACHE)
   endif ()

   # Default to the GPU of this machine.
   if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
      set(CMAKE_CUDA_ARCHITECTURES "native")
   endif ()

   # 'native' requires CMake >= 3.24, use an explicit list for older versions.
   if (CMAKE_CUDA_ARCHITECTURES STREQUAL "native" AND CMAKE_VERSION VERSION_LESS 3.24)
      set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
      # Blackwell (sm_120) needs CUDA 12.8.
      if (NOT CUDAToolkit_VERSION VERSION_LESS 12.8)
         list(APPEND CMAKE_CUDA_ARCHITECTURES 120)
      endif ()
      message(WARNING
         "CMAKE_CUDA_ARCHITECTURES=native needs CMake >= 3.24 (have ${CMAKE_VERSION}), "
         "falling back to '${CMAKE_CUDA_ARCHITECTURES}'. Pass -DCMAKE_CUDA_ARCHITECTURES=... to override.")
   endif ()

   # The cub version of CUDA 12 does not compile for sm_100 and above on Windows, so leave these out. Blackwell compiles the
   # code for sm_90 when it is loaded instead. The wheels can only pass "all-major" as SKBUILD_CMAKE_DEFINE does not support
   # lists.
   if (WIN32 AND CUDAToolkit_VERSION VERSION_LESS 13 AND CMAKE_CUDA_ARCHITECTURES STREQUAL "all-major")
      set(CMAKE_CUDA_ARCHITECTURES "50-real;60-real;70-real;80-real;90")
   endif ()

   # "all-major" does not include sm_75 (Turing), which is the oldest architecture CUDA 13 supports.
   if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13 AND CMAKE_CUDA_ARCHITECTURES STREQUAL "all-major")
      set(CMAKE_CUDA_ARCHITECTURES "75-real;80-real;90-real;100-real;110-real;120")
   endif ()

   message(STATUS "compressed-image: CUDA architectures = ${CMAKE_CUDA_ARCHITECTURES}")
endif ()

# ##############################################################################
# Where the runtime pieces (cudart, nvcomp, the filter plugins) get installed
# ##############################################################################
# These have to be next to the library that loads them. In a python wheel this is the directory of the extension.
include(GNUInstallDirs)
if (SKBUILD)
   set(COMPRESSED_IMAGE_RUNTIME_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}")
elseif (WIN32)
   set(COMPRESSED_IMAGE_RUNTIME_INSTALL_DIR "${CMAKE_INSTALL_BINDIR}")
else ()
   set(COMPRESSED_IMAGE_RUNTIME_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}")
endif ()

if (CUDART_RUNTIME_BINARIES)
   install(FILES ${CUDART_RUNTIME_BINARIES}
      DESTINATION ${COMPRESSED_IMAGE_RUNTIME_INSTALL_DIR}
      RENAME ${CUDART_RUNTIME_INSTALL_NAME})
endif ()
