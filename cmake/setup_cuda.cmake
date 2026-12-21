# setup_cuda.cmake
# ------------------------------------------------------------------------------
# Centralised, configurable CUDA handling: which gpu *variant* is being built, where
# the CUDA runtime headers come from, and which GPU architectures device code targets.
#
# The build has two very different CUDA needs:
#
#   1. The host code (the library, the python extension, tests) only ever needs the
#      CUDA runtime *headers*. Nothing links against CUDA - cudart, nvcomp and the filter
#      plugins are all opened at runtime by name (see compressed/cuda/hooks/proc_util.h).
#   2. The filter plugins (plugins/*) are real device code and need nvcc.
#
# Keeping the two apart is what lets the cpu-only variant build on a machine (or a CI
# runner, or macOS) with no toolkit at all: the headers are fetched from nvidia's
# redistributables instead.
#
# User-facing cache options:
#   COMPRESSED_IMAGE_GPU_VARIANT   AUTO (default) | cpu | cu12 | cu13
#                                  What gets built and shipped:
#                                    cpu  - no toolkit needed, no gpu components shipped;
#                                           gpu codecs fall back to the cpu at runtime.
#                                    cuNN - requires a CUDA NN toolkit (nvcc). Ships that
#                                           toolkit's cudart, the matching nvcomp and the
#                                           filter plugins. Runs anywhere with an nvidia
#                                           driver new enough for CUDA NN.
#                                  AUTO picks cu<major> of an installed toolkit, else cpu.
#   CMAKE_CUDA_ARCHITECTURES       GPU architectures to compile device code for (the standard
#                                  CMake knob). Defaults to "native" (detect the local GPU);
#                                  accepts e.g. "75;86;120" or "all-major". On a machine
#                                  without a GPU (CI), pass an explicit list.
#
# Provides to the rest of the build:
#   COMPRESSED_IMAGE_GPU_VARIANT   Resolved variant (cpu / cu12 / cu13), also baked into the
#                                  library as a compile definition.
#   COMPRESSED_IMAGE_CUDA_MAJOR    CUDA major the host code compiles against (selects the
#                                  nvcomp redistributable as well).
#   compressed::cudart_headers     INTERFACE target carrying the CUDA runtime include dir.
#   CUDART_RUNTIME_BINARIES        The cudart shared library to ship next to the binaries
#                                  (empty for the cpu variant).
#   CMAKE_CUDA_ARCHITECTURES       Defaulted so every CUDA target inherits it consistently.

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
            "(12 or 13); building the cpu-only variant.")
      else ()
         message(STATUS "compressed-image: no CUDA Toolkit found; building the cpu-only variant.")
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

# Normal (non-cache) variable shadowing the cache entry so the rest of the build sees the
# resolved value rather than "AUTO".
set(COMPRESSED_IMAGE_GPU_VARIANT "${_ci_variant}")
message(STATUS "compressed-image: gpu variant = ${COMPRESSED_IMAGE_GPU_VARIANT}")

# ##############################################################################
# Headers and the cudart runtime binary
# ##############################################################################
set(CUDART_RUNTIME_BINARIES "")

if (COMPRESSED_IMAGE_GPU_VARIANT STREQUAL "cpu")
   # No gpu components are shipped, so the filter kernels have nothing to attach to.
   if (COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS)
      message(STATUS "compressed-image: cpu variant - not building the CUDA filter kernels.")
      set(COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS OFF)
   endif ()

   # The host code still needs to *compile* against the runtime headers. Prefer an
   # installed toolkit's (keeps a developer's build consistent with what they have);
   # otherwise fetch them from the redistributables. Either way the nvcomp headers follow
   # the same major.
   if (CUDAToolkit_FOUND AND CUDAToolkit_VERSION_MAJOR IN_LIST _ci_supported_majors)
      set(COMPRESSED_IMAGE_CUDA_MAJOR "${CUDAToolkit_VERSION_MAJOR}")
      set(_ci_cudart_include_dirs "${CUDAToolkit_INCLUDE_DIRS}")
   else ()
      # The toolkit-less header set is pinned in fetch_cudart.cmake; it is CUDA 13.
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

   # The cudart shared library shipped next to our binaries. cuda_hook.h opens it by the
   # name carrying the major it was compiled against (cudart64_13.dll / libcudart.so.13),
   # so that is the file we take from the toolkit. Taking it from the toolkit rather than
   # a separate download keeps headers and runtime the same build.
   # Re-searched on every configure (rather than cached) so switching toolkits is picked up.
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
   # Install/copy the real file, never a symlink: a symlink inside a wheel gets
   # materialised as a full copy.
   get_filename_component(_ci_cudart_dll "${_ci_cudart_dll}" REALPATH)
   set(CUDART_RUNTIME_BINARIES "${_ci_cudart_dll}")
   message(STATUS "compressed-image: shipping cudart from ${_ci_cudart_dll}")
endif ()

add_library(compressed_cudart_headers INTERFACE)
target_include_directories(compressed_cudart_headers SYSTEM INTERFACE ${_ci_cudart_include_dirs})
add_library(compressed::cudart_headers ALIAS compressed_cudart_headers)

# The name the runtime library is installed/staged under. On linux the toolkit's file may
# be the fully versioned libcudart.so.13.3.29; the loader (and cuda_hook.h) look for the
# soname, so that is the name it ships as.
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
   # Default to 'native' so device code matches the GPU in the build machine. This is
   # what prevents "works on the old card, illegal memory access on the new one".
   # Override with the standard CMake knob, e.g. -DCMAKE_CUDA_ARCHITECTURES="75;86;120"
   # or "all-major"; on a machine without a GPU (CI) pass an explicit list.

   # Self-heal a value corrupted by an earlier bug in this file (a multi-argument
   # docstring leaked into the value, giving "native;CACHE;STRING;..."). Without this
   # the bad value sticks in the CMake cache across reconfigures.
   if (DEFINED CMAKE_CUDA_ARCHITECTURES AND CMAKE_CUDA_ARCHITECTURES MATCHES "CACHE|STRING")
      message(WARNING
         "Resetting malformed CMAKE_CUDA_ARCHITECTURES='${CMAKE_CUDA_ARCHITECTURES}' back to 'native'.")
      unset(CMAKE_CUDA_ARCHITECTURES CACHE)
   endif ()

   # Respect an explicit user value; otherwise default to native so every CUDA target
   # (the filter plugins) inherits one consistent architecture list.
   if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
      set(CMAKE_CUDA_ARCHITECTURES "native")
   endif ()

   # 'native' requires CMake >= 3.24 - fall back to an explicit, reasonably broad list on
   # older CMake so configuration still succeeds.
   if (CMAKE_CUDA_ARCHITECTURES STREQUAL "native" AND CMAKE_VERSION VERSION_LESS 3.24)
      set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
      # Blackwell (sm_120) exists from CUDA 12.8 onwards.
      if (NOT CUDAToolkit_VERSION VERSION_LESS 12.8)
         list(APPEND CMAKE_CUDA_ARCHITECTURES 120)
      endif ()
      message(WARNING
         "CMAKE_CUDA_ARCHITECTURES=native needs CMake >= 3.24 (have ${CMAKE_VERSION}); "
         "falling back to '${CMAKE_CUDA_ARCHITECTURES}'. Pass -DCMAKE_CUDA_ARCHITECTURES=... to override.")
   endif ()

   # CUDA 12's CCCL hands long2 fields to inline PTX as 64-bit ("l") operands, and long is 32 bits on Windows, so
   # every kernel that includes cub fails to compile for sm_100+ (CUDA 13 uses longlong2). Leave those out: Blackwell
   # JITs the sm_90 PTX. A literal list, because the wheels can only pass "all-major" (no semicolons in
   # SKBUILD_CMAKE_DEFINE).
   # ponytail: no Blackwell SASS in cu12 windows builds; a CCCL >= 3.0 ahead of the toolkit's headers would restore it.
   if (WIN32 AND CUDAToolkit_VERSION VERSION_LESS 13 AND CMAKE_CUDA_ARCHITECTURES STREQUAL "all-major")
      set(CMAKE_CUDA_ARCHITECTURES "50-real;60-real;70-real;80-real;90")
   endif ()

   # "all-major" keeps only the x0 architectures, and CUDA 13 dropped sm_70: nothing would run on Turing (sm_75,
   # still supported by CUDA 13 and nvcomp). Spell out the list with 75 added.
   if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13 AND CMAKE_CUDA_ARCHITECTURES STREQUAL "all-major")
      set(CMAKE_CUDA_ARCHITECTURES "75-real;80-real;90-real;100-real;110-real;120")
   endif ()

   message(STATUS "compressed-image: CUDA architectures = ${CMAKE_CUDA_ARCHITECTURES}")
endif ()

# ##############################################################################
# Where the runtime pieces (cudart, nvcomp, the filter plugins) get installed
# ##############################################################################
# They are all opened by bare name from inside our binaries, so they have to sit where the
# loader looks: for the python wheel that is the directory holding the extension itself
# (registered via os.add_dll_directory on windows, $ORIGIN RUNPATH on linux), which is
# CMAKE_INSTALL_LIBDIR. A plain install keeps the conventional bin/ (windows) and lib/.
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
