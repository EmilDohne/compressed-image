# Downloads the nvcomp headers and the library that is loaded at runtime.
#
# Provides to the rest of the build:
#   compressed::nvcomp_headers     The nvcomp headers.
#   NVCOMP_RUNTIME_BINARIES        The nvcomp library to ship next to the binaries, empty for the cpu variant.

include(FetchContent)

# ##############################################################################
# Download nvcomp for the CUDA version selected in setup_cuda.cmake
# ##############################################################################

if (NOT DEFINED COMPRESSED_IMAGE_CUDA_MAJOR)
   message(FATAL_ERROR "fetch_nvcomp.cmake: include setup_cuda.cmake first (COMPRESSED_IMAGE_CUDA_MAJOR unset).")
endif ()

# The hashes are from NVIDIA's nvcomp redist JSON.
if (COMPRESSED_IMAGE_CUDA_MAJOR STREQUAL "12")
   set(_nvcomp_pinned_version "5.2.0.10")
   set(_nvcomp_sha_windows "531670d2fea73d3d499b9ea71c56381ef6a619226510d95f7e8ed588234257e1")
   set(_nvcomp_sha_linux   "3412fb302b3319e64fbbbc5b3cfc17148c872c0b939bf439aee82b328d758d09")
elseif (COMPRESSED_IMAGE_CUDA_MAJOR STREQUAL "13")
   set(_nvcomp_pinned_version "5.2.0.10")
   set(_nvcomp_sha_windows "af0a430a2d94981fc60ea13cce9ebe0cc3d814028fce783ea41b5a90716016d4")
   set(_nvcomp_sha_linux   "2dd6c184c79fa5402c9b63a274e778d4b52e8d736ee927da81f07c1f8bed12ff")
else ()
   message(FATAL_ERROR
      "fetch_nvcomp.cmake: no nvcomp mapping for CUDA major '${COMPRESSED_IMAGE_CUDA_MAJOR}' "
      "(expected 12 or 13).")
endif ()

set(COMPRESSED_IMAGE_NVCOMP_VERSION "AUTO" CACHE STRING
   "nvcomp redistributable version to fetch. 'AUTO' picks a version matching the CUDA major.")

if (COMPRESSED_IMAGE_NVCOMP_VERSION STREQUAL "AUTO")
   set(_nvcomp_version "${_nvcomp_pinned_version}")
else ()
   set(_nvcomp_version "${COMPRESSED_IMAGE_NVCOMP_VERSION}")
endif ()

set(_nvcomp_base "https://developer.download.nvidia.com/compute/nvcomp/redist/nvcomp")

# There is no nvcomp for macOS, but the headers are the same as those for linux.
if (WIN32)
   set(_nvcomp_platform "windows-x86_64")
   set(_nvcomp_ext "zip")
   set(NVCOMP_SHA256 "${_nvcomp_sha_windows}")
else ()
   set(_nvcomp_platform "linux-x86_64")
   set(_nvcomp_ext "tar.xz")
   set(NVCOMP_SHA256 "${_nvcomp_sha_linux}")
endif ()

set(NVCOMP_URL
   "${_nvcomp_base}/${_nvcomp_platform}/nvcomp-${_nvcomp_platform}-${_nvcomp_version}_cuda${COMPRESSED_IMAGE_CUDA_MAJOR}-archive.${_nvcomp_ext}")

# The hashes are only known for the pinned version.
if (NOT _nvcomp_version STREQUAL _nvcomp_pinned_version)
   message(WARNING
      "COMPRESSED_IMAGE_NVCOMP_VERSION=${_nvcomp_version} differs from the pinned "
      "${_nvcomp_pinned_version} for CUDA ${COMPRESSED_IMAGE_CUDA_MAJOR}, downloading nvcomp "
      "without a SHA256 integrity check.")
   set(NVCOMP_SHA256 "")
endif ()

message(STATUS "compressed-image: fetching nvcomp from ${NVCOMP_URL}")

if (NVCOMP_SHA256)
   FetchContent_Declare(_nvcomp_src URL ${NVCOMP_URL} URL_HASH SHA256=${NVCOMP_SHA256})
else ()
   FetchContent_Declare(_nvcomp_src URL ${NVCOMP_URL})
endif ()
FetchContent_MakeAvailable(_nvcomp_src)
set(NVCOMP_ROOT ${_nvcomp_src_SOURCE_DIR})

# ##############################################################################
# Locate the library to ship
# ##############################################################################
# On linux this is a symlink to libnvcomp.so.5.2.0.10, which would be stored as another copy in a wheel. Install that file
# under the name nvcomp_hook.h loads instead.
set(NVCOMP_RUNTIME_BINARIES "")
set(NVCOMP_RUNTIME_INSTALL_NAME "")
if (NOT COMPRESSED_IMAGE_GPU_VARIANT STREQUAL "cpu")
   if (WIN32)
      set(_nvcomp_lib "${NVCOMP_ROOT}/bin/nvcomp64_5.dll")
      set(NVCOMP_RUNTIME_INSTALL_NAME "nvcomp64_5.dll")
   else ()
      set(_nvcomp_lib "${NVCOMP_ROOT}/lib/libnvcomp.so.5")
      set(NVCOMP_RUNTIME_INSTALL_NAME "libnvcomp.so.5")
   endif ()
   if (NOT EXISTS "${_nvcomp_lib}")
      message(FATAL_ERROR "fetch_nvcomp.cmake: expected ${_nvcomp_lib} in the nvcomp archive.")
   endif ()
   get_filename_component(_nvcomp_lib "${_nvcomp_lib}" REALPATH)
   set(NVCOMP_RUNTIME_BINARIES "${_nvcomp_lib}")
endif ()

# ##############################################################################
# Set up the header target
# ##############################################################################

add_library(compressed_nvcomp_headers INTERFACE)

target_include_directories(compressed_nvcomp_headers INTERFACE
   $<BUILD_INTERFACE:${NVCOMP_ROOT}/include>
   $<INSTALL_INTERFACE:include>
)

add_library(compressed::nvcomp_headers ALIAS compressed_nvcomp_headers)

# ##############################################################################
# Install rules
# ##############################################################################

if (NVCOMP_RUNTIME_BINARIES)
   # The python wheel does not need the headers.
   if (NOT SKBUILD)
      install(DIRECTORY ${NVCOMP_ROOT}/include/ DESTINATION include)
   endif ()
   install(FILES ${NVCOMP_RUNTIME_BINARIES}
      DESTINATION ${COMPRESSED_IMAGE_RUNTIME_INSTALL_DIR}
      RENAME ${NVCOMP_RUNTIME_INSTALL_NAME})
endif ()