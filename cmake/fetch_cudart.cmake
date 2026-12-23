# Downloads the CUDA runtime headers for a build without a CUDA toolkit. This is only included by setup_cuda.cmake.
#
# The headers are always those of CUDA 13, as some of them are only part of the large nvcc archive for CUDA 12.
#
# Provides to the rest of the build:
#   CUDART_FETCHED_MAJOR          The CUDA version of the headers.
#   CUDART_FETCHED_INCLUDE_DIRS   The include directories.

include(FetchContent)

set(CUDART_FETCHED_MAJOR 13)

# The versions and hashes are from https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.3.1.json
set(_cudart_version "13.3.29")
set(_cudart_sha_linux   "1e59c4888267d27ba1a9bd0f3669a6439db1334a96e754cd9013c7c73e18dc9d")
set(_cudart_sha_windows "1feb7dd266813ffe8dbc24e115183a5ac35a4795c8d34aca0df85ab616b64d9c")

set(_crt_version "13.3.73")
set(_crt_sha_linux   "1251aa9d668c607a103489cd2250773701e83a313e355578044622cf36713a9d")
set(_crt_sha_windows "9227ec7c80db10b7cb0d4ee71ed62ec7ae36e67890216413ab6f9afa35d577f0")

set(_cuda_redist_base "https://developer.download.nvidia.com/compute/cuda/redist")

# There is no CUDA for macOS, but the headers are the same as those for linux.
if (WIN32)
   set(_cuda_redist_platform "windows-x86_64")
   set(_cuda_redist_ext "zip")
   set(_cudart_sha "${_cudart_sha_windows}")
   set(_crt_sha "${_crt_sha_windows}")
else ()
   set(_cuda_redist_platform "linux-x86_64")
   set(_cuda_redist_ext "tar.xz")
   set(_cudart_sha "${_cudart_sha_linux}")
   set(_crt_sha "${_crt_sha_linux}")
endif ()

set(_cudart_url
   "${_cuda_redist_base}/cuda_cudart/${_cuda_redist_platform}/cuda_cudart-${_cuda_redist_platform}-${_cudart_version}-archive.${_cuda_redist_ext}")
set(_crt_url
   "${_cuda_redist_base}/cuda_crt/${_cuda_redist_platform}/cuda_crt-${_cuda_redist_platform}-${_crt_version}-archive.${_cuda_redist_ext}")

message(STATUS "compressed-image: no CUDA Toolkit found, fetching CUDA ${_cudart_version} runtime headers from ${_cudart_url}")

FetchContent_Declare(_cudart_headers_src URL ${_cudart_url} URL_HASH SHA256=${_cudart_sha})
FetchContent_Declare(_crt_headers_src URL ${_crt_url} URL_HASH SHA256=${_crt_sha})
FetchContent_MakeAvailable(_cudart_headers_src _crt_headers_src)

set(CUDART_FETCHED_INCLUDE_DIRS
   "${_cudart_headers_src_SOURCE_DIR}/include"
   "${_crt_headers_src_SOURCE_DIR}/include")
