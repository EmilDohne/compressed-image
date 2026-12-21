project(CompressedImage)

add_library(compressed_image INTERFACE)
target_include_directories(compressed_image INTERFACE
        include
)
target_link_libraries(compressed_image INTERFACE
        blosc2_static
        compressed::blosc2_include
        nlohmann_json
        compressed::cudart_headers
        compressed::nvcomp_headers
        spdlog::spdlog_header_only
        compressed::bs_thread_pool
)

# Which gpu variant this build is (cpu / cu12 / cu13), see cmake/setup_cuda.cmake. The
# cpu variant ships no gpu components, and cuda/gpu.h uses this to say so instead of
# reporting a missing library.
target_compile_definitions(compressed_image INTERFACE
        COMPRESSED_IMAGE_GPU_VARIANT="${COMPRESSED_IMAGE_GPU_VARIANT}"
)

# `enums.h` pulls in <OpenImageIO/half.h> and the library instantiates half<->float conversions, but
# the conversion tables (imath_half_to_float_table) live in Imath itself, so it has to be linked
# explicitly. The target is provided by OpenImageIO's config, which does find_dependency(Imath).
if (TARGET Imath::Imath)
    target_link_libraries(compressed_image INTERFACE Imath::Imath)
endif ()

# /bigobj: a translation unit using the library exceeds the default 2^16 sections in Debug (C1128).
if (MSVC)
    target_compile_options(compressed_image INTERFACE /utf-8 /MP /DNOMINMAX /bigobj)
endif ()

# Apple's libc++ only offers the parallel algorithms (std::execution::par) behind -fexperimental-library, for
# compiling and for linking libc++experimental.
if (CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    target_compile_options(compressed_image INTERFACE -fexperimental-library)
    target_link_options(compressed_image INTERFACE -fexperimental-library)
endif ()

# See the TBB lookup in the root CMakeLists.txt.
if (TARGET TBB::tbb)
    target_link_libraries(compressed_image INTERFACE TBB::tbb)
endif ()

# OpenImageIO is optional: without it the headers compile without read()/write().
if (COMPRESSED_IMAGE_HAVE_OIIO)
    target_link_libraries(compressed_image INTERFACE OpenImageIO::OpenImageIO)
    target_compile_definitions(compressed_image INTERFACE COMPRESSED_IMAGE_OIIO_AVAILABLE)
endif ()


# Crank up warning levels on both MSVC, Clang and GCC
if (COMPRESSED_IMAGE_EXTENDED_WARNINGS)
    if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(
                compressed_image
                INTERFACE
                -Wall
                -Werror
                -Wextra
        )
        # libc++'s libdispatch backend of the parallel algorithms makes clang's optimizer remark "loop not vectorized"
        # from inside the SDK headers; optimizer remarks ignore system-header suppression, so -Werror would fail on them.
        if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            target_compile_options(compressed_image INTERFACE -Wno-pass-failed)
        endif ()
    elseif (CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        target_compile_options(
                compressed_image
                INTERFACE
                /W4
                /WX
                /w44062
                /w44464
                /w45264
        )
    endif ()
endif ()

# Enable sanitizers unless on macOS (not supported) or Windows (github runners run out of memory). 
# These are for our CI runs only and should be ignored by users.
if (_COMPRESSED_IMAGE_SANITIZE_FLAGS AND NOT APPLE)
    if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(compressed_image INTERFACE -fsanitize=address,leak,undefined)
        target_link_options(compressed_image INTERFACE -fsanitize=address,leak,undefined)
    endif ()
endif ()