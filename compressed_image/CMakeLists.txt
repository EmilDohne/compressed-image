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

# The gpu variant of this build (cpu, cu12 or cu13), see cmake/setup_cuda.cmake.
target_compile_definitions(compressed_image INTERFACE
        COMPRESSED_IMAGE_GPU_VARIANT="${COMPRESSED_IMAGE_GPU_VARIANT}"
)

# Converting between half and float needs Imath, which OpenImageIO's config finds.
if (TARGET Imath::Imath)
    target_link_libraries(compressed_image INTERFACE Imath::Imath)
endif ()

# The default section limit of MSVC is too low for debug builds of the library, hence /bigobj.
if (MSVC)
    target_compile_options(compressed_image INTERFACE /utf-8 /MP /DNOMINMAX /bigobj)
endif ()

# The parallel algorithms (std::execution::par) of Apple's libc++ need -fexperimental-library.
if (CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    target_compile_options(compressed_image INTERFACE -fexperimental-library)
    target_link_options(compressed_image INTERFACE -fexperimental-library)
endif ()

if (TARGET TBB::tbb)
    target_link_libraries(compressed_image INTERFACE TBB::tbb)
endif ()

# OpenImageIO is optional. Without it there are no functions for reading and writing files.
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
        # Clang reports loops it could not vectorize even for system headers.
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