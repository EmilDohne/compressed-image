file(GLOB_RECURSE MY_SOURCES CONFIGURE_DEPENDS "src/*.cpp")

# Enable ctest
enable_testing()
add_executable(compressed_image_test ${MY_SOURCES} "main.cpp")

if (MSVC)
   target_compile_options(compressed_image_test PRIVATE /MP /utf-8 /bigobj)
endif ()
target_link_libraries(compressed_image_test PRIVATE compressed_image)
# Profiling (a chrome://tracing results.json next to the tests) on in every test translation unit alike: a per-file
# define would give the library's inline functions different definitions in different files.
target_compile_definitions(compressed_image_test PRIVATE _COMPRESSED_PROFILE=1)
target_link_libraries(compressed_image_test PRIVATE doctest)

include(CTest)
# The tests read images/ from the current directory, which is copied next to the executable (a per-config folder
# under multi-config generators).
add_test(NAME test_compressed_image COMMAND compressed_image_test
   WORKING_DIRECTORY $<TARGET_FILE_DIR:compressed_image_test>)

# Copy the images/ folder to the build dir to run the tests
add_custom_command(TARGET compressed_image_test POST_BUILD
   COMMAND ${CMAKE_COMMAND} -E copy_directory
   ${CMAKE_CURRENT_SOURCE_DIR}/images/ $<TARGET_FILE_DIR:compressed_image_test>/images)
add_custom_command(TARGET compressed_image_test POST_BUILD
   COMMAND ${CMAKE_COMMAND} -E echo
   "Finished copying test files to output directory $<TARGET_FILE_DIR:compressed_image_test>/images")

# The filter plugins, nvcomp and cudart (whichever this variant has) next to the executable.
compressed_stage_gpu_runtime(compressed_image_test)

