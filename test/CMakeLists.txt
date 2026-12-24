file(GLOB_RECURSE MY_SOURCES CONFIGURE_DEPENDS "src/*.cpp")

# Enable ctest
enable_testing()
add_executable(compressed_image_test ${MY_SOURCES} "main.cpp")

target_link_libraries(compressed_image_test PRIVATE compressed_image)
# Write a profile of the tests to results.json, see compressed/detail/scoped_timer.h. This has to be defined for all files.
target_compile_definitions(compressed_image_test PRIVATE _COMPRESSED_PROFILE=1)
target_link_libraries(compressed_image_test PRIVATE doctest)
# MSVC warns about std::getenv, which some tests read their settings with.
if (MSVC)
   target_compile_definitions(compressed_image_test PRIVATE _CRT_SECURE_NO_WARNINGS)
endif ()

include(CTest)
# The tests read images/ from the current directory, which is copied next to the executable.
add_test(NAME test_compressed_image COMMAND compressed_image_test
   WORKING_DIRECTORY $<TARGET_FILE_DIR:compressed_image_test>)

# Copy the images/ folder to the build dir to run the tests
add_custom_command(TARGET compressed_image_test POST_BUILD
   COMMAND ${CMAKE_COMMAND} -E copy_directory
   ${CMAKE_CURRENT_SOURCE_DIR}/images/ $<TARGET_FILE_DIR:compressed_image_test>/images)
add_custom_command(TARGET compressed_image_test POST_BUILD
   COMMAND ${CMAKE_COMMAND} -E echo
   "Finished copying test files to output directory $<TARGET_FILE_DIR:compressed_image_test>/images")

compressed_stage_gpu_runtime(compressed_image_test)

