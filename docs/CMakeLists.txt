# This is largely adopted by the following tutorial: https://devblogs.microsoft.com/cppblog/clear-functional-c-documentation-with-sphinx-breathe-doxygen-cmake/

find_package(Doxygen REQUIRED)
find_package(Sphinx REQUIRED)

#########################################################################################
# Find the public headers
#########################################################################################
file(GLOB_RECURSE COMPRESSED_IMAGE_PUBLIC_HEADERS CONFIGURE_DEPENDS
        ${PROJECT_SOURCE_DIR}/compressed_image/include/*.h
        ${PROJECT_SOURCE_DIR}/compressed_image/include/*.hpp)

set(DOXYGEN_INPUT_DIR ${PROJECT_SOURCE_DIR}/compressed_image)
set(DOXYGEN_OUTPUT_DIR ${CMAKE_BINARY_DIR}/docs)
set(DOXYGEN_INDEX_FILE ${DOXYGEN_OUTPUT_DIR}/index.xml)
set(DOXYFILE_IN ${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile.in)
set(DOXYFILE_OUT ${CMAKE_BINARY_DIR}/Doxyfile)

#########################################################################################
# Replace any variables inside @@ with current.
#########################################################################################
configure_file(${DOXYFILE_IN} ${DOXYFILE_OUT} @ONLY)

file(MAKE_DIRECTORY ${DOXYGEN_OUTPUT_DIR})
# Only regenerate Doxygen when the Doxyfile or public headers change
add_custom_command(OUTPUT ${DOXYGEN_INDEX_FILE}
        DEPENDS ${COMPRESSED_IMAGE_PUBLIC_HEADERS} ${DOXYFILE_IN}
        COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYFILE_OUT}
        MAIN_DEPENDENCY ${DOXYFILE_OUT}
        COMMENT "Generating docs"
        VERBATIM)

add_custom_target(compressed_image_doxygen ALL DEPENDS ${DOXYGEN_INDEX_FILE})


#########################################################################################
# Generate Sphinx data
#########################################################################################
option(COMPRESSED_IMAGE_DOCS_WARNINGS_AS_ERRORS
        "Treat sphinx warnings as errors. Requires the python bindings to be importable." OFF)
if (COMPRESSED_IMAGE_DOCS_WARNINGS_AS_ERRORS)
    set(SPHINX_WARNING_FLAGS -W --keep-going)
else ()
    set(SPHINX_WARNING_FLAGS "")
endif ()

set(SPHINX_SOURCE ${CMAKE_CURRENT_SOURCE_DIR})
set(SPHINX_BUILD ${CMAKE_CURRENT_BINARY_DIR}/docs/sphinx)
set(SPHINX_INDEX_FILE ${SPHINX_BUILD}/index.html)

# Find all .rst files in the source directory and its subdirectories
file(GLOB_RECURSE RST_FILES CONFIGURE_DEPENDS ${SPHINX_SOURCE}/*.rst)
file(GLOB_RECURSE SPHINX_STATIC_FILES CONFIGURE_DEPENDS ${SPHINX_SOURCE}/_static/* ${SPHINX_SOURCE}/images/*)

# Only regenerate Sphinx when:
# - Doxygen has rerun
# - Our doc *.rst files or images have been updated
# - The Sphinx config has been updated

add_custom_command(OUTPUT ${SPHINX_INDEX_FILE}
        COMMAND ${SPHINX_EXECUTABLE} -b html ${SPHINX_WARNING_FLAGS}
        # Tell Breathe where to find the Doxygen output
        -Dbreathe_projects.CompressedImage=${DOXYGEN_OUTPUT_DIR}
        ${SPHINX_SOURCE} ${SPHINX_BUILD}
        DEPENDS
        ${RST_FILES}
        ${SPHINX_STATIC_FILES}
        ${DOXYGEN_INDEX_FILE}
        MAIN_DEPENDENCY ${SPHINX_SOURCE}/conf.py
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        COMMENT "Generating documentation with Sphinx"
        VERBATIM)

add_custom_target(compressed_image_sphinx ALL DEPENDS ${SPHINX_INDEX_FILE})