# This is largely adopted by the following tutorial: https://devblogs.microsoft.com/cppblog/clear-functional-c-documentation-with-sphinx-breathe-doxygen-cmake/

find_package(Doxygen REQUIRED)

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

# Sphinx imports the bindings for the python reference, which only works with the python version they were built for.
# Therefore prefer the sphinx of that python over the one on the PATH, and rebuild the documentation with the bindings.
set(SPHINX_BINDINGS "")
set(SPHINX_PYTHON_RESULT 1)
if (TARGET compressed_image_py)
    set(SPHINX_BINDINGS compressed_image_py)
    # The same python that pybind11 found.
    find_package(Python COMPONENTS Interpreter REQUIRED)
    execute_process(
            COMMAND ${Python_EXECUTABLE} -c "import sphinx, breathe, furo, sphinx_inline_tabs, numpydoc"
            RESULT_VARIABLE SPHINX_PYTHON_RESULT
            OUTPUT_QUIET
            ERROR_QUIET)
endif ()

if (SPHINX_PYTHON_RESULT EQUAL 0)
    set(SPHINX_COMMAND ${Python_EXECUTABLE} -m sphinx)
else ()
    find_package(Sphinx REQUIRED)
    set(SPHINX_COMMAND ${SPHINX_EXECUTABLE})
    if (TARGET compressed_image_py)
        message(WARNING "Sphinx is not installed for the python the bindings are built with, using ${SPHINX_EXECUTABLE}. "
                        "If that is another python version, the python reference will be empty. To install it run:\n"
                        "${Python_EXECUTABLE} -m pip install sphinx breathe furo sphinx-inline-tabs numpydoc")
    endif ()
endif ()
message(STATUS "Building the documentation with ${SPHINX_COMMAND}")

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
# - The python bindings have been rebuilt

add_custom_command(OUTPUT ${SPHINX_INDEX_FILE}
        # Make conf.py use the bindings of this build directory (see python/dev_path.py)
        COMMAND ${CMAKE_COMMAND} -E env "COMPRESSED_IMAGE_BUILD_DIR=${CMAKE_BINARY_DIR}"
        ${SPHINX_COMMAND} -b html ${SPHINX_WARNING_FLAGS}
        # Tell Breathe where to find the Doxygen output
        -Dbreathe_projects.CompressedImage=${DOXYGEN_OUTPUT_DIR}
        ${SPHINX_SOURCE} ${SPHINX_BUILD}
        DEPENDS
        ${RST_FILES}
        ${SPHINX_STATIC_FILES}
        ${DOXYGEN_INDEX_FILE}
        ${SPHINX_BINDINGS}
        MAIN_DEPENDENCY ${SPHINX_SOURCE}/conf.py
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        COMMENT "Generating documentation with Sphinx"
        VERBATIM)

add_custom_target(compressed_image_sphinx ALL DEPENDS ${SPHINX_INDEX_FILE})