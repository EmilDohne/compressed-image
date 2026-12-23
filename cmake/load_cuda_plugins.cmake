# One CUDA plugin: the shared library compressed_<NAME>_plugin, which the library dlopens by that name
# (compressed/cuda/plugins/plugin.h). SOURCES default to <NAME>/<NAME>_kernels.cu, relative to the calling directory
# (plugins/). That directory is on the include path for plugins/common, the headers of the library are for
# compressed/cuda/plugins/abi.h. Called from plugins/CMakeLists.txt only.
function(compressed_add_cuda_plugin NAME)
   cmake_parse_arguments(PARSE_ARGV 1 ARG "" "" "SOURCES")
   if (NOT ARG_SOURCES)
      set(ARG_SOURCES ${NAME}/${NAME}_kernels.cu)
   endif ()
   set(_target compressed_${NAME}_plugin)
   add_library(${_target} SHARED ${ARG_SOURCES})

   target_compile_features(${_target} PRIVATE cxx_std_20)
   set_target_properties(${_target} PROPERTIES
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON
      POSITION_INDEPENDENT_CODE ON
   )
   target_include_directories(${_target} PRIVATE
      ${CUDAToolkit_INCLUDE_DIRS}
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../compressed_image/include
   )

   # /Zc:preprocessor is required: from CUDA 13 on, CCCL is pulled into every .cu translation
   # unit and refuses to compile under MSVC's traditional preprocessor.
   if (MSVC)
      target_compile_options(${_target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/MP,/Zc:preprocessor>)
   else ()
      target_compile_options(${_target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fPIC>)
   endif ()

   if (COMPRESSED_IMAGE_EXTENDED_WARNINGS)
      if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
         target_compile_options(${_target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
      elseif (CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
         target_compile_options(${_target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>)
      endif ()
   endif ()

   target_link_libraries(${_target} PRIVATE CUDA::cudart)

   # Shipped next to whatever opens it (the python extension in a wheel), see
   # COMPRESSED_IMAGE_RUNTIME_INSTALL_DIR in cmake/setup_cuda.cmake. The windows import
   # library is deliberately not installed: the plugin is only ever dlopen'd.
   install(TARGETS ${_target}
      LIBRARY DESTINATION ${COMPRESSED_IMAGE_RUNTIME_INSTALL_DIR}
      RUNTIME DESTINATION ${COMPRESSED_IMAGE_RUNTIME_INSTALL_DIR}
      ARCHIVE DESTINATION ${COMPRESSED_IMAGE_RUNTIME_INSTALL_DIR} EXCLUDE_FROM_ALL)

   set_property(GLOBAL APPEND PROPERTY COMPRESSED_IMAGE_CUDA_PLUGINS ${NAME})
endfunction()


# Copy a single filter plugin next to an executable/module target. A no-op if the plugin
# target does not exist (cpu variant, or the kernels switched off).
function(copy_plugin_to_target EXECUTABLE_TARGET PLUGIN_TARGET)
   if (NOT TARGET ${PLUGIN_TARGET})
      return()
   endif ()
   add_dependencies(${EXECUTABLE_TARGET} ${PLUGIN_TARGET})
   add_custom_command(
      TARGET ${EXECUTABLE_TARGET} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
      $<TARGET_FILE:${PLUGIN_TARGET}>
      $<TARGET_FILE_DIR:${EXECUTABLE_TARGET}>
      COMMENT "Copying ${PLUGIN_TARGET} next to ${EXECUTABLE_TARGET}..."
   )
endfunction()

# Stage everything the gpu path opens at runtime - the filter plugins, nvcomp and cudart -
# next to a target, so the build tree is runnable as-is. Mirrors what the install rules do
# for a wheel / `cmake --install`. Does nothing for the cpu variant beyond the (absent)
# plugins, so callers need no guard.
#
# nvcomp and cudart are copied under their soname (NVCOMP_RUNTIME_INSTALL_NAME /
# CUDART_RUNTIME_INSTALL_NAME) rather than the source file name: on linux the source is
# the fully versioned real file and the hooks open the soname.
function(compressed_stage_gpu_runtime EXECUTABLE_TARGET)
   # Everything is dlopen'd by bare name, and glibc does not search the executable's directory on its own.
   if (UNIX AND NOT APPLE)
      set_property(TARGET ${EXECUTABLE_TARGET} APPEND PROPERTY BUILD_RPATH "$ORIGIN")
   endif ()

   get_property(_plugins_added GLOBAL PROPERTY COMPRESSED_IMAGE_CUDA_PLUGINS_ADDED)
   if (COMPRESSED_IMAGE_BUILD_CUDA_FILTER_KERNELS AND NOT _plugins_added)
      message(FATAL_ERROR "compressed_stage_gpu_runtime(${EXECUTABLE_TARGET}) runs before add_subdirectory(plugins)")
   endif ()
   get_property(_plugins GLOBAL PROPERTY COMPRESSED_IMAGE_CUDA_PLUGINS)
   foreach (_plugin IN LISTS _plugins)
      copy_plugin_to_target(${EXECUTABLE_TARGET} compressed_${_plugin}_plugin)
   endforeach ()

   if (NVCOMP_RUNTIME_BINARIES)
      add_custom_command(
         TARGET ${EXECUTABLE_TARGET} POST_BUILD
         COMMAND ${CMAKE_COMMAND} -E copy_if_different
         ${NVCOMP_RUNTIME_BINARIES}
         $<TARGET_FILE_DIR:${EXECUTABLE_TARGET}>/${NVCOMP_RUNTIME_INSTALL_NAME}
         COMMENT "Syncing nvcomp next to ${EXECUTABLE_TARGET}..."
      )
   endif ()

   if (CUDART_RUNTIME_BINARIES)
      add_custom_command(
         TARGET ${EXECUTABLE_TARGET} POST_BUILD
         COMMAND ${CMAKE_COMMAND} -E copy_if_different
         ${CUDART_RUNTIME_BINARIES}
         $<TARGET_FILE_DIR:${EXECUTABLE_TARGET}>/${CUDART_RUNTIME_INSTALL_NAME}
         COMMENT "Syncing cudart next to ${EXECUTABLE_TARGET}..."
      )
   endif ()
endfunction()
