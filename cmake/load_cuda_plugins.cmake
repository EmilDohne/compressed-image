# Add a CUDA plugin as the shared library compressed_<NAME>_plugin, which is loaded at runtime by that name (see
# compressed/cuda/plugins/plugin.h).
#
# SOURCES default to <NAME>/<NAME>_kernels.cu relative to the calling directory, which has to be plugins/.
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

   # The headers of CUDA 13 need the conforming preprocessor of MSVC.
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

   # The import library is not installed as nothing links against the plugin.
   install(TARGETS ${_target}
      LIBRARY DESTINATION ${COMPRESSED_IMAGE_RUNTIME_INSTALL_DIR}
      RUNTIME DESTINATION ${COMPRESSED_IMAGE_RUNTIME_INSTALL_DIR}
      ARCHIVE DESTINATION ${COMPRESSED_IMAGE_RUNTIME_INSTALL_DIR} EXCLUDE_FROM_ALL)

   set_property(GLOBAL APPEND PROPERTY COMPRESSED_IMAGE_CUDA_PLUGINS ${NAME})
endfunction()


# Copy a filter plugin next to a target. This does nothing if the plugin is not built.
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

# Copy the filter plugins, nvcomp and cudart next to a target, so it can load them when run from the build directory. This
# does nothing for the cpu variant.
function(compressed_stage_gpu_runtime EXECUTABLE_TARGET)
   # Libraries next to an executable are not found by default on linux.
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
