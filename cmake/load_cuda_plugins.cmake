set(COMPRESSED_IMAGE_CUDA_FILTER_PLUGINS bytedelta delta xordelta shuffle fmap zigzag signmag bitshuffle med hilbert planepack f2h quant gather reduce cross)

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

   foreach (_plugin IN LISTS COMPRESSED_IMAGE_CUDA_FILTER_PLUGINS)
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
