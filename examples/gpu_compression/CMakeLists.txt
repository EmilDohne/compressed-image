add_executable(gpu_compression main.cpp)
target_link_libraries(gpu_compression PRIVATE compressed_image)

# nvcomp, cudart and the filter plugins next to the executable (nothing is linked against CUDA).
compressed_stage_gpu_runtime(gpu_compression)
