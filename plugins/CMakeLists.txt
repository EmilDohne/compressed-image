enable_language(CUDA)

# The CUDA plugins, which are loaded at runtime. New filters have to be added to compressed/cuda/plugins/filters.h as well.
compressed_add_cuda_plugin(bytedelta)
compressed_add_cuda_plugin(delta)
compressed_add_cuda_plugin(xordelta)
compressed_add_cuda_plugin(shuffle)
compressed_add_cuda_plugin(fmap)
compressed_add_cuda_plugin(zigzag)
compressed_add_cuda_plugin(signmag)
compressed_add_cuda_plugin(bitshuffle)
compressed_add_cuda_plugin(med)        # med and med2
compressed_add_cuda_plugin(hilbert)
compressed_add_cuda_plugin(planepack)
compressed_add_cuda_plugin(f2h)
compressed_add_cuda_plugin(quant)      # q255 and q65535
compressed_add_cuda_plugin(gather)     # batched device copies
compressed_add_cuda_plugin(reduce)     # 4x level downsampling
compressed_add_cuda_plugin(cross SOURCES cross/cross_kernels.cu cross/layers_kernels.cu)   # cross-channel and layers

set_property(GLOBAL PROPERTY COMPRESSED_IMAGE_CUDA_PLUGINS_ADDED TRUE)
