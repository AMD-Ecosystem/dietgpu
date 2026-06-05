# The PyTorch tensor binding (DietGpu.cpp) is the only target needing Torch.
# It is deferred on the ROCm/HIP build: the codec libraries and the gtest
# round-trip suite (the GPU correctness gate) do not depend on it. Build it
# later against a ROCm PyTorch; DietGpu.cpp has no .cu and just calls the
# already-HIP device libraries.
if(NOT USE_HIP)

find_package(Torch REQUIRED)

add_library(dietgpu SHARED
  DietGpu.cpp
)
add_dependencies(dietgpu
  gpu_float_compress
)
target_link_libraries(dietgpu PRIVATE
  gpu_float_compress
  glog::glog
)
target_include_directories(dietgpu PRIVATE
  $<BUILD_INTERFACE:${dietgpu_SOURCE_DIR}>
  "${TORCH_INCLUDE_DIRS}"
)

endif() # NOT USE_HIP
