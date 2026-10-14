if(USE_HIP)
  # The binding needs a ROCm PyTorch; the codec libraries and gtests do not.
  find_package(Torch QUIET)
  if(NOT Torch_FOUND)
    message(STATUS "PyTorch not found; skipping the dietgpu PyTorch binding")
    return()
  endif()
  # Torch's LoadHIP.cmake shadows the cached CMAKE_HIP_ARCHITECTURES with its
  # PYTORCH_ROCM_ARCH list; drop the shadow so dietgpu keeps the configured
  # arch. DietGpu.cpp calls the HIP runtime through the compat header, so it is
  # compiled as HIP like the host .cpp files in dietgpu/utils. ATen needs C++20.
  unset(CMAKE_HIP_ARCHITECTURES)
  set_source_files_properties(DietGpu.cpp PROPERTIES LANGUAGE HIP)
  set(CMAKE_HIP_STANDARD 20)
  add_compile_definitions(USE_ROCM=1)
else()
  find_package(Torch REQUIRED)
endif()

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

if(USE_HIP)
  # torch.ops.load_library dlopens with RTLD_LOCAL, so the torch symbols must be
  # linked in rather than resolved from the process.
  target_link_libraries(dietgpu PRIVATE ${TORCH_LIBRARIES})
endif()
