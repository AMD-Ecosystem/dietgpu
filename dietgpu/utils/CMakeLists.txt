add_library(dietgpu_utils SHARED
  DeviceUtils.cpp
  StackDeviceMemory.cpp
)

target_include_directories(dietgpu_utils PUBLIC
 $<BUILD_INTERFACE:${dietgpu_SOURCE_DIR}>
 "${CUDA_INCLUDE_DIRS}"
)

if(USE_HIP)
  find_package(hip REQUIRED)
  # These .cpp files include <hip/hip_runtime_api.h> via the compat header, so
  # they must be compiled by hipcc (LANGUAGE HIP) and linked against hip::host.
  set_source_files_properties(DeviceUtils.cpp StackDeviceMemory.cpp
    PROPERTIES LANGUAGE HIP)
  target_link_libraries(dietgpu_utils PUBLIC hip::host glog::glog)
else()
  target_link_libraries(dietgpu_utils PUBLIC ${CUDA_LIBRARIES} glog::glog)
endif()
target_compile_options(dietgpu_utils PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
  --generate-line-info
  #--device-debug
>)

get_property(GLOBAL_CUDA_ARCHITECTURES GLOBAL PROPERTY CUDA_ARCHITECTURES)
set_target_properties(dietgpu_utils PROPERTIES
  CUDA_ARCHITECTURES "${GLOBAL_CUDA_ARCHITECTURES}"
)
