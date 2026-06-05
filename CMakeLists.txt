# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the MIT-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.10 FATAL_ERROR)

# USE_HIP selects the ROCm/HIP build. The NVIDIA/CUDA path below is unchanged.
option(USE_HIP "Build for AMD ROCm/HIP instead of NVIDIA CUDA" OFF)

if(USE_HIP)
    project(dietgpu LANGUAGES CXX VERSION 1.0)
    # hipCUB/rocPRIM require C++17 (they #error on older standards). The codec
    # itself is C++14; the HIP build just needs the newer standard.
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_C_STANDARD 11)

    enable_language(HIP)

    # Target arch list. A single arch (gfx90a) or several (gfx90a;gfx1100) are
    # both supported: the device wavefront width resolves per-arch at compile
    # time via the __GFX*__ guards in DeviceDefs.cuh, and host code queries the
    # runtime device warpSize. A follower platform passes its own
    # -DCMAKE_HIP_ARCHITECTURES with no source edit.
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
        set(CMAKE_HIP_ARCHITECTURES "gfx90a" CACHE STRING "HIP target arch" FORCE)
    endif()
    message(STATUS "dietgpu HIP arch=${CMAKE_HIP_ARCHITECTURES}")

    # On Windows, shared libraries do not export symbols by default (unlike Linux).
    # Set this so all public symbols are exported from the codec DLLs without
    # requiring explicit __declspec(dllexport) annotations throughout the source.
    if(WIN32)
        set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
    endif()

    add_compile_definitions(USE_HIP=1)

    # Forwarding shims for <cuda.h>/<cuda_runtime.h>/<cuda_profiler_api.h> and
    # the <cub/...> include paths, so source include lines are untouched.
    set(DIETGPU_HIP_COMPAT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/hip_compat)
    include_directories(BEFORE ${DIETGPU_HIP_COMPAT_DIR})

    # Force-include the compat header on every HIP TU so the cuda* aliases and
    # the cub->hipcub namespace alias precede each file's own includes.
    add_compile_options(
        $<$<COMPILE_LANGUAGE:HIP>:-include${CMAKE_CURRENT_SOURCE_DIR}/dietgpu/utils/cuda_to_hip.h>)

    # Retag .cu sources as HIP and stamp HIP_ARCHITECTURES, so the per-directory
    # CMakeLists (which add .cu to add_library/add_executable) need no edits.
    function(_dietgpu_tag_hip _name)
        get_target_property(_alias ${_name} ALIASED_TARGET)
        if(_alias)
            return()
        endif()
        get_target_property(_t ${_name} TYPE)
        if(_t STREQUAL "INTERFACE_LIBRARY")
            return()
        endif()
        get_target_property(_srcs ${_name} SOURCES)
        foreach(_s ${_srcs})
            if(_s MATCHES "\\.cu$")
                set_source_files_properties(${_s} PROPERTIES LANGUAGE HIP)
            endif()
        endforeach()
        set_target_properties(${_name} PROPERTIES
            HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
    endfunction()

    macro(add_library _name)
        _add_library(${_name} ${ARGN})
        if(TARGET ${_name})
            _dietgpu_tag_hip(${_name})
        endif()
    endmacro()

    macro(add_executable _name)
        _add_executable(${_name} ${ARGN})
        if(TARGET ${_name})
            _dietgpu_tag_hip(${_name})
        endif()
    endmacro()
else()
    project(dietgpu LANGUAGES CUDA CXX VERSION 1.0)
    set(CMAKE_CXX_STANDARD 14)
    set(CMAKE_C_STANDARD 11)

    include(CheckLanguage)
    check_language(CUDA)

    if(NOT DEFINED CMAKE_CUDA_STANDARD)
        set(CMAKE_CUDA_STANDARD 14)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    endif()

    find_package(CUDA REQUIRED)

    if(${CMAKE_VERSION} VERSION_LESS_EQUAL "3.13.4")
        cuda_select_nvcc_arch_flags(ARCH_FLAGS "Auto")
        message("ARCH_FLAGS = ${ARCH_FLAGS}")
        string(REPLACE "-gencode;" "--generate-code=" ARCH_FLAGS "${ARCH_FLAGS}")
        string(APPEND CMAKE_CUDA_FLAGS "${ARCH_FLAGS}")
    else()
        include(FindCUDA/select_compute_arch)
        CUDA_DETECT_INSTALLED_GPUS(INSTALLED_GPU_CCS_1)
        string(STRIP "${INSTALLED_GPU_CCS_1}" INSTALLED_GPU_CCS_2)
        string(REPLACE " " ";" INSTALLED_GPU_CCS_3 "${INSTALLED_GPU_CCS_2}")
        string(REPLACE "." "" CUDA_ARCH_LIST "${INSTALLED_GPU_CCS_3}")
        set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH_LIST})
        set_property(GLOBAL PROPERTY CUDA_ARCHITECTURES "${CUDA_ARCH_LIST}")
    endif()
endif()

# Set default build type.
if(NOT CMAKE_BUILD_TYPE)
  message(STATUS "Setting build type to 'RelWithDebInfo' as none was specified.")
  set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING
    "Choose the type of build, options are: Debug Release RelWithDebInfo MinSizeRel."
    FORCE
  )
endif()

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_subdirectory(third_party/glog)
add_subdirectory(third_party/googletest)

add_subdirectory(dietgpu)
add_subdirectory(dietgpu/utils)
add_subdirectory(dietgpu/ans)
add_subdirectory(dietgpu/float)
