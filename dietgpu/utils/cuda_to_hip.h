/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 *
 * ROCm/HIP port author: Jeff Daily <jeff.daily@amd.com>
 */

// Single CUDA-to-HIP compatibility shim for the ROCm/HIP build (USE_HIP).
// On NVIDIA this file is a no-op include of the CUDA runtime, so the CUDA
// build is unchanged. On HIP it includes the HIP runtime and
// aliases the cuda* runtime spellings this project actually uses to their
// hip* equivalents, so the source keeps its CUDA spelling everywhere except
// the genuinely warp-width-dependent device code (guarded separately).

#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(USE_HIP)

// cstring/cstdlib must precede hip_runtime.h (memcpy/abort visibility).
#include <cstdlib>
#include <cstring>

#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>

// hipCUB provides the cub:: collective surface this project uses
// (BlockScan/BlockReduce/BlockRadixSort). The preprocessor does not expand
// macros inside <...>, so the cub/ include paths are satisfied by the
// hip_compat/cub forwarding shims; this alias rewrites the cub:: namespace.
#include <hipcub/hipcub.hpp>
#define cub hipcub

// CUDA Thrust exec-check pragma wrapper; a no-op outside an nvcc thrust build.
#ifndef __thrust_exec_check_disable__
#define __thrust_exec_check_disable__
#endif

// Pin CUDA_VERSION to a modern value so version-guarded source takes the
// post-CUDA-10 branches that match HIP's API (e.g. hipPointerAttribute_t
// exposes .type, not the deprecated .memoryType).
#ifndef CUDA_VERSION
#define CUDA_VERSION 11030
#endif

// Runtime API: types
#define cudaError_t hipError_t
#define cudaError hipError
#define cudaSuccess hipSuccess
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorNoDevice hipErrorNoDevice
#define cudaStream_t hipStream_t
#define cudaEvent_t hipEvent_t
#define cudaDeviceProp hipDeviceProp_t
#define cudaPointerAttributes hipPointerAttribute_t
#define cudaMemoryTypeDevice hipMemoryTypeDevice
#define cudaMemoryTypeHost hipMemoryTypeHost
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaStreamDefault hipStreamDefault
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaEventDefault hipEventDefault
#define cudaEventDisableTiming hipEventDisableTiming

// Runtime API: functions
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemsetAsync hipMemsetAsync
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaPointerGetAttributes hipPointerGetAttributes
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventRecord hipEventRecord
#define cudaEventDestroy hipEventDestroy
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaGetLastError hipGetLastError
#define cudaGetErrorName hipGetErrorName
#define cudaGetErrorString hipGetErrorString
#define cudaProfilerStart hipProfilerStart
#define cudaProfilerStop hipProfilerStop
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor \
  hipOccupancyMaxActiveBlocksPerMultiprocessor

#else // NVIDIA

#include <cuda_runtime.h>

#endif
