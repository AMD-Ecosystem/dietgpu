/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 *
 * ROCm/HIP port author: Jeff Daily <jeff.daily@amd.com>
 */

#pragma once

#include <cuda.h>
#include "dietgpu/utils/DeviceDefs.cuh"

namespace dietgpu {

#if defined(__HIP_PLATFORM_AMD__) || defined(USE_HIP)

// On wave64 (gfx90a) the warp lane mask is 64 bits; HIP's __ballot returns
// unsigned long long and HIP's __ballot_sync/__shfl_*_sync static_assert that
// the membermask is 8 bytes, so the CUDA 0xffffffff literal will not even
// compile. We use the maskless HIP warp builtins and 64-bit lane masks
// throughout. On wave32 (RDNA) the same builtins/masks are correct because
// kWarpSize == 32 and lanes 32-63 are inactive.
using WarpVoteT = unsigned long long;
using LaneMaskT = unsigned long long;

// Bitfield extract: bits [pos, pos+len) of val, zero-extended.
__device__ __forceinline__ unsigned int
getBitfield(uint8_t val, int pos, int len) {
  return (((unsigned int)val) >> pos) & ((1u << len) - 1u);
}

__device__ __forceinline__ unsigned int
getBitfield(uint16_t val, int pos, int len) {
  return (((unsigned int)val) >> pos) & ((1u << len) - 1u);
}

__device__ __forceinline__ unsigned int
getBitfield(unsigned int val, int pos, int len) {
  return (val >> pos) & ((1u << len) - 1u);
}

__device__ __forceinline__ uint64_t
getBitfield(uint64_t val, int pos, int len) {
  return (val >> pos) & ((uint64_t(1) << len) - uint64_t(1));
}

// Insert len bits of toInsert at position pos into val.
__device__ __forceinline__ unsigned int
setBitfield(unsigned int val, unsigned int toInsert, int pos, int len) {
  unsigned int mask = ((1u << len) - 1u) << pos;
  return (val & ~mask) | ((toInsert << pos) & mask);
}

// PTX shf.l.clamp.b32 with the same source for hi and lo is a 32-bit rotate
// left by (shift & 31). shf clamps shift to 32, but rotateLeft is only ever
// called with shift == 1 here.
__device__ __forceinline__ uint32_t rotateLeft(uint32_t v, uint32_t shift) {
  shift &= 31;
  return shift == 0 ? v : ((v << shift) | (v >> (32 - shift)));
}

// PTX shf.r.clamp.b32 with the same source for hi and lo is a 32-bit rotate
// right by (shift & 31).
__device__ __forceinline__ uint32_t rotateRight(uint32_t v, uint32_t shift) {
  shift &= 31;
  return shift == 0 ? v : ((v >> shift) | (v << (32 - shift)));
}

// shf.r.clamp.b32 dst, lo, hi, shift -> funnel shift of {hi:lo} right by
// clamp(shift, 32), taking the low 32 bits of ((hi << 32 | lo) >> shift).
__device__ __forceinline__ uint32_t
funnelShiftRight(uint32_t lo, uint32_t hi, uint32_t shift) {
  uint32_t s = shift > 32 ? 32 : shift;
  uint64_t wide = ((uint64_t)hi << 32) | (uint64_t)lo;
  return (uint32_t)(wide >> s);
}

__device__ __forceinline__ int getLaneId() {
  return __lane_id();
}

__device__ __forceinline__ LaneMaskT getLaneMaskLt() {
  return (LaneMaskT(1) << getLaneId()) - LaneMaskT(1);
}

__device__ __forceinline__ LaneMaskT getLaneMaskLe() {
  int laneId = getLaneId();
  return (LaneMaskT(2) << laneId) - LaneMaskT(1);
}

__device__ __forceinline__ LaneMaskT getLaneMaskGt() {
  int laneId = getLaneId();
  return ~((LaneMaskT(2) << laneId) - LaneMaskT(1));
}

__device__ __forceinline__ LaneMaskT getLaneMaskGe() {
  return ~((LaneMaskT(1) << getLaneId()) - LaneMaskT(1));
}

__device__ __forceinline__ WarpVoteT warpBallot(bool pred) {
  return __ballot(pred);
}

__device__ __forceinline__ int warpPopc(WarpVoteT v) {
  return __popcll(v);
}

template <typename T>
__device__ __forceinline__ T warpShflIdx(T val, int srcLane) {
  return __shfl(val, srcLane, kWarpSize);
}

template <typename T>
__device__ inline T warpReduceAllMin(T val) {
#pragma unroll
  for (int mask = kWarpSize / 2; mask > 0; mask >>= 1) {
    val = min(val, __shfl_xor(val, mask, kWarpSize));
  }
  return val;
}

template <typename T, int Width = kWarpSize>
__device__ inline T warpReduceAllMax(T val) {
#pragma unroll
  for (int mask = Width / 2; mask > 0; mask >>= 1) {
    val = max(val, __shfl_xor(val, mask, kWarpSize));
  }
  return val;
}

template <typename T, int Width = kWarpSize>
__device__ inline T warpReduceAllSum(T val) {
#pragma unroll
  for (int mask = Width / 2; mask > 0; mask >>= 1) {
    val += __shfl_xor(val, mask, kWarpSize);
  }
  return val;
}

#else // NVIDIA

using WarpVoteT = unsigned int;
using LaneMaskT = unsigned int;

__device__ __forceinline__ unsigned int
getBitfield(uint8_t val, int pos, int len) {
  unsigned int ret;
  asm("bfe.u32 %0, %1, %2, %3;"
      : "=r"(ret)
      : "r"((uint32_t)val), "r"(pos), "r"(len));
  return ret;
}

__device__ __forceinline__ unsigned int
getBitfield(uint16_t val, int pos, int len) {
  unsigned int ret;
  asm("bfe.u32 %0, %1, %2, %3;"
      : "=r"(ret)
      : "r"((uint32_t)val), "r"(pos), "r"(len));
  return ret;
}

__device__ __forceinline__ unsigned int
getBitfield(unsigned int val, int pos, int len) {
  unsigned int ret;
  asm("bfe.u32 %0, %1, %2, %3;" : "=r"(ret) : "r"(val), "r"(pos), "r"(len));
  return ret;
}

__device__ __forceinline__ uint64_t
getBitfield(uint64_t val, int pos, int len) {
  uint64_t ret;
  asm("bfe.u64 %0, %1, %2, %3;" : "=l"(ret) : "l"(val), "r"(pos), "r"(len));
  return ret;
}

__device__ __forceinline__ unsigned int
setBitfield(unsigned int val, unsigned int toInsert, int pos, int len) {
  unsigned int ret;
  asm("bfi.b32 %0, %1, %2, %3, %4;"
      : "=r"(ret)
      : "r"(toInsert), "r"(val), "r"(pos), "r"(len));
  return ret;
}

__device__ __forceinline__ uint32_t rotateLeft(uint32_t v, uint32_t shift) {
  uint32_t out;
  asm("shf.l.clamp.b32 %0, %1, %2, %3;"
      : "=r"(out)
      : "r"(v), "r"(v), "r"(shift));
  return out;
}

__device__ __forceinline__ uint32_t rotateRight(uint32_t v, uint32_t shift) {
  uint32_t out;
  asm("shf.r.clamp.b32 %0, %1, %2, %3;"
      : "=r"(out)
      : "r"(v), "r"(v), "r"(shift));
  return out;
}

__device__ __forceinline__ uint32_t
funnelShiftRight(uint32_t lo, uint32_t hi, uint32_t shift) {
  uint32_t out;
  asm("shf.r.clamp.b32 %0, %1, %2, %3;"
      : "=r"(out)
      : "r"(lo), "r"(hi), "r"(shift));
  return out;
}

__device__ __forceinline__ int getLaneId() {
  int laneId;
  asm("mov.u32 %0, %%laneid;" : "=r"(laneId));
  return laneId;
}

__device__ __forceinline__ LaneMaskT getLaneMaskLt() {
  unsigned mask;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(mask));
  return mask;
}

__device__ __forceinline__ LaneMaskT getLaneMaskLe() {
  unsigned mask;
  asm("mov.u32 %0, %%lanemask_le;" : "=r"(mask));
  return mask;
}

__device__ __forceinline__ LaneMaskT getLaneMaskGt() {
  unsigned mask;
  asm("mov.u32 %0, %%lanemask_gt;" : "=r"(mask));
  return mask;
}

__device__ __forceinline__ LaneMaskT getLaneMaskGe() {
  unsigned mask;
  asm("mov.u32 %0, %%lanemask_ge;" : "=r"(mask));
  return mask;
}

__device__ __forceinline__ WarpVoteT warpBallot(bool pred) {
  return __ballot_sync(0xffffffff, pred);
}

__device__ __forceinline__ int warpPopc(WarpVoteT v) {
  return __popc(v);
}

template <typename T>
__device__ __forceinline__ T warpShflIdx(T val, int srcLane) {
  return __shfl_sync(0xffffffff, val, srcLane, kWarpSize);
}

template <typename T>
__device__ inline T warpReduceAllMin(T val) {
#if __CUDA_ARCH__ >= 800
  return __reduce_min_sync(0xffffffff, val);
#else
#pragma unroll
  for (int mask = kWarpSize / 2; mask > 0; mask >>= 1) {
    val = min(val, __shfl_xor_sync(0xffffffff, val, mask, kWarpSize));
  }
  return val;
#endif
}

template <typename T, int Width = kWarpSize>
__device__ inline T warpReduceAllMax(T val) {
#if __CUDA_ARCH__ >= 800
  return __reduce_max_sync(0xffffffff, val);
#else
#pragma unroll
  for (int mask = Width / 2; mask > 0; mask >>= 1) {
    val = max(val, __shfl_xor_sync(0xffffffff, val, mask, kWarpSize));
  }
  return val;
#endif
}

template <typename T, int Width = kWarpSize>
__device__ inline T warpReduceAllSum(T val) {
#if __CUDA_ARCH__ >= 800
  return __reduce_add_sync(0xffffffff, val);
#else
#pragma unroll
  for (int mask = Width / 2; mask > 0; mask >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, mask, kWarpSize);
  }
  return val;
#endif
}

#endif

} // namespace dietgpu
