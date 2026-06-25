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

namespace dietgpu {

// Device-side wavefront width. This is the number of independent rANS
// lane-states a warp/block processes per pass: the input is striped across
// lanes by kWarpSize and one rANS state per lane is serialized into the
// archive (see ANSWarpState / ANSCoalescedHeader in GpuANSUtils.cuh).
//
// On HIP the device width is a per-arch compile-time constant: the __GFX*__
// macros are defined ONLY in the device compile pass and are constexpr-usable,
// so a single fat binary built for gfx90a;gfx1100 resolves kWarpSize to 64 on
// the wave64 arch and 32 on the wave32 arch. There is no
// __AMDGCN_WAVEFRONT_SIZE__ macro in ROCm 7.2; the __GFX*__ guards are the
// supported per-arch compile-time selector. CUDA is always 32.
//
// kWarpSize must NOT be consumed by HOST code: __GFX*__ is undefined in the
// host pass (so this would always read 32 on the host) and a multi-arch build
// has no single host-side warp width anyway. The host queries the runtime
// device warpSize instead (hipGetDeviceProperties().warpSize); see
// GpuANSEncode.cuh. The serialized archive geometry is pinned to a fixed
// 64-lane layout (ANSWarpState) so sizeof()/offsets are arch-independent.
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX8__) || defined(__GFX9__)
constexpr int kWarpSize = 64;
#else
constexpr int kWarpSize = 32;
#endif
#else
constexpr int kWarpSize = 32;
#endif

} // namespace dietgpu
