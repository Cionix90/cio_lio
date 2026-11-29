// Copyright (c) 2026 Jacopo Cioni.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
// on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
// the specific language governing permissions and limitations under the License.

#pragma once
#include <Eigen/Core>
#include <cstdint>

namespace cio_lio::map {

/**
 * Floor division: floor(a / n) for a positive divisor n. Needed because nested voxel grids of the
 * same origin (a fine grid of size `s` and a coarse grid of size `s * n` for positive integer n)
 * satisfy floor(x / (s*n)) == floor_div(floor(x / s), n) for any real x -- but only if the inner
 * division actually rounds toward -infinity. C++'s built-in `/` and `%` truncate toward zero for
 * negative operands (e.g. -1 / 3 == 0 in C++, not the floor()'d -1), which silently breaks that
 * identity for negative voxel indices (routine in LiDAR odometry, since the sensor origin sits
 * inside the point cloud/map, not at a corner). Computed in int64_t so that negating `a` cannot
 * overflow even at a == INT32_MIN -- not a realistic voxel index at any sane
 * max_range/voxel_size ratio, but cheap insurance given the values here come from bias-shifted
 * signed coordinates elsewhere in this codebase (see scan_voxel_key_packing.hpp/voxel_key_packing.hpp).
 */
inline int32_t floor_div(int32_t a, int32_t n) noexcept {
  const int64_t a64 = a;
  const int64_t n64 = n;
  return static_cast<int32_t>(a64 >= 0 ? (a64 / n64) : -((-a64 + n64 - 1) / n64));
}

/** Per-axis floor_div(), for deriving a coarse voxel index from a fine one along all three axes. */
inline Eigen::Vector3i floor_div(const Eigen::Vector3i& fine_index, int n) noexcept {
  return {floor_div(fine_index.x(), n), floor_div(fine_index.y(), n), floor_div(fine_index.z(), n)};
}

} // namespace cio_lio::map
