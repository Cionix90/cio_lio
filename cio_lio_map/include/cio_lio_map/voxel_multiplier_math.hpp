/*
 * MIT License
 *
 * Copyright (c) 2025 Jacopo Cioni.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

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
