// Modifications Copyright (c) 2026 Jacopo Cioni, licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0). SPDX-License-Identifier: Apache-2.0 AND MIT
// The original code, received through RKO-LIO (https://github.com/PRBonn/rko_lio), is under its own license:
//
// MIT License
//
// Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill
// Stachniss.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include <Eigen/Core>
#include <cmath>
#include <sophus/se3.hpp>
#include <cstdint>
#include <utility>
#include "cio_lio_map/util.hpp"

namespace cio_lio::map {

  struct VoxelClosest {
  Eigen::Vector3d point;
  double sq_dist = std::numeric_limits<double>::infinity();
};

/** Which representative point to keep per voxel once points are grouped by voxel key. Shared by
 *  every downsampler in this package (this hash-map based one, DecoupledScanIndexer) so a
 *  caller's choice of strategy is consistent regardless of which concrete downsampler
 *  config.use_decoupled_downsampling selects. */
enum class ReduceStrategy {
  /** Keep the point closest to the voxel's geometric center. Requires computing a squared
   *  distance for every point in the voxel. Only meaningful in the frame the distance is computed
   *  in -- since deskewing always happens after downsampling (Task 41), that's the *raw,
   *  still-skewed* scan frame, so "closest to center" there is closest to center of the skewed
   *  points, not of where those points would actually be after deskewing; see Task 32's follow-up
   *  investigation. */
  ClosestToCenter,
  /** Keep whichever point is encountered first in the input's own order for that voxel -- cheaper
   *  (skips the distance computation entirely) and, unlike ClosestToCenter, doesn't rely on
   *  distances computed in a frame that may not be the one that matters. The reduction ratio (how
   *  many voxels survive) is identical either way; only which point represents each voxel
   *  differs. */
  FirstWins,
};

/// Voxelize point cloud keeping the original coordinates.
std::vector<Eigen::Vector3d> voxel_down_sample(const std::vector<Eigen::Vector3d>& frame, const double voxel_size,
                                               ReduceStrategy strategy = ReduceStrategy::ClosestToCenter);

/// Voxelize point cloud keeping the original coordinates, also carrying through the timestamp of
/// whichever raw point was kept as each voxel's representative (Task 30, Option 1: lets
/// downsampling run before deskewing while still giving deskew a timestamp per surviving point).
std::pair<Vector3dVector, TimestampVector> voxel_down_sample(const Vector3dVector& frame,
                                                              const TimestampVector& timestamps,
                                                              const double voxel_size,
                                                              ReduceStrategy strategy = ReduceStrategy::ClosestToCenter);

inline Eigen::Vector3i point_to_voxel(const Eigen::Vector3d& point, const double inv_voxel_size) {
  return {static_cast<int>(std::floor(point.x() * inv_voxel_size)),
          static_cast<int>(std::floor(point.y() * inv_voxel_size)),
          static_cast<int>(std::floor(point.z() * inv_voxel_size))};
}
// function to compute the center of a voxel given its index and the voxel size
inline Eigen::Vector3d voxel_center(const Eigen::Vector3i& voxel, const double voxel_size) {
  return (voxel.cast<double>().array() + 0.5) * voxel_size;
}

struct VoxelHash {
  std::size_t operator()(const Eigen::Vector3i& voxel) const {
    const auto vec =voxel.cast<uint32_t>();
    return ((vec[0] * 73856093) ^ (vec[1] * 19349669 )^ (vec[2] * 83492791));
  }
};
} // namespace cio_lio::map
