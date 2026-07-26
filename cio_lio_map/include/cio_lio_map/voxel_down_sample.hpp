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
/// Voxelize point cloud keeping the original coordinates
std::vector<Eigen::Vector3d> voxel_down_sample(const std::vector<Eigen::Vector3d>& frame, const double voxel_size);

/// Voxelize point cloud keeping the original coordinates, also carrying through the timestamp of
/// whichever raw point was kept as each voxel's closest-to-center representative (Task 30, Option 1:
/// lets downsampling run before deskewing while still giving deskew a timestamp per surviving point).
std::pair<Vector3dVector, TimestampVector> voxel_down_sample(const Vector3dVector& frame,
                                                              const TimestampVector& timestamps,
                                                              const double voxel_size);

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
