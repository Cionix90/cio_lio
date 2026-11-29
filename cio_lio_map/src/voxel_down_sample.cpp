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

#include "cio_lio_map/voxel_down_sample.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <sophus/se3.hpp>
#include <unordered_map>
#include <vector>

namespace cio_lio::map {
// if you need even better runtime-performance, consider using Luca Lobefaro's version of one cycle downsampling here:
// https://github.com/PRBonn/kiss-icp/pull/347
// although it does lead to worse odometry performance in certain situations

std::vector<Eigen::Vector3d> voxel_down_sample(const std::vector<Eigen::Vector3d>& frame, const double voxel_size,
                                               const ReduceStrategy strategy) {
  const double inv_voxel_size = 1.0 / voxel_size;
  std::unordered_map<Eigen::Vector3i, VoxelClosest, VoxelHash> grid;
  grid.reserve(frame.size());
  if (strategy == ReduceStrategy::FirstWins) {
    std::for_each(frame.cbegin(), frame.cend(), [&](const auto& point) {
      const auto voxel = point_to_voxel(point, inv_voxel_size);
      // Task 38: forward constructor args instead of building a VoxelClosest temporary up front --
      // try_emplace only constructs the mapped value in-place if the key is new; passing an
      // already-built temporary defeats that for every point landing in an already-seen voxel (the
      // common case). VoxelClosest is a plain aggregate; C++20 parenthesized-init (P0960) makes this
      // forwarding form valid.
      grid.try_emplace(voxel, point, 0.0);
    });
  } else {
    std::for_each(frame.cbegin(), frame.cend(),
                  [&](const auto& point) {
                    const auto voxel = point_to_voxel(point, inv_voxel_size);
                    const double sq_dist = (point - voxel_center(voxel, voxel_size)).squaredNorm();
                    auto& entry = grid[voxel];
                    if (sq_dist < entry.sq_dist) {
                      entry = VoxelClosest{point, sq_dist};
                    }
                     });
  }
  std::vector<Eigen::Vector3d> frame_downsampled;
  frame_downsampled.reserve(grid.size());
  std::for_each(grid.cbegin(), grid.cend(),
                [&](const auto& voxel_and_point) { frame_downsampled.emplace_back(voxel_and_point.second.point); });
  return frame_downsampled;
}

std::pair<Vector3dVector, TimestampVector> voxel_down_sample(const Vector3dVector& frame,
                                                              const TimestampVector& timestamps,
                                                              const double voxel_size,
                                                              const ReduceStrategy strategy) {
  struct VoxelClosestWithTime {
    Eigen::Vector3d point;
    Nsec timestamp{0};
    double sq_dist = std::numeric_limits<double>::infinity();
  };
  const double inv_voxel_size = 1.0 / voxel_size;
  std::unordered_map<Eigen::Vector3i, VoxelClosestWithTime, VoxelHash> grid;
  grid.reserve(frame.size());
  if (strategy == ReduceStrategy::FirstWins) {
    for (size_t i = 0; i < frame.size(); ++i) {
      const auto voxel = point_to_voxel(frame[i], inv_voxel_size);
      // Task 38: same reasoning as the non-timestamp overload above -- forward args so try_emplace
      // only constructs in-place for a genuinely new voxel.
      grid.try_emplace(voxel, frame[i], timestamps[i], 0.0);
    }
  } else {
    for (size_t i = 0; i < frame.size(); ++i) {
      const auto& point = frame[i];
      const auto voxel = point_to_voxel(point, inv_voxel_size);
      const double sq_dist = (point - voxel_center(voxel, voxel_size)).squaredNorm();
      auto& entry = grid[voxel];
      if (sq_dist < entry.sq_dist) {
        entry = VoxelClosestWithTime{point, timestamps[i], sq_dist};
      }
    }
  }
  Vector3dVector points_downsampled;
  TimestampVector timestamps_downsampled;
  points_downsampled.reserve(grid.size());
  timestamps_downsampled.reserve(grid.size());
  std::for_each(grid.cbegin(), grid.cend(), [&](const auto& voxel_and_point) {
    points_downsampled.emplace_back(voxel_and_point.second.point);
    timestamps_downsampled.emplace_back(voxel_and_point.second.timestamp);
  });
  return {std::move(points_downsampled), std::move(timestamps_downsampled)};
}

} // namespace cio_lio::map




