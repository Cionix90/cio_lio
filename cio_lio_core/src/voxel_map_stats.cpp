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

#include "cio_lio_core/voxel_map_stats.hpp"
#include "cio_lio_map/voxel_gaussian.hpp"
#include <Eigen/Dense>
#include <cmath>

namespace cio_lio::core {

namespace {
constexpr int kMinPointsForCovariance = 5;
} // namespace

cio_lio::map::VoxelGaussian leave_one_out(const cio_lio::map::VoxelGaussian& fused_all,
                                          const cio_lio::map::VoxelGaussian& excluded) {
  const double n_combined = static_cast<double>(fused_all.count);
  const double n_excluded = static_cast<double>(excluded.count);
  const double n_remaining = n_combined - n_excluded;
  if (n_remaining <= 0.0) {
    return {}; // excluded was the only contributor -- no correction possible
  }

  cio_lio::map::VoxelGaussian remaining;
  remaining.count = static_cast<int>(std::lround(n_remaining));
  // Invert merge_gaussians()'s weighted-mean update: fused_all.mean*n_combined == remaining.mean*n_remaining
  // + excluded.mean*n_excluded.
  remaining.mean = (fused_all.mean * n_combined - excluded.mean * n_excluded) / n_remaining;
  // Invert merge_gaussians()'s covariance update, using the just-recovered remaining.mean to
  // reconstruct the same delta = excluded.mean - remaining.mean the forward merge used.
  const Eigen::Vector3d delta = excluded.mean - remaining.mean;
  remaining.covariance_sum = fused_all.covariance_sum - excluded.covariance_sum -
                             (delta * delta.transpose()) * (n_remaining * n_excluded / n_combined);
  return remaining;
}

Eigen::Matrix3d information_from_gaussian(const cio_lio::map::VoxelGaussian& gaussian) {
  if (gaussian.count < kMinPointsForCovariance) {
    return Eigen::Matrix3d::Identity();
  }
  constexpr double kMinVariance = 1e-4; // matches CovarianceInformedCell::compute_covariance()
  Eigen::Matrix3d covariance = gaussian.covariance_sum / (static_cast<double>(gaussian.count) - 1);
  covariance += kMinVariance * Eigen::Matrix3d::Identity();
  return covariance.inverse();
}

} // namespace cio_lio::core
