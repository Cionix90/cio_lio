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

#include "cio_lio_core/voxel_map_stats.hpp"
#include "cio_lio_map/covariance_informed_cell.hpp"
#include <cmath>

namespace cio_lio::core {

void update_running_stats(VoxelLocalStats& stats, const Eigen::Vector3d& point) {
  ++stats.count;
  const Eigen::Vector3d delta = point - stats.mean_local;
  stats.mean_local += delta / static_cast<double>(stats.count);
  const Eigen::Vector3d delta2 = point - stats.mean_local;
  stats.covariance_sum_local += delta * delta2.transpose();
}

cio_lio::map::VoxelGaussian transform_to_world(const VoxelLocalStats& local_stats, const Sophus::SE3d& pose) {
  const Eigen::Matrix3d& R = pose.rotationMatrix();
  cio_lio::map::VoxelGaussian world;
  world.mean = R * local_stats.mean_local + pose.translation();
  world.covariance_sum = R * local_stats.covariance_sum_local * R.transpose();
  world.count = static_cast<int>(local_stats.count);
  return world;
}

cio_lio::map::VoxelGaussian fuse(const std::vector<cio_lio::map::VoxelGaussian>& sources) {
  cio_lio::map::VoxelGaussian fused; // count == 0, merge_gaussians() treats this as the empty identity
  for (const auto& source : sources) {
    fused = cio_lio::map::merge_gaussians(fused, source);
  }
  return fused;
}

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
  if (gaussian.count < cio_lio::map::kMinPointsForCovariance) {
    return Eigen::Matrix3d::Identity();
  }
  constexpr double kMinVariance = 1e-4; // matches CovarianceInformedCell::compute_covariance()
  Eigen::Matrix3d covariance = gaussian.covariance_sum / (static_cast<double>(gaussian.count) - 1);
  covariance += kMinVariance * Eigen::Matrix3d::Identity();
  return covariance.inverse();
}

} // namespace cio_lio::core
