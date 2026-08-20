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
#include "cio_lio_map/voxel_gaussian.hpp"
#include <Eigen/Core>
#include <sophus/se3.hpp>
#include <vector>

namespace cio_lio::core {

/** Task 47 (multi-scan windowed registration), Subtask 1: a single voxel's sufficient statistics in
 *  a window scan's own LOCAL (sensor) frame -- immutable between (re-)binning events. Uses the same
 *  raw-accumulator convention as cio_lio::map::VoxelGaussian (covariance_sum_local is
 *  (count-1)*sample_covariance, not a normalized covariance) so transform_to_world() below can hand
 *  it straight into the existing map-side fusion machinery without a normalize/denormalize
 *  round-trip. */
struct VoxelLocalStats {
  uint32_t count = 0;
  Eigen::Vector3d mean_local = Eigen::Vector3d::Zero();
  Eigen::Matrix3d covariance_sum_local = Eigen::Matrix3d::Zero();
};

/** Folds one more point (already in the scan's local/sensor frame) into stats via the same
 *  incremental Welford update CovarianceInformedCell::add_point() uses. */
void update_running_stats(VoxelLocalStats& stats, const Eigen::Vector3d& point);

/** Subtask 2: analytic per-iteration transform of a voxel's local stats into world frame under a
 *  candidate pose -- O(1), never touches the raw points that produced local_stats. Returns the
 *  existing cio_lio::map::VoxelGaussian type directly (Decision 1: reuse, not a new struct) so the
 *  result can be fed straight into fuse()/leave_one_out() below or into
 *  BonxaiLocalMap::merge_voxel_aggregate() at window-slide time. */
cio_lio::map::VoxelGaussian transform_to_world(const VoxelLocalStats& local_stats, const Sophus::SE3d& pose);

/** Subtask 4: fuses any number of world-frame Gaussian aggregates (e.g. every window scan's
 *  contribution to one voxel) into one, via repeated cio_lio::map::merge_gaussians() folds --
 *  associative/commutative, so the result doesn't depend on fold order. Returns an empty
 *  (count == 0) aggregate for an empty input. */
cio_lio::map::VoxelGaussian fuse(const std::vector<cio_lio::map::VoxelGaussian>& sources);

/** Subtask 4's mandatory leave-one-out correction: the algebraic inverse of merge_gaussians() --
 *  given the fusion of all sources (fused_all) and one particular source (excluded), recovers the
 *  fusion of every *other* source, without re-fusing from scratch. Used so a window scan's ICP
 *  residual is computed against the map/other-scans' evidence only, never partially against itself
 *  (which would otherwise introduce a self-reinforcing bias). Returns an empty (count == 0)
 *  aggregate if excluded was the only contributor to fused_all (n_a <= 0 -- no correction possible,
 *  caller must skip this voxel for that scan). */
cio_lio::map::VoxelGaussian leave_one_out(const cio_lio::map::VoxelGaussian& fused_all,
                                          const cio_lio::map::VoxelGaussian& excluded);

/** Normalizes a Gaussian's raw covariance_sum into an information (inverse-covariance) matrix, for
 *  weighting a voxel-level residual against it -- same convention (variance floor, minimum-points
 *  fallback to identity) as CovarianceInformedCell::compute_covariance()/update_information(), so a
 *  windowed-optimizer residual against a leave_one_out() target is weighted consistently with how
 *  the existing point-to-cell ICP weights its own residuals. */
Eigen::Matrix3d information_from_gaussian(const cio_lio::map::VoxelGaussian& gaussian);

} // namespace cio_lio::core
