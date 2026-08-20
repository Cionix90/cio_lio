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

#include "cio_lio_core/windowed_optimizer.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
#include <sophus/so3.hpp>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <unordered_map>
#include <vector>

namespace cio_lio::core {

namespace {

/** One scan's fixed residual term for the duration of one outer iteration's inner GN loop:
 *  mean_local is this scan's own voxel mean in its local frame (re-transformed to world at the
 *  scan's *current* pose every inner step); target_mean/target_information are the leave-one-out
 *  fused Gaussian's world-frame mean and (normalized, inverted) covariance, held fixed across all
 *  inner iterations (Decision 3). */
struct ResidualTerm {
  Eigen::Vector3d mean_local;
  Eigen::Vector3d target_mean;
  Eigen::Matrix3d target_information;
};

/** Same Jacobian/residual shape as CovarianceInformedCell::get_contribution() -- a rigid-transform
 *  point residual against a fixed Gaussian target, just at voxel-centroid granularity instead of
 *  per-raw-point. */
void accumulate_residual_term(const ResidualTerm& term, const Sophus::SE3d& pose, Eigen::Matrix6d& H,
                              Eigen::Vector6d& b) {
  const Eigen::Vector3d world_mean = pose.rotationMatrix() * term.mean_local + pose.translation();
  const Eigen::Vector3d residual = world_mean - term.target_mean;

  Eigen::Matrix3_6d J = Eigen::Matrix3_6d::Zero();
  J.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
  J.block<3, 3>(0, 3) = -1.0 * Sophus::SO3d::hat(world_mean);

  const Eigen::Matrix<double, 6, 3> JtI = J.transpose() * term.target_information;
  H += JtI * J;
  b += JtI * residual;
}

/** A 6-DoF pose needs at least this many independent 3D residuals to be observable at all; with
 *  fewer, H is structurally rank-deficient (not just poorly conditioned) and ldlt().solve() can
 *  return garbage (including NaN/Inf) rather than merely an imprecise answer -- seen in practice
 *  on real (non-static, non-synthetic) data early in a window's lifetime, when a fast-moving scan
 *  shares only a handful of voxels with the rest of the window/map. Below this count, the scan is
 *  simply left at its current pose for this outer iteration (same "not enough information yet"
 *  spirit as LIO::align_and_update()'s empty-map skip), not solved against a degenerate system. */
constexpr size_t kMinResidualTermsForSolve = 6;

/** One scan's capped inner Gauss-Newton solve against its fixed residual_terms for this outer
 *  iteration. Updates scan.pose in place and folds every step into scan.cumulative_delta. */
void solve_scan_inner_loop(WindowScan& scan, const std::vector<ResidualTerm>& residual_terms,
                           const WindowedOptimizerConfig& config) {
  if (residual_terms.size() < kMinResidualTermsForSolve) {
    return;
  }
  for (size_t inner = 0; inner < config.max_inner_iterations_per_scan; ++inner) {
    Eigen::Matrix6d H = Eigen::Matrix6d::Zero();
    Eigen::Vector6d b = Eigen::Vector6d::Zero();
    for (const auto& term : residual_terms) {
      accumulate_residual_term(term, scan.pose, H, b);
    }
    H /= static_cast<double>(residual_terms.size());
    b /= static_cast<double>(residual_terms.size());
    H.diagonal().array() += config.levenberg_marquardt_damping;

    const Eigen::Vector6d dx = H.ldlt().solve(-b);
    if (!dx.allFinite()) {
      // A degenerate/near-singular H (still possible even above kMinResidualTermsForSolve, e.g.
      // residuals concentrated in a near-planar/near-collinear configuration) produced a
      // non-finite step -- discard it rather than propagating NaN/Inf into scan.pose, which would
      // otherwise corrupt every later computation derived from it (Sophus::SE3d::exp() itself
      // aborts the process via SOPHUS_ENSURE on a NaN input).
      break;
    }
    if (dx.norm() > config.max_step_norm) {
      // Finite but implausibly large -- LM damping didn't tame it enough this time. Reject rather
      // than apply: see max_step_norm's doc comment for why this matters more here than a single
      // bad ICP update in LIO (this scan's data eventually gets permanently fused into the shared
      // persistent map).
      break;
    }
    scan.pose = Sophus::SE3d::exp(dx) * scan.pose;
    accumulate_pose_delta(scan, dx);

    if (dx.norm() < config.convergence_criterion) {
      break;
    }
  }
}

} // namespace

void solve_window(MultiScanWindow& window, const WindowedOptimizerConfig& config) {
  auto& scans = window.scans();
  const size_t n = scans.size();
  if (n == 0) {
    return;
  }
  const double inv_voxel_size = 1.0 / window.voxel_size();

  // Subtask 6: per-voxel scratch table, reserved once and cleared (not reallocated) every outer
  // iteration -- keyed by WORLD-frame voxel coordinate (each scan's local_stats keys are in that
  // scan's own local frame and generally differ scan-to-scan for the same physical voxel). Each
  // entry carries the contributing scan's index, its local-frame voxel mean (needed to rebuild the
  // residual term below), and its world-frame Gaussian (needed for fuse()/leave_one_out()).
  struct VoxelContribution {
    size_t scan_index;
    Eigen::Vector3d mean_local;
    cio_lio::map::VoxelGaussian world;
  };
  std::unordered_map<Eigen::Vector3i, std::vector<VoxelContribution>, cio_lio::map::VoxelHash> voxel_table;
  std::vector<std::vector<ResidualTerm>> per_scan_residual_terms(n);

  // Broader backstop against cross-outer-iteration compounding divergence -- see
  // WindowedOptimizerConfig::max_total_pose_delta's doc comment.
  std::vector<Sophus::SE3d> starting_poses(n);
  for (size_t i = 0; i < n; ++i) {
    starting_poses[i] = scans[i].pose;
  }

  for (size_t outer = 0; outer < config.max_outer_iterations; ++outer) {
    voxel_table.clear();
    for (size_t i = 0; i < n; ++i) {
      for (const auto& [local_coord, local_stats] : scans[i].local_stats) {
        (void)local_coord;
        const cio_lio::map::VoxelGaussian world = transform_to_world(local_stats, scans[i].pose);
        const Eigen::Vector3i world_coord = cio_lio::map::point_to_voxel(world.mean, inv_voxel_size);
        voxel_table[world_coord].push_back(VoxelContribution{i, local_stats.mean_local, world});
      }
    }

    for (auto& terms : per_scan_residual_terms) {
      terms.clear();
    }
    std::vector<cio_lio::map::VoxelGaussian> gaussians_scratch;
    for (auto& [world_coord, contributions] : voxel_table) {
      (void)world_coord;
      // Subtask 4: the fusion set is the window's own contributions to this voxel *and* the
      // persistent map's existing aggregate there, if any -- the map anchors the window to
      // previously-converged, evicted scans' evidence, not just to itself.
      const auto map_aggregate = window.persistent_map().get_voxel_aggregate(contributions.front().world.mean);
      if (contributions.size() < 2 && !map_aggregate.has_value()) {
        continue; // a single window contribution with no map evidence has nothing to register against
      }
      gaussians_scratch.clear();
      gaussians_scratch.reserve(contributions.size() + 1);
      for (const auto& contribution : contributions) {
        gaussians_scratch.push_back(contribution.world);
      }
      if (map_aggregate.has_value()) {
        gaussians_scratch.push_back(*map_aggregate);
      }
      const cio_lio::map::VoxelGaussian fused_all = fuse(gaussians_scratch);

      for (const auto& contribution : contributions) {
        const cio_lio::map::VoxelGaussian target = leave_one_out(fused_all, contribution.world);
        if (target.count <= 0) {
          continue; // this scan was the only contributor after all -- no correction possible
        }
        per_scan_residual_terms[contribution.scan_index].push_back(
            ResidualTerm{contribution.mean_local, target.mean, information_from_gaussian(target)});
      }
    }

    tbb::parallel_for(tbb::blocked_range<size_t>(0, n), [&](const tbb::blocked_range<size_t>& r) {
      for (size_t i = r.begin(); i < r.end(); ++i) {
        solve_scan_inner_loop(scans[i], per_scan_residual_terms[i], config);
      }
    });

    for (size_t i = 0; i < n; ++i) {
      const double total_delta = (starting_poses[i].inverse() * scans[i].pose).translation().norm();
      if (total_delta > config.max_total_pose_delta) {
        scans[i].pose = starting_poses[i];
      }
    }

    window.rebin_stale_scans();
  }
}

} // namespace cio_lio::core
