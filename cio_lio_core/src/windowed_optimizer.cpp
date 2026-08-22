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

#include "cio_lio_core/profiler.hpp"
#include "cio_lio_core/windowed_optimizer.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
#include <algorithm>
#include <optional>
#include <sophus/so3.hpp>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <unordered_map>
#include <vector>

namespace cio_lio::core {

namespace {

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

std::optional<ResidualTerm> compute_residual_term_for_voxel(const WorldVoxelCache& cached,
                                                             const cio_lio::map::VoxelGaussian& window_total,
                                                             const std::optional<cio_lio::map::VoxelGaussian>& map_aggregate,
                                                             int min_points_per_voxel) {
  const cio_lio::map::VoxelGaussian fused_all =
      map_aggregate.has_value() ? cio_lio::map::merge_gaussians(window_total, *map_aggregate) : window_total;
  if (fused_all.count < min_points_per_voxel) {
    return std::nullopt;
  }
  const cio_lio::map::VoxelGaussian target = leave_one_out(fused_all, cached.world);
  if (target.count < min_points_per_voxel) {
    return std::nullopt;
  }
  return ResidualTerm{cached.mean_local, target.mean, information_from_gaussian(target)};
}

void solve_window(MultiScanWindow& window, const WindowedOptimizerConfig& config) {
  auto& scans = window.scans();
  const size_t n = scans.size();
  if (n == 0) {
    return;
  }

  std::vector<std::vector<ResidualTerm>> per_scan_residual_terms(n);

  // Task 47 perf refactor: the persistent map never changes DURING one solve_window() call -- cache
  // each touched voxel's get_voxel_aggregate() lookup at most ONCE per call (not once per outer
  // iteration, as before), lazily extended if a later outer iteration's rebin touches a
  // not-yet-cached voxel.
  std::unordered_map<Eigen::Vector3i, std::optional<cio_lio::map::VoxelGaussian>, cio_lio::map::VoxelHash>
      map_aggregate_cache;
  const auto lookup_map_aggregate =
      [&](const Eigen::Vector3i& coord) -> const std::optional<cio_lio::map::VoxelGaussian>& {
    auto [it, inserted] = map_aggregate_cache.try_emplace(coord);
    if (inserted) {
      const Eigen::Vector3d representative = cio_lio::map::voxel_center(coord, window.voxel_size());
      it->second = window.persistent_map().get_voxel_aggregate(representative);
    }
    return it->second;
  };

  // Broader backstop against cross-outer-iteration compounding divergence -- see
  // WindowedOptimizerConfig::max_total_pose_delta's doc comment.
  std::vector<Sophus::SE3d> starting_poses(n);
  for (size_t i = 0; i < n; ++i) {
    starting_poses[i] = scans[i].pose;
  }

  // Task 48 perf investigation: MultiScanWindow::rebin_stale_scans() is the ONLY thing that can
  // change world_cache/window_aggregate() during solve_window() (scan.pose updates from
  // inner_solve_parallel don't touch either) -- so whenever an outer iteration's rebin call
  // rebinned nothing, the fuse/leave-one-out step below would recompute byte-for-byte the same
  // per_scan_residual_terms as last iteration. Measured on real data: this is the common case
  // (~79% of outer iterations) and this step alone was ~58% of solve_window()'s total cost.
  // fuse_needed starts true so outer==0 always computes at least once.
  bool fuse_needed = true;

  for (size_t outer = 0; outer < config.max_outer_iterations; ++outer) {
    std::vector<Sophus::SE3d> poses_before_outer(n);
    for (size_t i = 0; i < n; ++i) {
      poses_before_outer[i] = scans[i].pose;
    }

    if (fuse_needed) {
      for (auto& terms : per_scan_residual_terms) {
        terms.clear();
      }
      // Task 47 perf refactor: no more per-outer-iteration voxel_table rebuild -- each scan's
      // world_cache is only refreshed at bin/rebin time (see refresh_world_cache()'s doc comment),
      // and window.window_aggregate() is maintained incrementally by MultiScanWindow itself. This
      // loop just reads both, O(total world_cache entries across scans), not O(all local_stats
      // re-transformed from scratch).
      SCOPED_PROFILER("WindowedOptimizer::fuse_leave_one_out_math");
      for (size_t i = 0; i < n; ++i) {
        for (const auto& [world_coord, cached] : scans[i].world_cache) {
          // Invariant (MultiScanWindow::add_to_aggregate()): world_coord is always present in
          // window_aggregate() for as long as any scan's world_cache still references it.
          const cio_lio::map::VoxelGaussian& window_total = window.window_aggregate().at(world_coord);
          const auto& map_aggregate = lookup_map_aggregate(world_coord);
          if (auto term = compute_residual_term_for_voxel(cached, window_total, map_aggregate, config.min_points_per_voxel)) {
            per_scan_residual_terms[i].push_back(std::move(*term));
          }
        }
      }
    }

    {
      SCOPED_PROFILER("WindowedOptimizer::inner_solve_parallel");
      tbb::parallel_for(tbb::blocked_range<size_t>(0, n), [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i < r.end(); ++i) {
          solve_scan_inner_loop(scans[i], per_scan_residual_terms[i], config);
        }
      });
    }

    for (size_t i = 0; i < n; ++i) {
      const double total_delta = (starting_poses[i].inverse() * scans[i].pose).translation().norm();
      if (total_delta > config.max_total_pose_delta) {
        scans[i].pose = starting_poses[i];
      }
    }

    {
      SCOPED_PROFILER("WindowedOptimizer::rebin");
      fuse_needed = window.rebin_stale_scans();
    }

    // Outer-loop early exit: if this iteration moved every scan by less than
    // convergence_criterion (same SE3 tangent-space step-norm convention solve_scan_inner_loop()
    // itself checks), further outer iterations would just re-fuse leave-one-out targets against
    // essentially unchanged poses -- pure wasted compute. Previously the outer loop always ran
    // the full max_outer_iterations unconditionally; on real bag data this was found (via
    // profiling during the Task 47 real-time divergence investigation) to burn most of a
    // solve_window() call's cost on already-converged outer iterations.
    double max_outer_step = 0.0;
    for (size_t i = 0; i < n; ++i) {
      max_outer_step = std::max(max_outer_step, (poses_before_outer[i].inverse() * scans[i].pose).log().norm());
    }
    if (max_outer_step < config.convergence_criterion) {
      break;
    }
  }
}

} // namespace cio_lio::core
