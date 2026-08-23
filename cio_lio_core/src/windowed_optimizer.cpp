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
#include <fstream>
#include <iostream>
#include <optional>
#include <sophus/so3.hpp>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <unordered_map>
#include <vector>

namespace cio_lio::core {

/** Follow-up investigation (2026-08-22): RIGHT (body-frame) perturbation Jacobian --
 *  `scan.pose <- scan.pose * Exp(dx)` (see solve_scan_inner_loop()'s pose update), NOT a LEFT
 *  (world-frame) convention `Exp(dx) * scan.pose`. Derivation (same hat()/Exp() sign convention this
 *  codebase's LEFT-perturbation formulas use elsewhere, i.e. hat(w)*p = -hat(p)*w):
 *  `pose*Exp(dx)*point_local = pose*point_local + R*dv - R*hat(point_local)*dw + O(dx^2)`, giving
 *  `J = [R, -R*hat(point_local)]` -- CRUCIALLY depends only on `point_local` (bounded by max_range,
 *  ~100m) and the current rotation R (norm-preserving), NEVER on the point's WORLD-frame coordinate
 *  (unbounded, grows with total distance traveled from the odom-frame origin). Root-caused on real
 *  InnerCity1 data: a `-hat(world_point)`-based rotation Jacobian makes H's rotation-block eigenvalue
 *  grow quadratically with distance from the odom origin, while H's smallest eigenvalue (effectively
 *  the translation-constraining direction) correspondingly collapses over the same range -- meaning
 *  solve_scan_inner_loop()'s fixed LM damping goes from roughly matched to the true translation
 *  stiffness near the origin to orders of magnitude larger far from it, silently swamping the
 *  translation correction specifically where accumulated APE is worst. This right-perturbation
 *  reformulation removes that distance-from-origin dependence entirely: J (and therefore H's raw
 *  conditioning) now depends only on each point's LOCAL coordinate, bounded by sensor range
 *  regardless of trajectory length. Same Jacobian/residual shape as
 *  CovarianceInformedCell::get_contribution() otherwise (a rigid-transform point residual against a
 *  fixed Gaussian target) -- note that function still uses the world-frame convention (LIO's own
 *  icp() has no LM damping at all, so it was never exposed to this failure mode the same way; left
 *  unchanged there, out of this fix's scope). Task 53 follow-up: moved out of this file's anonymous
 *  namespace and declared in windowed_optimizer.hpp so Stage A (stage_a_alignment.cpp) can reuse it
 *  verbatim for its own per-scan H/b accumulation, instead of duplicating the Jacobian. */
void accumulate_residual_term(const ResidualTerm& term, const Sophus::SE3d& pose, Eigen::Matrix6d& H,
                              Eigen::Vector6d& b) {
  const Eigen::Matrix3d R = pose.rotationMatrix();
  const Eigen::Vector3d world_point = R * term.point_local + pose.translation();
  const Eigen::Vector3d residual = world_point - term.target_mean;

  Eigen::Matrix3_6d J = Eigen::Matrix3_6d::Zero();
  J.block<3, 3>(0, 0) = R;
  J.block<3, 3>(0, 3) = -R * Sophus::SO3d::hat(term.point_local);

  const Eigen::Matrix<double, 6, 3> JtI = J.transpose() * term.target_information;
  H += JtI * J;
  b += JtI * residual;
}

/** Task 50 IMU-factor follow-up: rotation-only counterpart of accumulate_residual_term(). First-
 *  order Jacobian: for `residual = log(target_rotation^-1 * pose.so3())`, to first order (valid for
 *  the small residuals expected here -- consecutive-scan IMU-predicted rotations differ from the
 *  current estimate by at most a few tens of milliradians, where both the left AND right Jacobians of
 *  SO3's log map are ~= I3) `d(residual)/d(dphi) ~= I3` under EITHER perturbation convention -- this
 *  term's Jacobian is therefore unaffected by the follow-up investigation's switch to a RIGHT
 *  (body-frame) perturbation for accumulate_residual_term() above (see that function's doc comment):
 *  J's rotation columns (3:6) stay the identity and its translation columns (0:3) stay zero -- this
 *  factor has no direct translation coupling of its own (that's handled by the separate, ordinary
 *  ResidualTerm translation half of the same IMU factor, which DOES pick up the new R/-R*hat(0)=0
 *  Jacobian shape from the switch above -- see solve_window()'s IMU-translation-term construction).
 *  Deliberately NOT divided by any point/term count when folded into H/b (see
 *  solve_scan_inner_loop()) -- see ImuRotationFactor::weight's doc comment. Task 53 follow-up: moved
 *  out of the anonymous namespace, see accumulate_residual_term()'s doc comment above. */
void accumulate_imu_rotation_factor(const ImuRotationFactor& factor, const Sophus::SE3d& pose, Eigen::Matrix6d& H,
                                    Eigen::Vector6d& b) {
  const Eigen::Vector3d residual = (factor.target_rotation.inverse() * pose.so3()).log();
  Eigen::Matrix3_6d J = Eigen::Matrix3_6d::Zero();
  J.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity();
  const Eigen::Matrix<double, 6, 3> JtW = J.transpose() * (factor.weight * Eigen::Matrix3d::Identity());
  H += JtW * J;
  b += JtW * residual;
}

namespace {

/** Total weighted residual cost (sum of r^T*Omega*r over every term) at a given pose -- used by the
 *  cost-based stopping criterion below. Deliberately a separate, cheap pass (O(n_terms), no H/b
 *  accumulation) rather than folded into accumulate_residual_term(), since it needs to be evaluated
 *  BOTH before and after a step, at two different poses, while H/b are only ever built once per
 *  inner iteration (at the pre-step pose). */
double total_residual_cost(const std::vector<ResidualTerm>& residual_terms, const Sophus::SE3d& pose) {
  double cost = 0.0;
  for (const auto& term : residual_terms) {
    const Eigen::Vector3d world_point = pose.rotationMatrix() * term.point_local + pose.translation();
    const Eigen::Vector3d residual = world_point - term.target_mean;
    cost += residual.transpose() * term.target_information * residual;
  }
  return cost;
}

/** Rotation-factor counterpart of total_residual_cost() -- see accumulate_imu_rotation_factor()'s
 *  doc comment for the residual definition. */
double total_imu_rotation_cost(const std::vector<ImuRotationFactor>& imu_rotation_factors, const Sophus::SE3d& pose) {
  double cost = 0.0;
  for (const auto& factor : imu_rotation_factors) {
    const Eigen::Vector3d residual = (factor.target_rotation.inverse() * pose.so3()).log();
    cost += factor.weight * residual.squaredNorm();
  }
  return cost;
}

/** Combined cost matching the SAME relative weighting actually used to build H/b in
 *  solve_scan_inner_loop() -- point-vs-map terms averaged by count only if
 *  config.dilute_point_residual_by_count is set (see its doc comment), IMU terms always added
 *  undiluted (see ImuRotationFactor::weight's doc comment) -- so the cost-based stopping criterion
 *  tracks the actual objective being minimized, not just the point-only portion of it. */
double total_combined_cost(const std::vector<ResidualTerm>& residual_terms,
                           const std::vector<ResidualTerm>& imu_translation_terms,
                           const std::vector<ImuRotationFactor>& imu_rotation_factors, const Sophus::SE3d& pose,
                           bool dilute_point_residual_by_count) {
  double point_cost = total_residual_cost(residual_terms, pose);
  if (dilute_point_residual_by_count && !residual_terms.empty()) {
    point_cost /= static_cast<double>(residual_terms.size());
  }
  return point_cost + total_residual_cost(imu_translation_terms, pose) + total_imu_rotation_cost(imu_rotation_factors, pose);
}

/** A 6-DoF pose needs at least this many independent 3D residuals to be observable at all; with
 *  fewer, H is structurally rank-deficient (not just poorly conditioned) and ldlt().solve() can
 *  return garbage (including NaN/Inf) rather than merely an imprecise answer -- seen in practice
 *  on real (non-static, non-synthetic) data early in a window's lifetime, when a fast-moving scan
 *  shares only a handful of voxels with the rest of the window/map. Below this count, the scan is
 *  simply left at its current pose for this outer iteration (same "not enough information yet"
 *  spirit as LIO::align_and_update()'s empty-map skip), not solved against a degenerate system. */
constexpr size_t kMinResidualTermsForSolve = 6;

/** Follow-up investigation (2026-08-23): smallest step-length fraction the cost-verified line
 *  search (WindowedOptimizerConfig::cost_verified_line_search) will try before giving up on a
 *  candidate GN direction entirely -- 1.0, 0.5, 0.25, 0.125, 0.0625 (5 attempts total, matching
 *  DMSA's own adaptiveStepSize() trying a comparable number of candidate lengths). */
constexpr double kMinLineSearchAlpha = 0.0625;

/** One scan's capped inner Gauss-Newton solve against its fixed residual_terms (point-vs-map,
 *  averaged) plus its IMU regularization terms (Task 50 follow-up; imu_translation_terms/
 *  imu_rotation_factors, NOT averaged -- see their doc comments) for this outer iteration. Updates
 *  scan.pose in place and folds every step into scan.cumulative_delta. The kMinResidualTermsForSolve
 *  rank-deficiency gate below applies ONLY to residual_terms (point-vs-map evidence) -- a scan with
 *  too little geometric evidence is still skipped entirely even with nonzero IMU weight configured;
 *  the IMU factor regularizes an otherwise-solvable system, it does not by itself make an
 *  under-observed one solvable. */
void solve_scan_inner_loop(WindowScan& scan, const std::vector<ResidualTerm>& residual_terms,
                           const std::vector<ResidualTerm>& imu_translation_terms,
                           const std::vector<ImuRotationFactor>& imu_rotation_factors,
                           const WindowedOptimizerConfig& config) {
  if (residual_terms.size() < kMinResidualTermsForSolve) {
    return;
  }
  // Cost-based stopping criterion (added alongside the pre-existing step-norm one below): a small
  // step (dx.norm() < convergence_criterion) does NOT necessarily mean the alignment has converged
  // -- it can also mean the gradient itself is small (e.g. Task 50's self-inclusive residual, where
  // a point that's one of few contributors to its own voxel's fused mean has structurally little
  // left to correct against). Tracking the actual weighted residual cost's RELATIVE reduction
  // (standard LM practice, same convention as e.g. Ceres's function_tolerance) distinguishes "this
  // step didn't help because we're already near a genuine minimum" from "this step didn't move much
  // for some other reason" -- reuses convergence_criterion as the same single threshold for both
  // checks rather than introducing a second tunable.
  double cost_before = total_combined_cost(residual_terms, imu_translation_terms, imu_rotation_factors, scan.pose,
                                           config.dilute_point_residual_by_count);
  for (size_t inner = 0; inner < config.max_inner_iterations_per_scan; ++inner) {
    Eigen::Matrix6d H = Eigen::Matrix6d::Zero();
    Eigen::Vector6d b = Eigen::Vector6d::Zero();
    for (const auto& term : residual_terms) {
      accumulate_residual_term(term, scan.pose, H, b);
    }
    if (config.dilute_point_residual_by_count) {
      H /= static_cast<double>(residual_terms.size());
      b /= static_cast<double>(residual_terms.size());
    }
    // Task 50 IMU-factor follow-up: added AFTER averaging the point terms, deliberately undiluted
    // by residual_terms.size() -- see ImuRotationFactor::weight's doc comment for why.
    for (const auto& term : imu_translation_terms) {
      accumulate_residual_term(term, scan.pose, H, b);
    }
    for (const auto& factor : imu_rotation_factors) {
      accumulate_imu_rotation_factor(factor, scan.pose, H, b);
    }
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

    if (!config.cost_verified_line_search) {
      // Pre-existing behavior: apply the raw GN step unconditionally (subject only to the two
      // magnitude gates above), never checking whether it actually reduced cost BEFORE applying it
      // -- see WindowedOptimizerConfig::cost_verified_line_search's doc comment for why this can let
      // a genuinely bad step through, especially in a larger window.
      // Follow-up investigation: RIGHT-multiplied (body-frame perturbation), NOT
      // Sophus::SE3d::exp(dx) * scan.pose (world-frame) as before -- must match
      // accumulate_residual_term()'s Jacobian convention exactly (see its doc comment) or dx would
      // be solving for the wrong perturbation direction entirely.
      scan.pose = scan.pose * Sophus::SE3d::exp(dx);
      accumulate_pose_delta(scan, dx);

      if (dx.norm() < config.convergence_criterion) {
        break;
      }
      const double cost_after = total_combined_cost(residual_terms, imu_translation_terms, imu_rotation_factors,
                                                    scan.pose, config.dilute_point_residual_by_count);
      const double relative_reduction = (cost_before - cost_after) / std::max(cost_before, 1e-12);
      cost_before = cost_after;
      if (relative_reduction < config.convergence_criterion) {
        break;
      }
      continue;
    }

    // Follow-up investigation (2026-08-23, user-requested): DMSA-style cost-verified backtracking
    // line search -- try the full GN step first (cheapest, and the common case for a well-behaved
    // iteration), then progressively HALVE it, accepting the first candidate that actually reduces
    // total cost below cost_before. Unlike DMSA's own adaptiveStepSize() (which tries INCREASING
    // fractions 0.1..0.9 of the step, always re-evaluating from scratch), this starts at the full
    // step and backs off only when needed -- functionally equivalent (both end up picking SOME
    // cost-reducing fraction of the raw GN direction, or reject entirely), cheaper in the common
    // case since a converging solve rarely needs backtracking at all. If NO fraction down to
    // kMinLineSearchAlpha improves cost, the step is rejected outright (same "stop, no
    // improvements" spirit as DMSA's own bestStepLength==0 fallback) rather than applied blindly.
    bool step_accepted = false;
    double cost_after = cost_before;
    Eigen::Vector6d applied_dx = Eigen::Vector6d::Zero();
    for (double alpha = 1.0; alpha >= kMinLineSearchAlpha; alpha *= 0.5) {
      const Eigen::Vector6d candidate_dx = alpha * dx;
      const Sophus::SE3d candidate_pose = scan.pose * Sophus::SE3d::exp(candidate_dx);
      const double candidate_cost = total_combined_cost(residual_terms, imu_translation_terms, imu_rotation_factors,
                                                        candidate_pose, config.dilute_point_residual_by_count);
      if (candidate_cost < cost_before) {
        scan.pose = candidate_pose;
        applied_dx = candidate_dx;
        cost_after = candidate_cost;
        step_accepted = true;
        break;
      }
    }
    if (!step_accepted) {
      break; // no step length (down to kMinLineSearchAlpha) reduced cost -- stop, matching DMSA
    }
    accumulate_pose_delta(scan, applied_dx);

    if (applied_dx.norm() < config.convergence_criterion) {
      break;
    }
    const double relative_reduction = (cost_before - cost_after) / std::max(cost_before, 1e-12);
    cost_before = cost_after;
    if (relative_reduction < config.convergence_criterion) {
      break;
    }
  }
}

} // namespace

std::optional<ResidualTerm> compute_residual_term_for_point(const Eigen::Vector3d& point_local,
                                                             const cio_lio::map::VoxelGaussian& window_total,
                                                             const std::optional<cio_lio::map::VoxelGaussian>& map_aggregate,
                                                             int min_points_per_voxel) {
  const cio_lio::map::VoxelGaussian fused_all =
      map_aggregate.has_value() ? cio_lio::map::merge_gaussians(window_total, *map_aggregate) : window_total;
  if (fused_all.count < min_points_per_voxel) {
    return std::nullopt;
  }
  return ResidualTerm{point_local, fused_all.mean, information_from_gaussian(fused_all)};
}

void build_imu_factors_for_scan(size_t i, const std::deque<WindowScan>& scans,
                                const std::vector<Sophus::SE3d>& poses_before_outer,
                                double imu_translation_weight, double imu_rotation_weight,
                                std::vector<ResidualTerm>& translation_terms,
                                std::vector<ImuRotationFactor>& rotation_factors) {
  translation_terms.clear();
  rotation_factors.clear();
  const size_t n = scans.size();
  // scans[i]'s temporal predecessor is scans[i-1] (deque front = oldest, back = newest -- see
  // push_scan()'s emplace_back()); its successor is scans[i+1].
  if (i >= 1 && scans[i].has_imu_factor) {
    const Sophus::SE3d predicted_pose = poses_before_outer[i - 1] * scans[i].imu_relative_to_predecessor;
    translation_terms.push_back(ResidualTerm{Eigen::Vector3d::Zero(), predicted_pose.translation(),
                                             imu_translation_weight * Eigen::Matrix3d::Identity()});
    rotation_factors.push_back(ImuRotationFactor{predicted_pose.so3(), imu_rotation_weight});
  }
  if (i + 1 < n && scans[i + 1].has_imu_factor) {
    const Sophus::SE3d predicted_pose = poses_before_outer[i + 1] * scans[i + 1].imu_relative_to_predecessor.inverse();
    translation_terms.push_back(ResidualTerm{Eigen::Vector3d::Zero(), predicted_pose.translation(),
                                             imu_translation_weight * Eigen::Matrix3d::Identity()});
    rotation_factors.push_back(ImuRotationFactor{predicted_pose.so3(), imu_rotation_weight});
  }
}

void solve_window(MultiScanWindow& window, const WindowedOptimizerConfig& config) {
  auto& scans = window.scans();
  const size_t n = scans.size();
  if (n == 0) {
    return;
  }

  // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): cross-CALL target drift -- how
  // much does window_aggregate_'s per-voxel mean shift between the START of one solve_window() call
  // and the START of the next? This is a broader staleness measurement than [DBG-TARGETSHIFT] below
  // (which only captures drift WITHIN one call, between two fuse_needed-triggered rebuilds, and was
  // found too rare -- 4 events/60s for window_size=15 -- to explain 41 divergence warnings in the same
  // window): this one also captures drift from rebinning during the PREVIOUS call, and from
  // push_scan()/pop_oldest_if_full() run by the node BETWEEN calls -- i.e. the full target evolution
  // each scan's inner solve actually sees relative to the last time this diagnostic measured it.
  // Static state persists across calls (single-threaded caller, one MultiScanWindow instance per
  // process in practice). Remove once root-caused.
  static std::unordered_map<Eigen::Vector3i, Eigen::Vector3d, cio_lio::map::VoxelHash> prev_call_means;
  static bool have_prev_call_means = false;
  static size_t call_index = 0;
  const size_t this_call_index = call_index++;
  {
    const auto& current_aggregate = window.window_aggregate();
    if (have_prev_call_means) {
      double shift_sum = 0.0, shift_max = 0.0;
      size_t n_common = 0, n_new = 0, n_gone = 0;
      for (const auto& [voxel, gaussian] : current_aggregate) {
        const auto it = prev_call_means.find(voxel);
        if (it == prev_call_means.end()) {
          ++n_new;
          continue;
        }
        const double shift = (gaussian.mean - it->second).norm();
        shift_sum += shift;
        shift_max = std::max(shift_max, shift);
        ++n_common;
      }
      for (const auto& [voxel, mean] : prev_call_means) {
        if (current_aggregate.find(voxel) == current_aggregate.end()) {
          ++n_gone;
        }
      }
      if (n_common > 0) {
        std::cerr << "[DBG-CALLSHIFT] call=" << this_call_index << " n_common=" << n_common << " n_new=" << n_new
                  << " n_gone=" << n_gone << " shift_mean=" << (shift_sum / static_cast<double>(n_common))
                  << " shift_max=" << shift_max << "\n";
      }
    }
    prev_call_means.clear();
    for (const auto& [voxel, gaussian] : current_aggregate) {
      prev_call_means.emplace(voxel, gaussian.mean);
    }
    have_prev_call_means = true;
  }

  std::vector<std::vector<ResidualTerm>> per_scan_residual_terms(n);
  // Task 50 IMU-factor follow-up: rebuilt every outer iteration (unlike per_scan_residual_terms,
  // which is only rebuilt when fuse_needed) -- these depend on a scan's NEIGHBOR's pose, which
  // (unlike window_aggregate()) genuinely changes every outer iteration regardless of rebinning.
  // Cheap: O(n) per outer iteration, not O(points).
  std::vector<std::vector<ResidualTerm>> per_scan_imu_translation_terms(n);
  std::vector<std::vector<ImuRotationFactor>> per_scan_imu_rotation_factors(n);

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
      it->second = window.persistent_map().get_voxel_aggregate(representative, config.search_map_neighbors_if_empty);
    }
    return it->second;
  };

  // Broader backstop against cross-outer-iteration compounding divergence -- see
  // WindowedOptimizerConfig::max_total_pose_delta's doc comment.
  std::vector<Sophus::SE3d> starting_poses(n);
  for (size_t i = 0; i < n; ++i) {
    starting_poses[i] = scans[i].pose;
  }

  // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): per-voxel total residual COST
  // (sum of r^T*Omega*r over every point currently assigned to that voxel, at the scan's CURRENT
  // pose against the target ACTIVE at the moment of measurement) -- unlike yesterday's voxel-level
  // SPREAD investigation (a property of window_aggregate_ alone, unaffected by pose), cost genuinely
  // changes every outer iteration purely from the inner GN solve moving scan.pose, with no rebin
  // needed to see movement. Recomputes fresh from scans[i].points (not per_scan_residual_terms,
  // which doesn't carry a voxel key) using the exact same fuse/gate logic as the real residual-term
  // build above, so results reflect precisely what the optimizer itself is minimizing at that
  // instant. Snapshotted once before the outer loop starts and once after it ends (same "first vs.
  // last" simplification agreed for yesterday's spread investigation).
  const auto compute_voxel_cost = [&]() {
    std::unordered_map<Eigen::Vector3i, double, cio_lio::map::VoxelHash> cost_by_voxel;
    for (size_t i = 0; i < n; ++i) {
      for (const auto& pt : scans[i].points) {
        if (config.filter_dynamic_voxels && window.is_voxel_dynamic(pt.world_coord)) {
          continue;
        }
        const cio_lio::map::VoxelGaussian& window_total = window.window_aggregate().at(pt.world_coord);
        const auto& map_aggregate = lookup_map_aggregate(pt.world_coord);
        if (auto term = compute_residual_term_for_point(pt.local, window_total, map_aggregate, config.min_points_per_voxel)) {
          const Eigen::Vector3d world_point = scans[i].pose.rotationMatrix() * term->point_local + scans[i].pose.translation();
          const Eigen::Vector3d residual = world_point - term->target_mean;
          cost_by_voxel[pt.world_coord] += residual.transpose() * term->target_information * residual;
        }
      }
    }
    return cost_by_voxel;
  };
  const std::unordered_map<Eigen::Vector3i, double, cio_lio::map::VoxelHash> voxel_cost_at_start =
      compute_voxel_cost();

  // Task 48 perf investigation: MultiScanWindow::rebin_stale_scans() is the ONLY thing that can
  // change window_aggregate() during solve_window() (scan.pose updates from inner_solve_parallel
  // don't touch it) -- so whenever an outer iteration's rebin call rebinned nothing, the fuse step
  // below would recompute byte-for-byte the same per_scan_residual_terms as last iteration. Measured
  // on real data: this is the common case (~79% of outer iterations) and this step alone was ~58% of
  // solve_window()'s total cost. fuse_needed starts true so outer==0 always computes at least once.
  bool fuse_needed = true;

  // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): direct measurement of the
  // Jacobi-staleness/target-corruption hypothesis -- after the two candidate fixes
  // (search_map_neighbors_if_empty, cost_verified_line_search) both made window_size=15's
  // instability WORSE rather than better, the working theory is that window_aggregate_ itself
  // shifts materially "under the feet" of one scan's inner solve while OTHER scans update within
  // the same or a nearby outer iteration -- i.e. the shared target every scan's block-diagonal
  // (Jacobi-style) solve treats as fixed is not actually stable across the handful of outer
  // iterations it takes to converge, so a "better" per-scan solver just chases a moving target more
  // efficiently. Measured here as the per-voxel mean shift of window.window_aggregate() between
  // CONSECUTIVE fuse_needed-triggered rebuilds within this same solve_window() call (the only
  // moments the shared target can actually change -- see the Task 48 comment above). Skipped on the
  // very first fuse of the call (no prior baseline to compare against).
  std::unordered_map<Eigen::Vector3i, Eigen::Vector3d, cio_lio::map::VoxelHash> prev_fuse_means;
  bool have_prev_fuse_means = false;

  for (size_t outer = 0; outer < config.max_outer_iterations; ++outer) {
    std::vector<Sophus::SE3d> poses_before_outer(n);
    for (size_t i = 0; i < n; ++i) {
      poses_before_outer[i] = scans[i].pose;
    }

    if (fuse_needed) {
      for (auto& terms : per_scan_residual_terms) {
        terms.clear();
      }
      // Task 50: one residual term per POINT (not per occupied voxel) -- each in-window scan's
      // points[] is read directly, window.window_aggregate() is the single shared per-voxel
      // accumulator every point (from every scan) already contributed to.
      SCOPED_PROFILER("WindowedOptimizer::fuse_leave_one_out_math");
      // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): does a growing window rely
      // MORE heavily on the window's own (self-referential, not-yet-validated) evidence relative to
      // the persistent map's already-fused, stable evidence? A larger window_size means a scan waits
      // longer (window_size calls) before eviction commits its points to the map -- meaning the most
      // recently-driven-through geometry stays PURELY window-internal for proportionally longer,
      // with nothing anchoring the window's own consensus to previously-validated structure. If most
      // scans are correcting against a target that's mostly OTHER STILL-UNVALIDATED WINDOW SCANS
      // (not the map), the whole window can collectively drift together while still looking
      // "converged" to itself. Counted per point below.
      size_t n_map_anchored = 0, n_window_only = 0;
      for (size_t i = 0; i < n; ++i) {
        for (const auto& pt : scans[i].points) {
          // Task 52: a point whose voxel is currently classified dynamic contributes nothing to this
          // outer iteration's residual terms -- see WindowedOptimizerConfig::filter_dynamic_voxels's
          // doc comment. Classification itself (update_dynamic_voxel_state()) always runs regardless
          // of this flag; only whether it's ACTED on here is gated.
          if (config.filter_dynamic_voxels && window.is_voxel_dynamic(pt.world_coord)) {
            continue;
          }
          // Invariant (MultiScanWindow::add_scan_points_to_aggregate()): world_coord is always
          // present in window_aggregate() for as long as any point still references it.
          const cio_lio::map::VoxelGaussian& window_total = window.window_aggregate().at(pt.world_coord);
          const auto& map_aggregate = lookup_map_aggregate(pt.world_coord);
          if (map_aggregate.has_value()) {
            ++n_map_anchored;
          } else {
            ++n_window_only;
          }
          if (auto term = compute_residual_term_for_point(pt.local, window_total, map_aggregate, config.min_points_per_voxel)) {
            per_scan_residual_terms[i].push_back(std::move(*term));
          }
        }
      }
      if (n_map_anchored + n_window_only > 0) {
        std::cerr << "[DBG-MAPANCHOR] call=" << this_call_index << " n_map_anchored=" << n_map_anchored
                  << " n_window_only=" << n_window_only << " frac_map_anchored="
                  << (static_cast<double>(n_map_anchored) / static_cast<double>(n_map_anchored + n_window_only))
                  << "\n";
      }

      // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): target-shift-between-fuses
      // measurement, see prev_fuse_means's declaration above for the full rationale. window.window_
      // aggregate() reflects the state ALL points above just read as window_total -- i.e. this is
      // exactly the shared target every per_scan_residual_terms entry built this fuse used.
      {
        const auto& current_aggregate = window.window_aggregate();
        if (have_prev_fuse_means) {
          double shift_sum = 0.0, shift_max = 0.0;
          size_t n_common = 0, n_new = 0, n_gone = 0;
          for (const auto& [voxel, gaussian] : current_aggregate) {
            const auto it = prev_fuse_means.find(voxel);
            if (it == prev_fuse_means.end()) {
              ++n_new;
              continue;
            }
            const double shift = (gaussian.mean - it->second).norm();
            shift_sum += shift;
            shift_max = std::max(shift_max, shift);
            ++n_common;
          }
          for (const auto& [voxel, mean] : prev_fuse_means) {
            if (current_aggregate.find(voxel) == current_aggregate.end()) {
              ++n_gone;
            }
          }
          if (n_common > 0) {
            std::cerr << "[DBG-TARGETSHIFT] call=" << this_call_index << " outer=" << outer
                      << " n_common=" << n_common << " n_new=" << n_new << " n_gone=" << n_gone
                      << " shift_mean=" << (shift_sum / static_cast<double>(n_common)) << " shift_max=" << shift_max
                      << "\n";
          }
        }
        prev_fuse_means.clear();
        for (const auto& [voxel, gaussian] : current_aggregate) {
          prev_fuse_means.emplace(voxel, gaussian.mean);
        }
        have_prev_fuse_means = true;
      }

      // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): does the raw information
      // (inverse covariance) magnitude feeding H grow as more scans overlap a voxel (i.e. as
      // window_size grows)? A fixed LM damping calibrated against a "typical" information scale at
      // one window_size could become disproportionately weak once information grows past it,
      // letting bigger, less-controlled steps through -- exactly DMSA's own reasoning for using a
      // near-zero damping (1e-5) plus a real cost-verified line search instead of relying on a fixed
      // damping constant. Logged once per outer iteration where the fuse ran, as max/mean of
      // target_information's trace over every residual term built this call. Remove once root-caused.
      {
        double info_trace_sum = 0.0, info_trace_max = 0.0;
        size_t n_info = 0;
        for (const auto& terms : per_scan_residual_terms) {
          for (const auto& term : terms) {
            const double tr = term.target_information.trace();
            info_trace_sum += tr;
            info_trace_max = std::max(info_trace_max, tr);
            ++n_info;
          }
        }
        if (n_info > 0) {
          std::cerr << "[DBG-INFOSCALE] call=" << this_call_index << " n_terms=" << n_info
                    << " info_trace_mean=" << (info_trace_sum / static_cast<double>(n_info))
                    << " info_trace_max=" << info_trace_max << "\n";
        }
      }
    }

    // Task 50 IMU-factor follow-up: build/refresh this outer iteration's IMU regularization terms.
    // Both neighbors' poses are taken AT THE START of this outer iteration (poses_before_outer,
    // already tracked for the outer-step convergence check below) and held fixed for every scan's
    // inner loop this iteration -- the same Gauss-Seidel-style "fixed target, current pose"
    // treatment the point-vs-map residuals already use, just refreshed every iteration instead of
    // only at rebin. Task 53 follow-up: the actual per-scan construction is now
    // build_imu_factors_for_scan() (windowed_optimizer.hpp), extracted so the two-stage
    // alternating optimizer's Stage A can reuse it verbatim.
    if (config.imu_translation_weight > 0.0 || config.imu_rotation_weight > 0.0) {
      SCOPED_PROFILER("WindowedOptimizer::imu_factor_build");
      for (size_t i = 0; i < n; ++i) {
        build_imu_factors_for_scan(i, scans, poses_before_outer, config.imu_translation_weight,
                                   config.imu_rotation_weight, per_scan_imu_translation_terms[i],
                                   per_scan_imu_rotation_factors[i]);
      }
    }

    {
      SCOPED_PROFILER("WindowedOptimizer::inner_solve_parallel");
      tbb::parallel_for(tbb::blocked_range<size_t>(0, n), [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i < r.end(); ++i) {
          solve_scan_inner_loop(scans[i], per_scan_residual_terms[i], per_scan_imu_translation_terms[i],
                                per_scan_imu_rotation_factors[i], config);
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
    // itself checks), further outer iterations would just re-fuse targets against essentially
    // unchanged poses -- pure wasted compute.
    double max_outer_step = 0.0;
    for (size_t i = 0; i < n; ++i) {
      max_outer_step = std::max(max_outer_step, (poses_before_outer[i].inverse() * scans[i].pose).log().norm());
    }

    // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): per-outer-iteration total
    // window cost + max pose step, to see directly whether cost decreases monotonically (healthy GN
    // behavior) or oscillates/explodes once the optimization starts corrupting -- unlike the
    // first-vs-last [DBG-COSTDELTA] snapshot below (which only sees the net effect of a whole call),
    // this logs every single outer iteration. Recomputes compute_voxel_cost() an extra time per outer
    // iteration (already paid once at call start/end) -- acceptable overhead for a diagnostic-only
    // run. Remove once root-caused.
    {
      const auto voxel_cost_this_iter = compute_voxel_cost();
      double total_cost = 0.0;
      for (const auto& [voxel, cost] : voxel_cost_this_iter) {
        total_cost += cost;
      }
      std::cerr << "[DBG-ITERCOST] call=" << this_call_index << " outer=" << outer
                << " n_voxels=" << voxel_cost_this_iter.size() << " total_cost=" << total_cost
                << " max_outer_step=" << max_outer_step << "\n";
    }

    if (max_outer_step < config.convergence_criterion) {
      break;
    }
  }

  // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): first-vs-last comparison,
  // matching voxel_cost_at_start above -- for every voxel present at both the start and the end of
  // this call, count how many had their total residual cost DECREASE (the optimizer genuinely
  // improved that voxel's fit) vs. INCREASE vs. stayed exactly the same, and the average magnitude of
  // change for each group. Remove once root-caused.
  {
    const std::unordered_map<Eigen::Vector3i, double, cio_lio::map::VoxelHash> voxel_cost_at_end = compute_voxel_cost();
    // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): fed to
    // MultiScanWindow::set_voxel_cost_intensity_map() below, so windowed_online_node.cpp's
    // publish_window_points() can visualize it (intensity 1.0 = cost improved this call, 0.0 = cost
    // worsened, 0.5 = unchanged) -- see that method's doc comment for the exact convention.
    std::unordered_map<Eigen::Vector3i, float, cio_lio::map::VoxelHash> intensity_map;
    size_t n_increased = 0, n_decreased = 0, n_unchanged = 0, n_total = 0;
    double increase_sum = 0.0, decrease_sum = 0.0;

    // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): dump every individual
    // voxel's SIGNED cost delta (positive = cost decreased/improved, negative = increased/worsened,
    // matching the intensity_map convention below) to a plain file -- for a histogram plot of the
    // actual distribution, not just the per-cycle mean/median already logged via [DBG-COSTDELTA].
    // Limited to the first kDumpCalls solve_window() calls (a single call already has thousands of
    // voxels, plenty for a representative distribution) to avoid unbounded file growth over a long
    // run. Remove once root-caused.
    static int debug_dump_calls_remaining = 15;
    std::ofstream dump_file;
    if (debug_dump_calls_remaining > 0) {
      dump_file.open("/tmp/voxel_cost_deltas_raw.txt", std::ios::app);
      --debug_dump_calls_remaining;
    }

    for (const auto& [coord, cost_end] : voxel_cost_at_end) {
      const auto it = voxel_cost_at_start.find(coord);
      if (it == voxel_cost_at_start.end()) {
        continue; // voxel wasn't present (or gated out) at the start -- no baseline to compare
      }
      ++n_total;
      const double signed_delta = it->second - cost_end; // positive = improved
      if (dump_file.is_open()) {
        dump_file << signed_delta << "\n";
      }
      if (cost_end > it->second) {
        ++n_increased;
        increase_sum += cost_end - it->second;
        intensity_map[coord] = 0.0F;
      } else if (cost_end < it->second) {
        ++n_decreased;
        decrease_sum += it->second - cost_end;
        intensity_map[coord] = 1.0F;
      } else {
        ++n_unchanged;
        intensity_map[coord] = 0.5F;
      }
    }
    window.set_voxel_cost_intensity_map(std::move(intensity_map));
    if (n_total > 0) {
      std::cerr << "[DBG-COSTDELTA] call=" << this_call_index << " n_total=" << n_total << " n_increased=" << n_increased
                << " n_decreased=" << n_decreased << " n_unchanged=" << n_unchanged
                << " avg_increase=" << (n_increased > 0 ? increase_sum / static_cast<double>(n_increased) : 0.0)
                << " avg_decrease=" << (n_decreased > 0 ? decrease_sum / static_cast<double>(n_decreased) : 0.0)
                << "\n";
    }
  }
}

} // namespace cio_lio::core
