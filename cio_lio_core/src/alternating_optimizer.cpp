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

#include "cio_lio_core/alternating_optimizer.hpp"
#include "cio_lio_core/profiler.hpp"
#include <algorithm>
#include <cmath>

namespace cio_lio::core {

namespace {

/** Applies Stage A's solved step to every variable scan (i=1..n-1) and folds it into
 *  cumulative_delta via accumulate_pose_delta() -- the SAME right-perturbation update
 *  solve_scan_inner_loop() itself uses (`pose <- pose * Exp(dx)`), since Stage A's Jacobian
 *  (accumulate_residual_term(), reused verbatim) was derived under exactly that convention. */
double apply_stage_a_step(std::deque<WindowScan>& scans, const Eigen::VectorXd& delta_xi_a) {
  const size_t n = scans.size();
  for (size_t i = 1; i < n; ++i) {
    const size_t block = i - 1;
    const Eigen::Vector6d dx = delta_xi_a.segment(6 * block, 6);
    scans[i].pose = scans[i].pose * Sophus::SE3d::exp(dx);
    accumulate_pose_delta(scans[i], dx);
  }
  return delta_xi_a.norm();
}

/** Applies Stage B's solved step to EVERY scan (including the oldest, index 0 -- Stage B has no
 *  fixed anchor, it shifts the whole window as one rigid block) and folds the INDUCED right-tangent
 *  perturbation into each scan's cumulative_delta -- see optimize_window_alternating()'s doc
 *  comment, correction 2. `step` is a WORLD-frame correction (delta_T acts on
 *  window.window_aggregate()'s already-world-frame per-voxel means, see compute_stage_b()'s doc
 *  comment), so it is applied to each scan's pose via LEFT multiply (`pose <- step * pose`), NOT
 *  the right-multiply convention Stage A/the point-residual Jacobians use for LOCAL-frame
 *  perturbations -- these are two different physical quantities (a world-frame rigid correction vs.
 *  a per-scan body-frame pose update), not a convention inconsistency. */
double apply_stage_b_step(std::deque<WindowScan>& scans, const Sophus::SE3d& step) {
  for (auto& scan : scans) {
    const Sophus::SE3d pose_before = scan.pose;
    scan.pose = step * scan.pose;
    const Eigen::Vector6d induced_dx = (pose_before.inverse() * step * pose_before).log();
    accumulate_pose_delta(scan, induced_dx);
  }
  return step.log().norm();
}

} // namespace

void optimize_window_alternating(MultiScanWindow& window, const AlternatingOptimizerConfig& config,
                                 AlternatingOptimizerState& state) {
  if (window.size() == 0) {
    return;
  }

  for (size_t outer = 0; outer < config.max_outer_iterations; ++outer) {
    {
      SCOPED_PROFILER("AlternatingOptimizer::rebin");
      window.rebin_stale_scans();
    }

    // Oscillation mitigation: consecutive non-decreasing outer iterations multiply the LM damping
    // actually applied this iteration -- see AlternatingOptimizerConfig's doc comment.
    const double damping = config.levenberg_marquardt_damping *
                           std::min(std::pow(config.damping_multiplier_step, state.consecutive_non_decrease),
                                    config.max_damping_multiplier);

    StageAResult stage_a;
    {
      SCOPED_PROFILER("AlternatingOptimizer::stage_a_build");
      stage_a =
          compute_stage_a(window, config.min_contributors, config.imu_translation_weight, config.imu_rotation_weight);
    }
    // Correction 1 (see optimize_window_alternating()'s doc comment): always identity, never
    // state.window_transform -- every scan's pose already reflects every prior Stage B step
    // directly, so re-applying the cumulative transform here would double-count it.
    StageBResult stage_b;
    {
      SCOPED_PROFILER("AlternatingOptimizer::stage_b_build");
      stage_b = compute_stage_b(window, Sophus::SE3d(), config.min_map_points);
    }

    const double combined_cost = stage_a.cost + stage_b.cost;
    if (combined_cost >= state.prev_combined_cost) {
      ++state.consecutive_non_decrease;
    } else {
      state.consecutive_non_decrease = 0;
    }
    state.prev_combined_cost = combined_cost;

    double stage_a_step_norm = 0.0;
    if (stage_a.H.rows() > 0) {
      Eigen::MatrixXd H_damped = stage_a.H;
      H_damped.diagonal().array() += damping;
      const Eigen::VectorXd delta_xi_a = H_damped.ldlt().solve(-stage_a.b);
      stage_a_step_norm = apply_stage_a_step(window.scans(), delta_xi_a);
    }

    Eigen::Matrix6d H_b_damped = stage_b.H;
    H_b_damped.diagonal().array() += damping;
    const Eigen::Vector6d delta_xi_b = H_b_damped.ldlt().solve(-stage_b.b);
    const Sophus::SE3d step = Sophus::SE3d::exp(delta_xi_b);
    state.window_transform = step * state.window_transform; // reporting/diagnostic accumulator only
    const double stage_b_step_norm = apply_stage_b_step(window.scans(), step);

    if (stage_a_step_norm < config.convergence_criterion && stage_b_step_norm < config.convergence_criterion) {
      break;
    }
  }
}

} // namespace cio_lio::core
