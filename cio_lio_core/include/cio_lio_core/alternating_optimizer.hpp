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
#include "cio_lio_core/stage_a_alignment.hpp"
#include "cio_lio_core/stage_b_alignment.hpp"
#include <limits>

namespace cio_lio::core {

/** Task 53: persists across register_scan() calls (owned by WindowedLIO when
 *  use_alternating_optimizer is enabled) -- window_transform is a REPORTING/diagnostic accumulator
 *  only (see optimize_window_alternating()'s doc comment for why it is deliberately NOT fed back
 *  into compute_stage_b() as its `delta_T` argument -- doing so would double-count a correction
 *  already baked directly into every scan's pose). consecutive_non_decrease drives the oscillation
 *  mitigation (LM damping multiplier bump). */
struct AlternatingOptimizerState {
  Sophus::SE3d window_transform;
  double prev_combined_cost = std::numeric_limits<double>::infinity();
  int consecutive_non_decrease = 0;
};

/** Task 53: tunables for optimize_window_alternating(), mirroring WindowedOptimizerConfig's
 *  fields of the same name/semantics where applicable (max_outer_iterations,
 *  imu_translation_weight/imu_rotation_weight, convergence_criterion,
 *  levenberg_marquardt_damping). min_contributors/min_map_points are Stage A/B's own leave-one-out
 *  replacement guards (see compute_stage_a()/compute_stage_b()'s doc comments).
 *  damping_multiplier_step/max_damping_multiplier drive the oscillation mitigation: each
 *  consecutive non-decreasing outer iteration multiplies the LM damping actually applied by
 *  damping_multiplier_step (capped at max_damping_multiplier), reset to 1x on the next decrease. */
struct AlternatingOptimizerConfig {
  size_t max_outer_iterations = 10;
  int min_contributors = 2;
  int min_map_points = 5;
  double imu_translation_weight = 0.0;
  double imu_rotation_weight = 0.0;
  double convergence_criterion = 1e-4;
  double levenberg_marquardt_damping = 200.0;
  double damping_multiplier_step = 2.0;
  double max_damping_multiplier = 32.0;
};

/** Task 53: the two-stage alternating window/map optimizer -- per outer iteration, selectively
 *  re-bins stale scans (MultiScanWindow::rebin_stale_scans(), same as the existing single-stage
 *  solve_window()), then runs ONE Stage A step (compute_stage_a(), applied to every scan except
 *  the fixed oldest one via accumulate_pose_delta()) followed by ONE Stage B step
 *  (compute_stage_b(), applied to every scan including the oldest one).
 *
 *  Two corrections relative to TASK.md's own Task 53 pseudocode (neither is in the task's own
 *  text -- both found and fixed during implementation, see the .cpp definition for the full
 *  reasoning):
 *  1. compute_stage_b() is always called with an IDENTITY delta_T, not
 *     `state.window_transform` -- Stage B's `step` is applied DIRECTLY to every scan's pose (not
 *     deferred through a separately-tracked running transform), so by the time the NEXT outer
 *     iteration's compute_stage_b() call reads window.window_aggregate(), every scan's pose (and
 *     therefore the aggregate's own mean) already reflects every PRIOR step -- passing the
 *     cumulative state.window_transform back in as `delta_T` would apply that correction a SECOND
 *     time. state.window_transform is kept purely as a reporting/diagnostic accumulator.
 *  2. Stage B's `step` is folded into each scan's `cumulative_delta` (via the SAME
 *     accumulate_pose_delta() Stage A uses, fed the induced RIGHT-tangent perturbation
 *     `(pose_before.inverse() * step * pose_before).log()`) -- without this, a purely
 *     Stage-B-driven drift could accumulate across many outer iterations without ever crossing
 *     rebin_threshold, silently staling both Stage A's own window-internal target and the map
 *     correspondence (window.window_aggregate()'s world_coord assignments).
 *
 *  Oscillation control: if this iteration's pre-step combined cost (stage_a.cost + stage_b.cost,
 *  evaluated at each stage's OWN pre-step pose, matching how each stage's own H/b were built) is
 *  not lower than the previous iteration's, state.consecutive_non_decrease increments and the LM
 *  damping actually applied this iteration is multiplied by
 *  config.damping_multiplier_step^consecutive_non_decrease (capped); otherwise it resets to 1x.
 *  Stops when both stages' step norm falls under config.convergence_criterion (Stage A: the full
 *  6*(n-1)-vector norm; Stage B: the 6-vector norm) -- matches the DMSA-SLAM Validation Test 4
 *  (Task 53's "T_1'-fixed"/consistency checks) convention of checking convergence jointly, not
 *  per-stage. No-op if the window is empty. */
void optimize_window_alternating(MultiScanWindow& window, const AlternatingOptimizerConfig& config,
                                 AlternatingOptimizerState& state);

} // namespace cio_lio::core
