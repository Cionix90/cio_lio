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
#include "cio_lio_core/windowed_optimizer.hpp"

namespace cio_lio::core {

/** Task 53, Stage B's H/b/cost -- always exactly 6x6/6x1 (ONE rigid transform delta_T for the whole
 *  window, not per-scan). */
struct StageBResult {
  Eigen::Matrix6d H = Eigen::Matrix6d::Zero();
  Eigen::Vector6d b = Eigen::Vector6d::Zero();
  double cost = 0.0;
};

/** Task 53, Stage B: aligns the ENTIRE window, as one rigid block, to the persistent map --
 *  window.window_aggregate() (treated as a single "super-scan", exactly like Stage A's
 *  window-internal target: no new computation needed, it's already the fusion of every in-window
 *  point) against window.persistent_map()'s own per-voxel evidence, via the single 6-DoF variable
 *  `delta_T` (applied as `delta_T * window_fused.mean`, RIGHT-perturbation convention matching
 *  Stage A/the windowed optimizer: `delta_T <- delta_T * Exp(dx)`). A voxel needs a persistent-map
 *  aggregate with at least `min_map_points` points to be used (mirrors
 *  WindowedOptimizerConfig::min_points_per_voxel's philosophy, applied here to the MAP side only --
 *  Stage B has no window-side "too few contributors" concept, since window_aggregate() already
 *  represents every in-window point at that voxel).
 *
 *  Residual/cost decomposition is IDENTICAL in structure to compute_stage_a()'s per-voxel term (see
 *  its doc comment for the exact parallel-axis derivation and why the trace term uses RAW
 *  covariance_sum, never normalized_covariance()) -- reuses accumulate_residual_term() for the
 *  quad/mean term (scaled by the voxel's total window-side point count) and trace_term()/
 *  trace_jacobian_rotation() (Phase 2, unmodified -- the trace term's derivation doesn't care
 *  whether the rotated covariance comes from one scan or the whole window's fusion) for the
 *  covariance-mismatch term, contributing to `b` only (gradient, same 0.5-scaled convention). */
StageBResult compute_stage_b(const MultiScanWindow& window, const Sophus::SE3d& delta_T, int min_map_points);

} // namespace cio_lio::core
