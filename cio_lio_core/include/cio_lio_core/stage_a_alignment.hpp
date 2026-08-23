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
#include "cio_lio_core/windowed_optimizer.hpp"
#include <Eigen/Dense>

namespace cio_lio::core {

/** Task 53 (two-stage alternating window/map optimizer), Stage A: aligns the window's own n scans
 *  against each other only (window.window_aggregate(), no persistent-map data), oldest scan fixed
 *  as anchor. This file currently implements only the Gaussian-to-Gaussian TRACE-term residual and
 *  its Jacobian (Subtask 1a) -- the full compute_stage_a() (residual accumulation, per-voxel
 *  contributor grouping, H/b assembly) is added in a later phase, once this term's Jacobian is
 *  validated (see test_trace_jacobian.cpp, blocking per the task's own requirement).
 *
 *  Perturbation convention (matches windowed_optimizer.cpp's accumulate_residual_term(), the
 *  already-validated RIGHT/body-frame fix for this codebase's numerical-conditioning bug): poses
 *  update as `pose <- pose * Exp(dx)`, dx = [dv(0:3), dw(3:6)] (translation-first, matching
 *  Sophus::SE3d::exp()'s own tangent-vector layout and accumulate_pose_delta()'s documented
 *  convention) -- NOT `Exp(dx) * pose` (left/world-frame), which is what Task 53's own TASK.md
 *  pseudocode assumes for this term. The trace-term Jacobian below is re-derived from scratch under
 *  the right-perturbation convention, not copied from the task text. */

/** The Gaussian-to-Gaussian covariance-mismatch cost term: trace(Omega * R * C_local * R^T), where
 *  C_local is a source's own LOCAL (un-transformed) covariance and Omega is the target's
 *  information (inverse covariance). Symmetric in nature (a KL/Bhattacharyya-style covariance
 *  penalty complementing the ordinary mean-residual quadratic term), independent of translation --
 *  purely a function of rotation. */
double trace_term(const Eigen::Matrix3d& R, const Eigen::Matrix3d& C_local, const Eigen::Matrix3d& omega);

/** Derivative of trace_term() with respect to the RIGHT-perturbation rotation tangent `dw` (i.e.
 *  R_new = R * Exp(dw)), evaluated at dw=0. Derivation: with M = R^T*omega*R,
 *  d(trace(omega*R_new*C_local*R_new^T))/d(dw)|_0 = trace(hat(dw) * (C_local*M - M*C_local))
 *  (cyclic trace permutation), and since C_local*M-M*C_local is antisymmetric (commutator of two
 *  symmetric matrices), trace(hat(dw)*X) = dw . vee(X^T - X) = -2 * dw . vee(X) for antisymmetric X
 *  -- giving the closed form `-2 * vee_antisymmetric(C_local*M - M*C_local)` below. Validated
 *  numerically by test_trace_jacobian.cpp (finite differences, multiple random SPD covariances and
 *  rotations) before being trusted in any solve -- do not modify this function's sign/factor without
 *  re-running that test. */
Eigen::Vector3d trace_jacobian_rotation(const Eigen::Matrix3d& C_local, const Eigen::Matrix3d& omega,
                                        const Eigen::Matrix3d& R);

/** Task 53, Stage A's H/b/cost -- dimension 6*(n-1) (the oldest in-window scan, index 0, is a
 *  FIXED anchor, not a free variable; variable block `i-1` corresponds to scans[i], i=1..n-1). If
 *  `n < 2` (nothing to align against), H/b are default-constructed (empty) and cost is 0. */
struct StageAResult {
  Eigen::MatrixXd H;
  Eigen::VectorXd b;
  double cost = 0.0;
};

/** Task 53, Stage A: aligns the window's own n scans against each other (window.window_aggregate()
 *  only -- no persistent-map data, that's Stage B's job), oldest scan (index 0) held fixed as
 *  anchor. Per voxel, groups each contributing scan's OWN points sharing that voxel into a
 *  transient per-scan-per-voxel LOCAL Gaussian (Task 50 replaced the persistent per-scan-per-voxel
 *  VoxelLocalStats Task 47 used to have -- this recomputes the equivalent transiently from
 *  WindowScan::points, once per call, rather than reintroducing persistent state); a voxel needs
 *  contributions from at least `min_contributors` DISTINCT scans to be used at all (Task 53's
 *  replacement for Task 47's mandatory leave-one-out correction -- see TASK.md's Task 53 entry and
 *  the cross-reference note on Task 47's own leave-one-out requirement). Each contributing scan's
 *  residual against the voxel's `window.window_aggregate()` fused Gaussian combines an ordinary
 *  mean-quadratic term (accumulate_residual_term(), reused verbatim, treating the scan's own local
 *  mean at that voxel as "the point", scaled by the contributor's point count n_i) with the new
 *  Gaussian-to-Gaussian trace_term()/trace_jacobian_rotation() covariance-mismatch term -- the
 *  trace term is evaluated against the contributor's RAW, UNnormalized `covariance_sum` (never
 *  normalized_covariance()/n_i), since covariance_sum already encodes the point count: this is the
 *  exact parallel-axis/bias-variance decomposition of a raw sum over that scan's individual points
 *  in this voxel, `sum_k(x_k-m)^T*Omega*(x_k-m) = n_i*(mean-m)^T*Omega*(mean-m) +
 *  trace(Omega*covariance_sum)` -- verified directly by test_stage_equivalence.cpp against a
 *  from-scratch raw-point summation. The trace term contributes to `b` only (a gradient
 *  contribution, scaled by the same implicit "half" convention accumulate_residual_term() already
 *  uses for the quad term -- see this function's .cpp definition for why), not to `H`: it has no
 *  natural Gauss-Newton (J^T*J-style) curvature of its own, and LM damping (added by the caller,
 *  not here) keeps the resulting system well-conditioned regardless. When
 *  `imu_translation_weight`/`imu_rotation_weight` are nonzero, also folds in each variable scan's
 *  IMU regularization terms against its temporal neighbors (build_imu_factors_for_scan(), same
 *  weights/semantics as WindowedOptimizerConfig's fields of the same name) -- poses are frozen at
 *  their value at the START of this call for that purpose, matching solve_window()'s own
 *  "poses_before_outer" convention. `cost` currently reflects only the point-vs-window terms, not
 *  the IMU regularization terms' own contribution -- a known simplification, revisited if Task 53's
 *  later monotonicity testing (Phase 5) shows it matters. */
StageAResult compute_stage_a(const MultiScanWindow& window, int min_contributors,
                             double imu_translation_weight, double imu_rotation_weight);

} // namespace cio_lio::core
