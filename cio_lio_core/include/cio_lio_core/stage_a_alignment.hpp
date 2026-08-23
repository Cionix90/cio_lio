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

} // namespace cio_lio::core
