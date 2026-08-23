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

#include "cio_lio_core/stage_a_alignment.hpp"

namespace cio_lio::core {

namespace {
/** vee(): the exact inverse of Sophus::SO3d::hat() for a genuinely antisymmetric input -- matches
 *  this codebase's own hat() convention (cross-checked against accumulate_residual_term()'s
 *  already-validated `-R*hat(point_local)` translation-Jacobian usage in windowed_optimizer.cpp,
 *  which relies on the identity hat(a)*b = -hat(b)*a): hat(w)(2,1)=w(0), hat(w)(0,2)=w(1),
 *  hat(w)(1,0)=w(2). For a matrix that isn't exactly antisymmetric, only its antisymmetric part
 *  contributes -- callers here always pass a genuinely antisymmetric commutator, so no symmetrizing
 *  is done here. */
Eigen::Vector3d vee_antisymmetric(const Eigen::Matrix3d& matrix) {
  return Eigen::Vector3d(matrix(2, 1), matrix(0, 2), matrix(1, 0));
}
} // namespace

double trace_term(const Eigen::Matrix3d& R, const Eigen::Matrix3d& C_local, const Eigen::Matrix3d& omega) {
  return (omega * R * C_local * R.transpose()).trace();
}

Eigen::Vector3d trace_jacobian_rotation(const Eigen::Matrix3d& C_local, const Eigen::Matrix3d& omega,
                                        const Eigen::Matrix3d& R) {
  const Eigen::Matrix3d M = R.transpose() * omega * R;
  const Eigen::Matrix3d commutator = C_local * M - M * C_local;
  return -2.0 * vee_antisymmetric(commutator);
}

} // namespace cio_lio::core
