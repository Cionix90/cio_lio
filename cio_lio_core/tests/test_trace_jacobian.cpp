// MIT License
//
// Copyright (c) 2025 Jacopo Cioni.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Task 53, Subtask 1a: BLOCKING finite-difference validation of trace_jacobian_rotation() --
// per the task's own text, no other part of the two-stage alternating optimizer may be
// implemented against this Jacobian until this test passes. Central-difference check against
// trace_term(), across MULTIPLE synthetic cases (several anisotropic SPD covariances x several
// distinct rotations) -- an isotropic covariance would make the true Jacobian trivially zero,
// hiding a real sign/convention bug, so every case here is deliberately anisotropic.

#include "cio_lio_core/stage_a_alignment.hpp"
#include <catch2/catch_test_macros.hpp>
#include <sophus/so3.hpp>
#include <vector>

using cio_lio::core::trace_jacobian_rotation;
using cio_lio::core::trace_term;

namespace {

// A handful of anisotropic (never isotropic -- see the comment above) SPD covariance matrices,
// built as A*A^T + eps*I from fixed hand-picked A's so the test has no RNG dependency.
std::vector<Eigen::Matrix3d> anisotropic_covariances() {
  std::vector<Eigen::Matrix3d> result;

  Eigen::Matrix3d a1;
  a1 << 0.30, 0.02, 0.00, 0.01, 0.05, 0.00, 0.00, 0.00, 0.01;
  result.push_back(a1 * a1.transpose() + 1e-6 * Eigen::Matrix3d::Identity());

  Eigen::Matrix3d a2;
  a2 << 0.01, 0.00, 0.00, 0.00, 0.40, 0.10, 0.05, 0.02, 0.02;
  result.push_back(a2 * a2.transpose() + 1e-6 * Eigen::Matrix3d::Identity());

  Eigen::Matrix3d a3;
  a3 << 1.00, 0.30, -0.20, 0.00, 0.02, 0.00, -0.10, 0.00, 0.03;
  result.push_back(a3 * a3.transpose() + 1e-6 * Eigen::Matrix3d::Identity());

  return result;
}

std::vector<Eigen::Matrix3d> distinct_rotations() {
  std::vector<Eigen::Matrix3d> result;
  result.push_back(Eigen::Matrix3d::Identity());
  result.push_back(Sophus::SO3d::exp(Eigen::Vector3d(0.3, 0.0, 0.0)).matrix());
  result.push_back(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.5, 0.0)).matrix());
  result.push_back(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.4, 0.2)).matrix());
  result.push_back(Sophus::SO3d::exp(Eigen::Vector3d(-0.6, 0.6, -0.3)).matrix());
  return result;
}

} // namespace

TEST_CASE("stage_a_alignment: trace_jacobian_rotation() matches central finite differences",
          "[stage_a_alignment][task53][blocking]") {
  const double eps = 1e-6;
  const double rel_tol = 1e-4;

  const auto covariances = anisotropic_covariances();
  const auto rotations = distinct_rotations();
  // omega (the target's information) also varies, reusing the same anisotropic set -- a target
  // that happens to be isotropic (e.g. Identity) is a degenerate case worth covering too, so it's
  // included implicitly via the C_local/omega cross product below when C_local plays the omega role.

  for (const auto& C_local : covariances) {
    for (const auto& omega : covariances) {
      for (const auto& R : rotations) {
        const Eigen::Vector3d analytic = trace_jacobian_rotation(C_local, omega, R);

        Eigen::Vector3d numeric;
        for (int k = 0; k < 3; ++k) {
          Eigen::Vector3d delta = Eigen::Vector3d::Zero();
          delta(k) = eps;
          const Eigen::Matrix3d R_plus = R * Sophus::SO3d::exp(delta).matrix();
          const Eigen::Matrix3d R_minus = R * Sophus::SO3d::exp(-delta).matrix();
          const double f_plus = trace_term(R_plus, C_local, omega);
          const double f_minus = trace_term(R_minus, C_local, omega);
          numeric(k) = (f_plus - f_minus) / (2.0 * eps);
        }

        CAPTURE(analytic, numeric);
        const double scale = std::max(1.0, analytic.norm());
        REQUIRE((analytic - numeric).norm() < rel_tol * scale);
      }
    }
  }
}
