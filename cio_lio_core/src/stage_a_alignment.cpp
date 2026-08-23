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
#include "cio_lio_core/voxel_map_stats.hpp"
#include <unordered_map>
#include <vector>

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

StageAResult compute_stage_a(const MultiScanWindow& window, int min_contributors,
                             double imu_translation_weight, double imu_rotation_weight) {
  const auto& scans = window.scans();
  const size_t n = scans.size();
  StageAResult result;
  if (n < 2) {
    return result; // nothing to align against -- H/b stay empty, cost 0
  }
  const size_t dim = 6 * (n - 1);
  result.H = Eigen::MatrixXd::Zero(dim, dim);
  result.b = Eigen::VectorXd::Zero(dim);

  // Transient per-scan-per-voxel LOCAL Gaussian: group each scan's own points sharing a voxel.
  // Recomputed fresh every call (see this function's doc comment) -- not persisted on WindowScan.
  std::vector<std::unordered_map<Eigen::Vector3i, cio_lio::map::VoxelGaussian, cio_lio::map::VoxelHash>>
      per_scan_voxel(n);
  for (size_t i = 0; i < n; ++i) {
    for (const auto& pt : scans[i].points) {
      cio_lio::map::VoxelGaussian point_gaussian;
      point_gaussian.mean = pt.local;
      point_gaussian.count = 1;
      auto& entry = per_scan_voxel[i][pt.world_coord];
      entry = cio_lio::map::merge_gaussians(entry, point_gaussian);
    }
  }

  for (const auto& [coord, fused] : window.window_aggregate()) {
    // contributor_count(coord, scans), Task 53's DISTINCT-SCAN-count guard (not point count).
    std::vector<size_t> contributors;
    for (size_t i = 0; i < n; ++i) {
      if (per_scan_voxel[i].find(coord) != per_scan_voxel[i].end()) {
        contributors.push_back(i);
      }
    }
    if (contributors.size() < static_cast<size_t>(min_contributors)) {
      continue;
    }
    const Eigen::Matrix3d omega = information_from_gaussian(fused);

    for (const size_t i : contributors) {
      if (i == 0) {
        continue; // T_1 (oldest in-window scan): fixed anchor, not a free variable
      }
      const cio_lio::map::VoxelGaussian& local_gaussian = per_scan_voxel[i].at(coord);
      const Sophus::SE3d& pose = scans[i].pose;
      const Eigen::Matrix3d R = pose.rotationMatrix();
      const double n_i = static_cast<double>(local_gaussian.count);
      // Exact "raw per-point sum" decomposition (parallel-axis / bias-variance identity):
      // sum_k(x_k-m)^T*Omega*(x_k-m) = n_i*(mean-m)^T*Omega*(mean-m) + trace(Omega*covariance_sum)
      // -- the mean/quad term below is scaled by n_i, but the trace term uses covariance_sum
      // DIRECTLY (UNnormalized -- see VoxelGaussian's own doc comment), never
      // normalized_covariance()/n_i: covariance_sum already encodes the point count, so an extra
      // n_i multiplication here would double-count it. Verified exactly by
      // test_stage_equivalence.cpp against a from-scratch raw-point summation.

      Eigen::Matrix6d H_i = Eigen::Matrix6d::Zero();
      Eigen::Vector6d b_i = Eigen::Vector6d::Zero();
      const ResidualTerm term{local_gaussian.mean, fused.mean, omega};
      accumulate_residual_term(term, pose, H_i, b_i);
      H_i *= n_i;
      b_i *= n_i;

      // Trace term: gradient-only contribution to b (see this function's doc comment for why no
      // H contribution), scaled by the same implicit 0.5 convention accumulate_residual_term()'s
      // J^T*Omega*r already uses relative to the true gradient 2*J^T*Omega*r of a squared residual
      // -- NOT further scaled by n_i, per the note above.
      Eigen::Vector6d j_trace = Eigen::Vector6d::Zero();
      j_trace.tail<3>() = trace_jacobian_rotation(local_gaussian.covariance_sum, omega, R);
      b_i += 0.5 * j_trace;

      const Eigen::Vector3d residual = pose * local_gaussian.mean - fused.mean;
      const double quad = residual.transpose() * omega * residual;
      const double trace = trace_term(R, local_gaussian.covariance_sum, omega);
      result.cost += n_i * quad + trace;

      const size_t block = i - 1;
      result.H.block(6 * block, 6 * block, 6, 6) += H_i;
      result.b.segment(6 * block, 6) += b_i;
    }
  }

  if (imu_translation_weight > 0.0 || imu_rotation_weight > 0.0) {
    std::vector<Sophus::SE3d> poses_before(n);
    for (size_t i = 0; i < n; ++i) {
      poses_before[i] = scans[i].pose;
    }
    for (size_t i = 1; i < n; ++i) {
      std::vector<ResidualTerm> translation_terms;
      std::vector<ImuRotationFactor> rotation_factors;
      build_imu_factors_for_scan(i, scans, poses_before, imu_translation_weight, imu_rotation_weight,
                                 translation_terms, rotation_factors);
      Eigen::Matrix6d H_i = Eigen::Matrix6d::Zero();
      Eigen::Vector6d b_i = Eigen::Vector6d::Zero();
      for (const auto& translation_term : translation_terms) {
        accumulate_residual_term(translation_term, scans[i].pose, H_i, b_i);
      }
      for (const auto& rotation_factor : rotation_factors) {
        accumulate_imu_rotation_factor(rotation_factor, scans[i].pose, H_i, b_i);
      }
      const size_t block = i - 1;
      result.H.block(6 * block, 6 * block, 6, 6) += H_i;
      result.b.segment(6 * block, 6) += b_i;
    }
  }

  return result;
}

} // namespace cio_lio::core
