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

#include "cio_lio_core/stage_b_alignment.hpp"
#include "cio_lio_core/voxel_map_stats.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"

namespace cio_lio::core {

StageBResult compute_stage_b(const MultiScanWindow& window, const Sophus::SE3d& delta_T, int min_map_points) {
  StageBResult result;
  const Eigen::Matrix3d R = delta_T.rotationMatrix();

  for (const auto& [coord, window_fused] : window.window_aggregate()) {
    const Eigen::Vector3d representative = cio_lio::map::voxel_center(coord, window.voxel_size());
    const auto map_stats = window.persistent_map().get_voxel_aggregate(representative);
    if (!map_stats.has_value() || map_stats->count < min_map_points) {
      continue;
    }
    const Eigen::Matrix3d omega = information_from_gaussian(*map_stats);
    const double n_total = static_cast<double>(window_fused.count);

    // Same parallel-axis decomposition as compute_stage_a() (see its doc comment): the quad/mean
    // term is scaled by the voxel's total point count, the trace term uses RAW covariance_sum
    // directly (never normalized_covariance()/n_total -- covariance_sum already encodes the count).
    Eigen::Matrix6d H_v = Eigen::Matrix6d::Zero();
    Eigen::Vector6d b_v = Eigen::Vector6d::Zero();
    const ResidualTerm term{window_fused.mean, map_stats->mean, omega};
    accumulate_residual_term(term, delta_T, H_v, b_v);
    H_v *= n_total;
    b_v *= n_total;

    Eigen::Vector6d j_trace = Eigen::Vector6d::Zero();
    j_trace.tail<3>() = trace_jacobian_rotation(window_fused.covariance_sum, omega, R);
    b_v += 0.5 * j_trace;

    const Eigen::Vector3d residual = delta_T * window_fused.mean - map_stats->mean;
    const double quad = residual.transpose() * omega * residual;
    const double trace = trace_term(R, window_fused.covariance_sum, omega);
    result.cost += n_total * quad + trace;

    result.H += H_v;
    result.b += b_v;
  }

  return result;
}

} // namespace cio_lio::core
