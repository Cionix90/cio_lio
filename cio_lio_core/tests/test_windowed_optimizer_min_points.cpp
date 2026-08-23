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

// Task 50: min_points_per_voxel gates a POINT's residual on its voxel's fused (window + map)
// evidence, self-inclusive (Option A -- no leave-one-out at the residual level, see
// windowed_optimizer.hpp's ResidualTerm doc comment). Directly unit tests
// compute_residual_term_for_point() (extracted to windowed_optimizer.hpp specifically to make this
// precise, rather than inferring behavior from solve_window()'s aggregate pose-convergence output).
// Replaces Task 47's test_windowed_optimizer_min_points.cpp, which covered the old leave-one-out
// gate -- no longer applicable since Task 50 dropped leave-one-out from the residual.

#include "cio_lio_core/windowed_optimizer.hpp"
#include <catch2/catch_test_macros.hpp>

using cio_lio::core::compute_residual_term_for_point;
using cio_lio::map::VoxelGaussian;

namespace {
VoxelGaussian gaussian_with_count(int count) {
  VoxelGaussian g;
  g.mean = Eigen::Vector3d(1.0, 2.0, 3.0);
  g.covariance_sum = Eigen::Matrix3d::Identity();
  g.count = count;
  return g;
}
} // namespace

TEST_CASE("compute_residual_term_for_point: below-threshold fused evidence (no map aggregate) "
          "yields no residual term",
          "[windowed_optimizer][task50]") {
  const Eigen::Vector3d point_local(0.1, 0.2, 0.3);
  const VoxelGaussian window_total = gaussian_with_count(1); // total fused evidence: 1 point
  const auto term = compute_residual_term_for_point(point_local, window_total, std::nullopt, /*min_points_per_voxel=*/2);
  REQUIRE_FALSE(term.has_value());
}

TEST_CASE("compute_residual_term_for_point: at-threshold fused evidence yields a residual term "
          "against the SELF-INCLUSIVE fused mean (no leave-one-out)",
          "[windowed_optimizer][task50]") {
  const Eigen::Vector3d point_local(0.1, 0.2, 0.3);
  const VoxelGaussian window_total = gaussian_with_count(2); // includes this point's own contribution
  const auto term = compute_residual_term_for_point(point_local, window_total, std::nullopt, /*min_points_per_voxel=*/2);
  REQUIRE(term.has_value());
  REQUIRE(term->point_local.isApprox(point_local));
  REQUIRE(term->target_mean.isApprox(window_total.mean)); // self-inclusive: no subtraction happened
}

TEST_CASE("compute_residual_term_for_point: a map aggregate can push otherwise-below-threshold "
          "window evidence over the threshold",
          "[windowed_optimizer][task50]") {
  const Eigen::Vector3d point_local(0.1, 0.2, 0.3);
  const VoxelGaussian window_total = gaussian_with_count(1); // window alone: below threshold
  const VoxelGaussian map_aggregate = gaussian_with_count(2);
  const auto term = compute_residual_term_for_point(point_local, window_total, map_aggregate, /*min_points_per_voxel=*/2);
  REQUIRE(term.has_value()); // fused_all.count = 1+2 = 3 >= 2
}

TEST_CASE("compute_residual_term_for_point: min_points_per_voxel=1 admits even a single-point voxel",
          "[windowed_optimizer][task50]") {
  const Eigen::Vector3d point_local(0.1, 0.2, 0.3);
  const VoxelGaussian window_total = gaussian_with_count(1);
  const auto term = compute_residual_term_for_point(point_local, window_total, std::nullopt, /*min_points_per_voxel=*/1);
  REQUIRE(term.has_value());
}
