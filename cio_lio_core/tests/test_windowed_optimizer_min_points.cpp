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

// Task 47 perf refactor: min_points_per_voxel replaces the old "contributions.size() < 2"
// contributor-count heuristic with an explicit total-point-count gate, applied both to the fused
// evidence and to the leave-one-out target. Directly unit tests compute_residual_term_for_voxel()
// (extracted to windowed_optimizer.hpp specifically to make this precise, rather than inferring
// behavior from solve_window()'s aggregate pose-convergence output).

#include "cio_lio_core/windowed_optimizer.hpp"
#include <catch2/catch_test_macros.hpp>

using cio_lio::core::compute_residual_term_for_voxel;
using cio_lio::core::WorldVoxelCache;
using cio_lio::map::VoxelGaussian;

namespace {
VoxelGaussian gaussian_with_count(int count) {
  VoxelGaussian g;
  g.mean = Eigen::Vector3d(1.0, 2.0, 3.0);
  g.covariance_sum = Eigen::Matrix3d::Identity();
  g.count = count;
  return g;
}

WorldVoxelCache cache_with_count(int count) {
  return WorldVoxelCache{Eigen::Vector3d(0.1, 0.2, 0.3), gaussian_with_count(count)};
}
} // namespace

TEST_CASE("compute_residual_term_for_voxel: below-threshold fused evidence (no map aggregate) "
          "yields no residual term",
          "[windowed_optimizer][task47]") {
  const WorldVoxelCache cached = cache_with_count(1);
  const VoxelGaussian window_total = gaussian_with_count(1); // total fused evidence: 1 point
  const auto term = compute_residual_term_for_voxel(cached, window_total, std::nullopt, /*min_points_per_voxel=*/2);
  REQUIRE_FALSE(term.has_value());
}

TEST_CASE("compute_residual_term_for_voxel: at-threshold fused evidence but below-threshold "
          "leave-one-out target yields no residual term",
          "[windowed_optimizer][task47]") {
  // window_total already includes `cached`'s own contribution (matching solve_window()'s real
  // usage, where window.window_aggregate() sums every in-window scan's world_cache including this
  // one) -- so a window_total of count=2 with cached.world.count=1 leaves exactly 1 point after
  // leave_one_out(), below min_points_per_voxel=2.
  const WorldVoxelCache cached = cache_with_count(1);
  const VoxelGaussian window_total = gaussian_with_count(2);
  const auto term = compute_residual_term_for_voxel(cached, window_total, std::nullopt, /*min_points_per_voxel=*/2);
  REQUIRE_FALSE(term.has_value());
}

TEST_CASE("compute_residual_term_for_voxel: at-threshold fused evidence AND at-threshold "
          "leave-one-out target yields a residual term",
          "[windowed_optimizer][task47]") {
  const WorldVoxelCache cached = cache_with_count(1);
  const VoxelGaussian window_total = gaussian_with_count(3); // leave_one_out leaves count=2
  const auto term = compute_residual_term_for_voxel(cached, window_total, std::nullopt, /*min_points_per_voxel=*/2);
  REQUIRE(term.has_value());
  REQUIRE(term->mean_local.isApprox(cached.mean_local));
}

TEST_CASE("compute_residual_term_for_voxel: a map aggregate can push otherwise-below-threshold "
          "window evidence over the threshold",
          "[windowed_optimizer][task47]") {
  const WorldVoxelCache cached = cache_with_count(1);
  const VoxelGaussian window_total = gaussian_with_count(1); // window alone: below threshold
  const VoxelGaussian map_aggregate = gaussian_with_count(2);
  const auto term = compute_residual_term_for_voxel(cached, window_total, map_aggregate, /*min_points_per_voxel=*/2);
  REQUIRE(term.has_value()); // fused_all.count = 1+2 = 3 >= 2, leave_one_out leaves 3-1 = 2 >= 2
}

TEST_CASE("compute_residual_term_for_voxel: min_points_per_voxel=1 reproduces the old "
          "\"target.count > 0\" gate (any nonzero remainder is usable)",
          "[windowed_optimizer][task47]") {
  const WorldVoxelCache cached = cache_with_count(1);
  const VoxelGaussian window_total = gaussian_with_count(2); // leave_one_out leaves count=1
  const auto term = compute_residual_term_for_voxel(cached, window_total, std::nullopt, /*min_points_per_voxel=*/1);
  REQUIRE(term.has_value());
}
