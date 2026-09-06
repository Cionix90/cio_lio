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

// Task 47 (multi-scan windowed registration), Validation Test 1 (Task 50: trimmed to
// leave_one_out() only -- fuse()/transform_to_world()/VoxelLocalStats/update_running_stats/
// refresh_world_cache() no longer exist, replaced by MultiScanWindow's direct per-point
// merge_gaussians()/leave_one_out() maintenance of window_aggregate_, covered by
// test_window_aggregate.cpp instead). leave_one_out() itself is unchanged by Task 50 -- still used,
// just for window_aggregate_ maintenance rather than building the optimizer's residual target (see
// windowed_optimizer.hpp's ResidualTerm doc comment) -- so its correctness still needs its own
// direct, from-first-principles check: it must be numerically identical (within tolerance) to
// computing the mean/covariance directly from the raw points of all-sources-but-one.

#include "cio_lio_core/voxel_map_stats.hpp"
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <vector>

using cio_lio::core::leave_one_out;
using cio_lio::map::VoxelGaussian;

namespace {

VoxelGaussian direct_welford(const std::vector<Eigen::Vector3d>& points) {
  VoxelGaussian gaussian;
  for (const auto& p : points) {
    ++gaussian.count;
    const Eigen::Vector3d delta = p - gaussian.mean;
    gaussian.mean += delta / static_cast<double>(gaussian.count);
    const Eigen::Vector3d delta2 = p - gaussian.mean;
    gaussian.covariance_sum += delta * delta2.transpose();
  }
  return gaussian;
}

std::vector<Eigen::Vector3d> random_cluster(size_t n, const Eigen::Vector3d& center, double extent,
                                            unsigned int seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dist(-extent, extent);
  std::vector<Eigen::Vector3d> points;
  points.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    points.emplace_back(center + Eigen::Vector3d(dist(rng), dist(rng), dist(rng)));
  }
  return points;
}

} // namespace

TEST_CASE("voxel_map_stats: leave_one_out() matches a direct Welford pass over all-but-one source's points",
          "[voxel_map_stats][task47][task50]") {
  const std::vector<std::vector<Eigen::Vector3d>> source_points = {
      random_cluster(20, Eigen::Vector3d::Zero(), 0.3, 475),
      random_cluster(15, Eigen::Vector3d(0.05, -0.05, 0.02), 0.3, 476),
      random_cluster(25, Eigen::Vector3d(-0.03, 0.04, -0.01), 0.3, 477),
      random_cluster(10, Eigen::Vector3d(0.02, 0.02, 0.02), 0.3, 478),
  };

  std::vector<VoxelGaussian> sources;
  VoxelGaussian fused_all;
  for (const auto& points : source_points) {
    const VoxelGaussian source = direct_welford(points);
    sources.push_back(source);
    fused_all = cio_lio::map::merge_gaussians(fused_all, source);
  }

  for (size_t excluded_index = 0; excluded_index < source_points.size(); ++excluded_index) {
    const VoxelGaussian remaining = leave_one_out(fused_all, sources[excluded_index]);

    std::vector<Eigen::Vector3d> all_but_excluded;
    for (size_t i = 0; i < source_points.size(); ++i) {
      if (i == excluded_index) {
        continue;
      }
      all_but_excluded.insert(all_but_excluded.end(), source_points[i].begin(), source_points[i].end());
    }
    const VoxelGaussian reference = direct_welford(all_but_excluded);

    REQUIRE(remaining.count == reference.count);
    REQUIRE(remaining.mean.isApprox(reference.mean, 1e-9));
    REQUIRE(remaining.covariance_sum.isApprox(reference.covariance_sum, 1e-9));
  }
}

TEST_CASE("voxel_map_stats: leave_one_out() returns an empty aggregate when the excluded source is the only one",
          "[voxel_map_stats][task47][task50]") {
  const auto points = random_cluster(20, Eigen::Vector3d::Zero(), 0.3, 479);
  const VoxelGaussian only_source = direct_welford(points);
  const VoxelGaussian remaining = leave_one_out(only_source, only_source);
  REQUIRE(remaining.count == 0);
}

TEST_CASE("voxel_map_stats: leave_one_out() correctly removes a single degenerate (count=1) point "
          "Gaussian -- Task 50's per-point maintenance case",
          "[voxel_map_stats][task50]") {
  // Task 50's window_aggregate_ maintenance leaves out ONE POINT at a time (not a whole scan's
  // worth of points, as Task 47's per-scan leave-one-out did) -- verify this degenerate case
  // (excluded.count == 1, covariance_sum == 0) is handled correctly, matching a direct Welford pass
  // over every point except the removed one.
  const auto points = random_cluster(30, Eigen::Vector3d(1.0, -2.0, 0.5), 0.5, 480);
  const VoxelGaussian fused_all = direct_welford(points);

  for (size_t excluded_index = 0; excluded_index < points.size(); ++excluded_index) {
    const VoxelGaussian excluded_point{points[excluded_index], Eigen::Matrix3d::Zero(), 1};
    const VoxelGaussian remaining = leave_one_out(fused_all, excluded_point);

    std::vector<Eigen::Vector3d> all_but_excluded;
    for (size_t i = 0; i < points.size(); ++i) {
      if (i != excluded_index) {
        all_but_excluded.push_back(points[i]);
      }
    }
    const VoxelGaussian reference = direct_welford(all_but_excluded);

    REQUIRE(remaining.count == reference.count);
    REQUIRE(remaining.mean.isApprox(reference.mean, 1e-9));
    REQUIRE(remaining.covariance_sum.isApprox(reference.covariance_sum, 1e-9));
  }
}
