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

// Task 47 (multi-scan windowed registration), Validation Test 1: fuse()/leave_one_out() must be
// numerically identical (within tolerance) to computing the mean/covariance directly from the raw
// points of the sources involved -- both "fuse everything" and "fuse everything except one source"
// (the leave-one-out case actually used by the windowed optimizer's residual).

#include "cio_lio_core/voxel_map_stats.hpp"
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <vector>

using cio_lio::core::fuse;
using cio_lio::core::leave_one_out;
using cio_lio::core::transform_to_world;
using cio_lio::core::update_running_stats;
using cio_lio::core::VoxelLocalStats;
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

TEST_CASE("voxel_map_stats: transform_to_world() matches directly transforming raw points then Welford",
          "[voxel_map_stats][task47]") {
  const auto raw_points = random_cluster(40, Eigen::Vector3d(0.5, 0.5, 0.5), 1.0, /*seed=*/470);
  VoxelLocalStats local;
  for (const auto& p : raw_points) {
    update_running_stats(local, p);
  }

  const Sophus::SE3d pose = Sophus::SE3d(Eigen::Quaterniond(0.9, 0.1, 0.2, 0.05).normalized(),
                                         Eigen::Vector3d(3.0, -1.5, 0.7));
  const VoxelGaussian world = transform_to_world(local, pose);

  std::vector<Eigen::Vector3d> transformed;
  transformed.reserve(raw_points.size());
  for (const auto& p : raw_points) {
    transformed.push_back(pose * p);
  }
  const VoxelGaussian reference = direct_welford(transformed);

  REQUIRE(world.count == reference.count);
  REQUIRE(world.mean.isApprox(reference.mean, 1e-9));
  REQUIRE(world.covariance_sum.isApprox(reference.covariance_sum, 1e-9));
}

TEST_CASE("voxel_map_stats: fuse() of K sources matches a single Welford pass over all their points",
          "[voxel_map_stats][task47]") {
  const std::vector<std::vector<Eigen::Vector3d>> source_points = {
      random_cluster(20, Eigen::Vector3d::Zero(), 0.3, 471),
      random_cluster(15, Eigen::Vector3d(0.05, -0.05, 0.02), 0.3, 472),
      random_cluster(25, Eigen::Vector3d(-0.03, 0.04, -0.01), 0.3, 473),
      random_cluster(10, Eigen::Vector3d(0.02, 0.02, 0.02), 0.3, 474),
  };

  std::vector<VoxelGaussian> sources;
  std::vector<Eigen::Vector3d> all_points;
  for (const auto& points : source_points) {
    sources.push_back(direct_welford(points));
    all_points.insert(all_points.end(), points.begin(), points.end());
  }

  const VoxelGaussian fused = fuse(sources);
  const VoxelGaussian reference = direct_welford(all_points);

  REQUIRE(fused.count == reference.count);
  REQUIRE(fused.mean.isApprox(reference.mean, 1e-9));
  REQUIRE(fused.covariance_sum.isApprox(reference.covariance_sum, 1e-9));
}

TEST_CASE("voxel_map_stats: leave_one_out() matches a direct Welford pass over all-but-one source's points",
          "[voxel_map_stats][task47]") {
  const std::vector<std::vector<Eigen::Vector3d>> source_points = {
      random_cluster(20, Eigen::Vector3d::Zero(), 0.3, 475),
      random_cluster(15, Eigen::Vector3d(0.05, -0.05, 0.02), 0.3, 476),
      random_cluster(25, Eigen::Vector3d(-0.03, 0.04, -0.01), 0.3, 477),
      random_cluster(10, Eigen::Vector3d(0.02, 0.02, 0.02), 0.3, 478),
  };

  std::vector<VoxelGaussian> sources;
  for (const auto& points : source_points) {
    sources.push_back(direct_welford(points));
  }
  const VoxelGaussian fused_all = fuse(sources);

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
          "[voxel_map_stats][task47]") {
  const auto points = random_cluster(20, Eigen::Vector3d::Zero(), 0.3, 479);
  const VoxelGaussian only_source = direct_welford(points);
  const VoxelGaussian remaining = leave_one_out(only_source, only_source);
  REQUIRE(remaining.count == 0);
}
