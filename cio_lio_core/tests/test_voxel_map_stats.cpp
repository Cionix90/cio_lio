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

// Task 53 (two-stage alternating window/map optimizer), prerequisite plumbing: unlike
// information_from_gaussian() (deliberately floored/inverted, tested indirectly via
// solve_window()-level tests), normalized_covariance() is the FORWARD, un-floored, un-inverted
// sample covariance the Stage A/B trace-term residual needs as a source-side spread -- direct,
// from-first-principles coverage here since it has no other test exercising it yet.

#include "cio_lio_core/voxel_map_stats.hpp"
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <vector>

using cio_lio::core::normalized_covariance;
using cio_lio::map::VoxelGaussian;

namespace {

VoxelGaussian direct_welford(const std::vector<Eigen::Vector3d>& points) {
  VoxelGaussian gaussian;
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  Eigen::Matrix3d m2 = Eigen::Matrix3d::Zero();
  int count = 0;
  for (const auto& p : points) {
    ++count;
    const Eigen::Vector3d delta = p - mean;
    mean += delta / static_cast<double>(count);
    const Eigen::Vector3d delta2 = p - mean;
    m2 += delta * delta2.transpose();
  }
  gaussian.count = count;
  gaussian.mean = mean;
  gaussian.covariance_sum = m2;
  return gaussian;
}

} // namespace

TEST_CASE("voxel_map_stats: normalized_covariance() matches covariance_sum/(count-1) for count>=2",
          "[voxel_map_stats][task53]") {
  std::mt19937 rng(531);
  std::normal_distribution<double> dist(0.0, 0.2);
  std::vector<Eigen::Vector3d> points;
  for (int i = 0; i < 12; ++i) {
    points.emplace_back(dist(rng), dist(rng) * 3.0, dist(rng) * 0.1); // anisotropic on purpose
  }
  const VoxelGaussian gaussian = direct_welford(points);
  const Eigen::Matrix3d expected = gaussian.covariance_sum / (static_cast<double>(gaussian.count) - 1);
  REQUIRE(normalized_covariance(gaussian).isApprox(expected, 1e-9));
}

TEST_CASE("voxel_map_stats: normalized_covariance() returns Zero() for a single-point (count==1) voxel",
          "[voxel_map_stats][task53]") {
  VoxelGaussian gaussian;
  gaussian.count = 1;
  gaussian.mean = Eigen::Vector3d(1.0, 2.0, 3.0);
  gaussian.covariance_sum = Eigen::Matrix3d::Zero();
  REQUIRE(normalized_covariance(gaussian).isApprox(Eigen::Matrix3d::Zero(), 1e-12));
}

TEST_CASE("voxel_map_stats: normalized_covariance() returns Zero() for an empty (count==0) voxel",
          "[voxel_map_stats][task53]") {
  const VoxelGaussian gaussian;
  REQUIRE(normalized_covariance(gaussian).isApprox(Eigen::Matrix3d::Zero(), 1e-12));
}
