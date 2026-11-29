// Copyright (c) 2026 Jacopo Cioni.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
// on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
// the specific language governing permissions and limitations under the License.

#include "cio_lio_map/voxel_gaussian.hpp"
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <vector>

using cio_lio::map::merge_gaussians;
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
} // namespace

TEST_CASE("merge_gaussians: combining two partial aggregates matches a single full Welford pass",
          "[voxel_gaussian]") {
  std::mt19937 rng(9);
  std::uniform_real_distribution<double> dist(-3.0, 3.0);
  std::vector<Eigen::Vector3d> points;
  for (int i = 0; i < 90; ++i) {
    points.emplace_back(dist(rng), dist(rng), dist(rng));
  }
  const std::vector<Eigen::Vector3d> part_a(points.begin(), points.begin() + 33);
  const std::vector<Eigen::Vector3d> part_b(points.begin() + 33, points.end());

  const VoxelGaussian merged = merge_gaussians(direct_welford(part_a), direct_welford(part_b));
  const VoxelGaussian reference = direct_welford(points);

  REQUIRE(merged.count == reference.count);
  REQUIRE(merged.mean.isApprox(reference.mean, 1e-9));
  REQUIRE(merged.covariance_sum.isApprox(reference.covariance_sum, 1e-9));
}

TEST_CASE("merge_gaussians: associative regardless of grouping/pairing order", "[voxel_gaussian]") {
  std::mt19937 rng(10);
  std::uniform_real_distribution<double> dist(-2.0, 2.0);
  std::vector<Eigen::Vector3d> points;
  for (int i = 0; i < 60; ++i) {
    points.emplace_back(dist(rng), dist(rng), dist(rng));
  }
  const std::vector<Eigen::Vector3d> a(points.begin(), points.begin() + 15);
  const std::vector<Eigen::Vector3d> b(points.begin() + 15, points.begin() + 30);
  const std::vector<Eigen::Vector3d> c(points.begin() + 30, points.begin() + 45);
  const std::vector<Eigen::Vector3d> d(points.begin() + 45, points.end());

  // (a merge b) merge (c merge d)
  const VoxelGaussian left_first =
      merge_gaussians(merge_gaussians(direct_welford(a), direct_welford(b)),
                       merge_gaussians(direct_welford(c), direct_welford(d)));
  // ((a merge b) merge c) merge d
  const VoxelGaussian sequential = merge_gaussians(
      merge_gaussians(merge_gaussians(direct_welford(a), direct_welford(b)), direct_welford(c)), direct_welford(d));

  REQUIRE(left_first.count == sequential.count);
  REQUIRE(left_first.mean.isApprox(sequential.mean, 1e-9));
  REQUIRE(left_first.covariance_sum.isApprox(sequential.covariance_sum, 1e-9));
}

TEST_CASE("merge_gaussians: other with count <= 0 is a no-op", "[voxel_gaussian]") {
  VoxelGaussian a;
  a.mean = Eigen::Vector3d(1.0, 2.0, 3.0);
  a.covariance_sum = Eigen::Matrix3d::Identity();
  a.count = 5;

  const VoxelGaussian empty; // count == 0
  const VoxelGaussian result = merge_gaussians(a, empty);

  REQUIRE(result.count == a.count);
  REQUIRE(result.mean.isApprox(a.mean, 1e-12));
  REQUIRE(result.covariance_sum.isApprox(a.covariance_sum, 1e-12));
}

TEST_CASE("merge_gaussians: this with count <= 0 adopts other as-is", "[voxel_gaussian]") {
  const VoxelGaussian empty;
  VoxelGaussian b;
  b.mean = Eigen::Vector3d(-1.0, 0.5, 2.0);
  b.covariance_sum = Eigen::Matrix3d::Identity() * 2.0;
  b.count = 7;

  const VoxelGaussian result = merge_gaussians(empty, b);

  REQUIRE(result.count == b.count);
  REQUIRE(result.mean.isApprox(b.mean, 1e-12));
  REQUIRE(result.covariance_sum.isApprox(b.covariance_sum, 1e-12));
}
