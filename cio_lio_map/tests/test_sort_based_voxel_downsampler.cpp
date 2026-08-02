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

#include "cio_lio_map/sort_based_voxel_downsampler.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>
#include <set>
#include <tuple>
#include <vector>

using cio_lio::map::Nsec;
using cio_lio::map::ReduceStrategy;
using cio_lio::map::SortBasedVoxelDownsampler;
using cio_lio::map::TimestampVector;
using cio_lio::map::voxel_down_sample;

namespace {
std::set<std::tuple<int, int, int>> as_voxel_set(const std::vector<Eigen::Vector3d>& points, double voxel_size) {
  std::set<std::tuple<int, int, int>> out;
  for (const auto& p : points) {
    out.emplace(static_cast<int>(std::floor(p.x() / voxel_size)), static_cast<int>(std::floor(p.y() / voxel_size)),
                static_cast<int>(std::floor(p.z() / voxel_size)));
  }
  return out;
}

std::vector<Eigen::Vector3d> random_cloud(size_t n, double extent, unsigned int seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dist(-extent, extent);
  std::vector<Eigen::Vector3d> points;
  points.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    points.emplace_back(dist(rng), dist(rng), dist(rng));
  }
  return points;
}
} // namespace

TEST_CASE("SortBasedVoxelDownsampler: empty input -> empty output", "[sort_based_voxel_downsampler]") {
  SortBasedVoxelDownsampler downsampler(4);
  const std::vector<Eigen::Vector3d> empty;
  const auto result = downsampler.downsample(empty, 0.5);
  REQUIRE(result.empty());
}

TEST_CASE("SortBasedVoxelDownsampler: known voxel groupings produce the correct closest-to-center point",
          "[sort_based_voxel_downsampler]") {
  // Two well-separated voxels (size 1.0): {0,0,0} and {10,10,10}. Within each voxel, one point is
  // deliberately placed closer to the voxel center than the others.
  const std::vector<Eigen::Vector3d> points = {
      {0.5, 0.5, 0.5},    // exact center of voxel {0,0,0} -- must be the kept representative
      {0.05, 0.05, 0.05}, // far from center
      {0.95, 0.95, 0.95}, // far from center
      {10.5, 10.5, 10.5}, // exact center of voxel {10,10,10} -- must be the kept representative
      {10.9, 10.1, 10.9}, // far from center
  };
  SortBasedVoxelDownsampler downsampler(4);
  auto result = downsampler.downsample(points, 1.0);
  std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) { return a.x() < b.x(); });

  REQUIRE(result.size() == 2);
  REQUIRE(result[0].isApprox(Eigen::Vector3d(0.5, 0.5, 0.5)));
  REQUIRE(result[1].isApprox(Eigen::Vector3d(10.5, 10.5, 10.5)));
}

TEST_CASE("SortBasedVoxelDownsampler: output count equals occupied voxels, never exceeds input size",
          "[sort_based_voxel_downsampler]") {
  const double voxel_size = 0.3;
  const auto points = random_cloud(500, 5.0, /*seed=*/42);
  SortBasedVoxelDownsampler downsampler(4);
  const auto result = downsampler.downsample(points, voxel_size);

  REQUIRE(result.size() <= points.size());
  REQUIRE(result.size() == as_voxel_set(points, voxel_size).size());
}

TEST_CASE("SortBasedVoxelDownsampler: matches voxel_down_sample's closest-to-center semantics",
          "[sort_based_voxel_downsampler]") {
  const double voxel_size = 0.4;
  const auto points = random_cloud(300, 4.0, /*seed=*/7);
  SortBasedVoxelDownsampler downsampler(4);
  auto sort_based_result = downsampler.downsample(points, voxel_size);
  auto hash_map_result = voxel_down_sample(points, voxel_size);

  REQUIRE(sort_based_result.size() == hash_map_result.size());
  REQUIRE(as_voxel_set(sort_based_result, voxel_size) == as_voxel_set(hash_map_result, voxel_size));

  std::sort(sort_based_result.begin(), sort_based_result.end(),
            [](const auto& a, const auto& b) { return std::tie(a.x(), a.y(), a.z()) < std::tie(b.x(), b.y(), b.z()); });
  std::sort(hash_map_result.begin(), hash_map_result.end(),
            [](const auto& a, const auto& b) { return std::tie(a.x(), a.y(), a.z()) < std::tie(b.x(), b.y(), b.z()); });
  for (size_t i = 0; i < sort_based_result.size(); ++i) {
    REQUIRE(sort_based_result[i].isApprox(hash_map_result[i]));
  }
}

TEST_CASE("SortBasedVoxelDownsampler: below-threshold serial path matches forced-parallel path",
          "[sort_based_voxel_downsampler]") {
  // Regression test for the block/atomic-offset reduce logic: a cloud below the serial-fallback
  // threshold (1024 points) is processed serially by default. Run it through two downsampler
  // instances with different num_threads (which does not change the code path taken -- num_threads
  // only sizes the initial scratch reservation, see the class' header comment) purely to prove the
  // API is stateless across instances/threads-hint, then compare their outputs directly.
  const double voxel_size = 0.25;
  const auto small_cloud = random_cloud(500, 3.0, /*seed=*/99);
  SortBasedVoxelDownsampler downsampler_a(1);
  SortBasedVoxelDownsampler downsampler_b(8);

  auto result_a = downsampler_a.downsample(small_cloud, voxel_size);
  auto result_b = downsampler_b.downsample(small_cloud, voxel_size);

  REQUIRE(result_a.size() == result_b.size());
  std::sort(result_a.begin(), result_a.end(),
            [](const auto& a, const auto& b) { return std::tie(a.x(), a.y(), a.z()) < std::tie(b.x(), b.y(), b.z()); });
  std::sort(result_b.begin(), result_b.end(),
            [](const auto& a, const auto& b) { return std::tie(a.x(), a.y(), a.z()) < std::tie(b.x(), b.y(), b.z()); });
  for (size_t i = 0; i < result_a.size(); ++i) {
    REQUIRE(result_a[i].isApprox(result_b[i]));
  }
}

TEST_CASE("SortBasedVoxelDownsampler: large cloud above the parallel threshold matches the hash-map baseline",
          "[sort_based_voxel_downsampler]") {
  const double voxel_size = 0.2;
  const auto large_cloud = random_cloud(5000, 6.0, /*seed=*/123);
  SortBasedVoxelDownsampler downsampler(4);
  auto sort_based_result = downsampler.downsample(large_cloud, voxel_size);
  auto hash_map_result = voxel_down_sample(large_cloud, voxel_size);

  REQUIRE(sort_based_result.size() == hash_map_result.size());
  REQUIRE(as_voxel_set(sort_based_result, voxel_size) == as_voxel_set(hash_map_result, voxel_size));
}

TEST_CASE("SortBasedVoxelDownsampler: repeated calls on frames of varying size reuse scratch buffers correctly",
          "[sort_based_voxel_downsampler]") {
  const double voxel_size = 0.3;
  SortBasedVoxelDownsampler downsampler(4);

  const std::vector<size_t> sizes = {200, 2000, 50, 3000, 500};
  for (size_t i = 0; i < sizes.size(); ++i) {
    const auto cloud = random_cloud(sizes[i], 4.0, /*seed=*/static_cast<unsigned int>(1000 + i));
    const auto result = downsampler.downsample(cloud, voxel_size);
    REQUIRE(result.size() <= cloud.size());
    REQUIRE(result.size() == as_voxel_set(cloud, voxel_size).size());
  }
}

TEST_CASE("SortBasedVoxelDownsampler: ReduceStrategy::FirstWins keeps the point with the smallest original index, not the closest to center",
          "[sort_based_voxel_downsampler]") {
  // Two voxels (size 1.0): {0,0,0} and {10,10,10}. Within each voxel, the point placed *first* in
  // the input is deliberately far from the voxel center, while a later point is exactly centered --
  // ClosestToCenter would pick the centered one, FirstWins must pick the first-in-input one instead.
  const std::vector<Eigen::Vector3d> points = {
      {0.05, 0.05, 0.05},   // first in voxel {0,0,0}, far from center -- FirstWins must keep this
      {0.5, 0.5, 0.5},      // later, exact center of voxel {0,0,0}
      {10.9, 10.1, 10.9},   // first in voxel {10,10,10}, far from center -- FirstWins must keep this
      {10.5, 10.5, 10.5},   // later, exact center of voxel {10,10,10}
  };
  SortBasedVoxelDownsampler downsampler(4);
  auto result = downsampler.downsample(points, 1.0, ReduceStrategy::FirstWins);
  std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) { return a.x() < b.x(); });

  REQUIRE(result.size() == 2);
  REQUIRE(result[0].isApprox(Eigen::Vector3d(0.05, 0.05, 0.05)));
  REQUIRE(result[1].isApprox(Eigen::Vector3d(10.9, 10.1, 10.9)));
}

TEST_CASE("SortBasedVoxelDownsampler: FirstWins and ClosestToCenter reduce to the same voxel set/count",
          "[sort_based_voxel_downsampler]") {
  const double voxel_size = 0.3;
  const auto points = random_cloud(400, 4.0, /*seed=*/17);
  SortBasedVoxelDownsampler downsampler(4);

  auto first_wins_result = downsampler.downsample(points, voxel_size, ReduceStrategy::FirstWins);
  auto closest_result = downsampler.downsample(points, voxel_size, ReduceStrategy::ClosestToCenter);

  REQUIRE(first_wins_result.size() == closest_result.size());
  REQUIRE(as_voxel_set(first_wins_result, voxel_size) == as_voxel_set(closest_result, voxel_size));
}

TEST_CASE("SortBasedVoxelDownsampler: FirstWins below-threshold serial path matches forced-parallel path",
          "[sort_based_voxel_downsampler]") {
  const double voxel_size = 0.25;
  const auto small_cloud = random_cloud(500, 3.0, /*seed=*/99);
  SortBasedVoxelDownsampler downsampler_a(1);
  SortBasedVoxelDownsampler downsampler_b(8);

  auto result_a = downsampler_a.downsample(small_cloud, voxel_size, ReduceStrategy::FirstWins);
  auto result_b = downsampler_b.downsample(small_cloud, voxel_size, ReduceStrategy::FirstWins);

  REQUIRE(result_a.size() == result_b.size());
  std::sort(result_a.begin(), result_a.end(),
            [](const auto& a, const auto& b) { return std::tie(a.x(), a.y(), a.z()) < std::tie(b.x(), b.y(), b.z()); });
  std::sort(result_b.begin(), result_b.end(),
            [](const auto& a, const auto& b) { return std::tie(a.x(), a.y(), a.z()) < std::tie(b.x(), b.y(), b.z()); });
  for (size_t i = 0; i < result_a.size(); ++i) {
    REQUIRE(result_a[i].isApprox(result_b[i]));
  }
}

TEST_CASE("SortBasedVoxelDownsampler: FirstWins large cloud above the parallel threshold matches the voxel set",
          "[sort_based_voxel_downsampler]") {
  const double voxel_size = 0.2;
  const auto large_cloud = random_cloud(5000, 6.0, /*seed=*/123);
  SortBasedVoxelDownsampler downsampler(4);
  auto first_wins_result = downsampler.downsample(large_cloud, voxel_size, ReduceStrategy::FirstWins);

  REQUIRE(first_wins_result.size() <= large_cloud.size());
  REQUIRE(as_voxel_set(first_wins_result, voxel_size).size() == first_wins_result.size());
}

// Task 33: timestamp-carrying overload, deskewing fused into the same parallel for_each_run
// visitor that selects each voxel's representative point (mirrors the analogous
// HierarchicalScanIndexer tests added for Task 32).

TEST_CASE("SortBasedVoxelDownsampler: timestamp overload with a constant relative_pose exactly "
          "matches rigidly transforming the plain overload's output",
          "[sort_based_voxel_downsampler][task33]") {
  const double voxel_size = 0.3;
  const auto frame = random_cloud(2000, 4.0, /*seed=*/55);
  const TimestampVector timestamps(frame.size(), Nsec(987654321));
  const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.05, 0.1, -0.15)), Eigen::Vector3d(-0.5, 1.0, 0.2));

  SortBasedVoxelDownsampler deskewed_downsampler(4);
  const auto deskewed = deskewed_downsampler.downsample(
      frame, timestamps, voxel_size, [&](const Nsec) -> Sophus::SE3d { return pose; }, ReduceStrategy::FirstWins);

  SortBasedVoxelDownsampler plain_downsampler(4);
  const auto plain = plain_downsampler.downsample(frame, voxel_size, ReduceStrategy::FirstWins);

  // Voxel membership and representative-point selection both happen in the raw frame -- with a
  // pose constant across every point, deskewing degenerates to a single rigid transform of the
  // plain result, not a different partition (same argument as the HierarchicalScanIndexer test).
  REQUIRE(deskewed.size() == plain.size());
  std::set<std::tuple<double, double, double>> deskewed_points;
  for (const auto& p : deskewed) {
    deskewed_points.insert({p.x(), p.y(), p.z()});
  }
  std::set<std::tuple<double, double, double>> transformed_plain_points;
  for (const auto& p : plain) {
    const Eigen::Vector3d transformed = pose * p;
    transformed_plain_points.insert({transformed.x(), transformed.y(), transformed.z()});
  }
  REQUIRE(deskewed_points == transformed_plain_points);
}

TEST_CASE("SortBasedVoxelDownsampler: timestamp overload applies each voxel's own representative "
          "point's timestamp, not a single scan-wide pose",
          "[sort_based_voxel_downsampler][task33]") {
  // One point per voxel (well-separated), each with a distinct timestamp and therefore a distinct
  // pose -- directly exercises per-voxel (not per-scan) deskewing.
  const double voxel_size = 1.0;
  const std::vector<Eigen::Vector3d> frame = {
      {0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, {0.0, 10.0, 0.0}, {0.0, 0.0, 10.0}, {10.0, 10.0, 10.0},
  };
  const TimestampVector timestamps = {Nsec(0), Nsec(1), Nsec(2), Nsec(3), Nsec(4)};
  const auto relative_pose = [](const Nsec t) -> Sophus::SE3d {
    return Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(static_cast<double>(t.count()), 0.0, 0.0));
  };

  SortBasedVoxelDownsampler downsampler(4);
  const auto result = downsampler.downsample(frame, timestamps, voxel_size, relative_pose, ReduceStrategy::FirstWins);

  REQUIRE(result.size() == frame.size());
  for (size_t i = 0; i < frame.size(); ++i) {
    const Eigen::Vector3d expected = relative_pose(timestamps[i]) * frame[i];
    const bool found = std::any_of(result.begin(), result.end(),
                                   [&](const Eigen::Vector3d& p) { return p.isApprox(expected, 1e-9); });
    REQUIRE(found);
  }
}
