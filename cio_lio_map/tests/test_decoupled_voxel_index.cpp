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

#include "cio_lio_map/decoupled_voxel_index.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <map>
#include <random>
#include <set>
#include <tuple>
#include <vector>

using cio_lio::map::DecoupledScanIndexer;
using cio_lio::map::Nsec;
using cio_lio::map::ReduceStrategy;
using cio_lio::map::TimestampVector;
using cio_lio::map::point_to_voxel;
using cio_lio::map::voxel_down_sample;

namespace {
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

std::tuple<int, int, int> voxel_key(const Eigen::Vector3d& point, double voxel_size) {
  const auto voxel = point_to_voxel(point, 1.0 / voxel_size);
  return {voxel.x(), voxel.y(), voxel.z()};
}

std::set<std::tuple<int, int, int>> as_voxel_set(const std::vector<Eigen::Vector3d>& points, double voxel_size) {
  std::set<std::tuple<int, int, int>> out;
  for (const auto& p : points) {
    out.insert(voxel_key(p, voxel_size));
  }
  return out;
}
} // namespace

TEST_CASE("DecoupledScanIndexer: empty input produces empty output", "[decoupled_voxel_index]") {
  DecoupledScanIndexer indexer;
  const auto result = indexer.compute({}, 0.1, 2, ReduceStrategy::FirstWins);
  REQUIRE(result.keypoints.empty());
  REQUIRE(result.fine_points.empty());
}

TEST_CASE("DecoupledScanIndexer: single point produces one keypoint and one fine point",
          "[decoupled_voxel_index]") {
  DecoupledScanIndexer indexer;
  const std::vector<Eigen::Vector3d> frame = {Eigen::Vector3d(1.0, 2.0, 3.0)};
  const auto result = indexer.compute(frame, 0.1, 2, ReduceStrategy::FirstWins);
  REQUIRE(result.keypoints.size() == 1);
  REQUIRE(result.keypoints[0].isApprox(frame[0]));
  REQUIRE(result.fine_points.size() == 1);
  REQUIRE(result.fine_points[0].isApprox(frame[0]));
}

TEST_CASE("DecoupledScanIndexer: FirstWins keypoints are bit-identical to a flat single-pass "
          "FirstWins downsample at ICP resolution",
          "[decoupled_voxel_index]") {
  const double preprocess_voxel_size = 0.1;
  const int icp_multiplier = 5; // icp_voxel_size = 0.5
  const double icp_voxel_size = preprocess_voxel_size * icp_multiplier;
  const auto frame = random_cloud(2000, 4.0, /*seed=*/1);

  DecoupledScanIndexer indexer;
  const auto decoupled = indexer.compute(frame, preprocess_voxel_size, icp_multiplier, ReduceStrategy::FirstWins);

  const auto flat = voxel_down_sample(frame, icp_voxel_size, ReduceStrategy::FirstWins);

  // Both are "one real point per occupied ICP-voxel, first encountered in scan order" -- same
  // voxel partition, and (per the exactness argument for FirstWins) the same representative point
  // per voxel, so the two point sets must match exactly (compare as sets since output order need
  // not match).
  REQUIRE(decoupled.keypoints.size() == flat.size());

  std::set<std::tuple<double, double, double>> decoupled_points;
  for (const auto& p : decoupled.keypoints) {
    decoupled_points.insert({p.x(), p.y(), p.z()});
  }
  std::set<std::tuple<double, double, double>> flat_points;
  for (const auto& p : flat) {
    flat_points.insert({p.x(), p.y(), p.z()});
  }
  REQUIRE(decoupled_points == flat_points);
}

TEST_CASE("DecoupledScanIndexer: ClosestToCenter keypoints partition into the same ICP voxels as "
          "a flat pass, using real observed points, even though the exact representative can differ",
          "[decoupled_voxel_index]") {
  const double preprocess_voxel_size = 0.1;
  const int icp_multiplier = 5;
  const double icp_voxel_size = preprocess_voxel_size * icp_multiplier;
  const auto frame = random_cloud(2000, 4.0, /*seed=*/2);

  DecoupledScanIndexer indexer;
  const auto decoupled =
      indexer.compute(frame, preprocess_voxel_size, icp_multiplier, ReduceStrategy::ClosestToCenter);

  const auto flat = voxel_down_sample(frame, icp_voxel_size, ReduceStrategy::ClosestToCenter);

  // Not asserted to be identical (ClosestToCenter does not compose exactly across the two levels,
  // see the class doc comment) -- but the *set of occupied ICP-voxels* must match, and every
  // returned keypoint must be a real point from the original frame.
  REQUIRE(decoupled.keypoints.size() == flat.size());
  REQUIRE(as_voxel_set(decoupled.keypoints, icp_voxel_size) == as_voxel_set(flat, icp_voxel_size));

  const std::set<std::tuple<double, double, double>> frame_points = [&] {
    std::set<std::tuple<double, double, double>> s;
    for (const auto& p : frame) {
      s.insert({p.x(), p.y(), p.z()});
    }
    return s;
  }();
  for (const auto& p : decoupled.keypoints) {
    REQUIRE(frame_points.count({p.x(), p.y(), p.z()}) == 1);
  }
}

TEST_CASE("DecoupledScanIndexer: fine_points match a flat downsample at preprocess resolution",
          "[decoupled_voxel_index]") {
  const double preprocess_voxel_size = 0.15;
  const int icp_multiplier = 3;
  const auto frame = random_cloud(3000, 5.0, /*seed=*/3);

  DecoupledScanIndexer indexer;
  const auto decoupled = indexer.compute(frame, preprocess_voxel_size, icp_multiplier, ReduceStrategy::FirstWins);

  const auto fine_reference = voxel_down_sample(frame, preprocess_voxel_size, ReduceStrategy::FirstWins);
  REQUIRE(decoupled.fine_points.size() == fine_reference.size());

  std::set<std::tuple<double, double, double>> fine_points;
  for (const auto& p : decoupled.fine_points) {
    fine_points.insert({p.x(), p.y(), p.z()});
  }
  std::set<std::tuple<double, double, double>> reference_points;
  for (const auto& p : fine_reference) {
    reference_points.insert({p.x(), p.y(), p.z()});
  }
  REQUIRE(fine_points == reference_points);
}

TEST_CASE("DecoupledScanIndexer: matches reference across the serial/parallel threshold",
          "[decoupled_voxel_index]") {
  const double preprocess_voxel_size = 0.1;
  const int icp_multiplier = 4;
  const double icp_voxel_size = preprocess_voxel_size * icp_multiplier;

  for (const size_t n : {size_t(1023), size_t(1024), size_t(5000)}) {
    const auto frame = random_cloud(n, 6.0, /*seed=*/static_cast<unsigned int>(n));

    DecoupledScanIndexer indexer;
    const auto decoupled = indexer.compute(frame, preprocess_voxel_size, icp_multiplier, ReduceStrategy::FirstWins);

    const auto flat = voxel_down_sample(frame, icp_voxel_size, ReduceStrategy::FirstWins);
    REQUIRE(decoupled.keypoints.size() == flat.size());

    const auto fine_reference = voxel_down_sample(frame, preprocess_voxel_size, ReduceStrategy::FirstWins);
    REQUIRE(decoupled.fine_points.size() == fine_reference.size());
  }
}

// Task 32/41: DecoupledScanIndexer::compute()'s timestamp-carrying overload (deskew-after-downsample
// is the only ordering, Task 41).

TEST_CASE("DecoupledScanIndexer: timestamp overload with a constant relative_pose exactly matches "
          "rigidly transforming the plain overload's output",
          "[decoupled_voxel_index][task32]") {
  const double preprocess_voxel_size = 0.1;
  const int icp_multiplier = 5;
  const auto frame = random_cloud(2000, 4.0, /*seed=*/42);
  // Arbitrary timestamps -- irrelevant here since relative_pose ignores its argument, matching the
  // "deskew motion is constant" degenerate case (pose(t) == pose for every t).
  const TimestampVector timestamps(frame.size(), Nsec(123456789));
  const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.2, 0.05)), Eigen::Vector3d(1.0, -0.5, 0.3));

  DecoupledScanIndexer deskewed_indexer;
  const auto deskewed = deskewed_indexer.compute(
      frame, timestamps, preprocess_voxel_size, icp_multiplier, [&](const Nsec) -> Sophus::SE3d { return pose; },
      ReduceStrategy::FirstWins);

  DecoupledScanIndexer plain_indexer;
  const auto plain = plain_indexer.compute(frame, preprocess_voxel_size, icp_multiplier, ReduceStrategy::FirstWins);

  // Voxel membership and representative-point selection both happen in the raw frame -- with a
  // pose constant across every point, deskewing degenerates to a single rigid transform of the
  // plain result, not a different partition.
  REQUIRE(deskewed.keypoints.size() == plain.keypoints.size());
  std::set<std::tuple<double, double, double>> deskewed_points;
  for (const auto& p : deskewed.keypoints) {
    deskewed_points.insert({p.x(), p.y(), p.z()});
  }
  std::set<std::tuple<double, double, double>> transformed_plain_points;
  for (const auto& p : plain.keypoints) {
    const Eigen::Vector3d transformed = pose * p;
    transformed_plain_points.insert({transformed.x(), transformed.y(), transformed.z()});
  }
  REQUIRE(deskewed_points == transformed_plain_points);
}

TEST_CASE("DecoupledScanIndexer: timestamp overload applies each finest cell's own timestamp, not "
          "a single scan-wide pose",
          "[decoupled_voxel_index][task32]") {
  // One point per preprocess-voxel (voxels spaced far enough apart that there's no ambiguity about
  // representative-point selection), each with a distinct timestamp and therefore a distinct pose --
  // directly exercises the per-cell (not per-scan) deskewing this overload exists for.
  const double preprocess_voxel_size = 0.1;
  const std::vector<Eigen::Vector3d> frame = {
      {0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, {0.0, 10.0, 0.0}, {0.0, 0.0, 10.0}, {10.0, 10.0, 10.0},
  };
  const TimestampVector timestamps = {Nsec(0), Nsec(1), Nsec(2), Nsec(3), Nsec(4)};
  // relative_pose(t): translate by t (in whatever unit Nsec::count() is) along x -- deliberately
  // simple and directly checkable per point, distinct for every timestamp above.
  const auto relative_pose = [](const Nsec t) -> Sophus::SE3d {
    return Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(static_cast<double>(t.count()), 0.0, 0.0));
  };

  DecoupledScanIndexer indexer;
  const auto result = indexer.compute(frame, timestamps, preprocess_voxel_size, /*icp_voxel_multiplier=*/1,
                                      relative_pose, ReduceStrategy::FirstWins);

  REQUIRE(result.keypoints.size() == frame.size());
  for (size_t i = 0; i < frame.size(); ++i) {
    const Eigen::Vector3d expected = relative_pose(timestamps[i]) * frame[i];
    const bool found = std::any_of(result.keypoints.begin(), result.keypoints.end(),
                                   [&](const Eigen::Vector3d& p) { return p.isApprox(expected, 1e-9); });
    REQUIRE(found);
  }
  REQUIRE(result.fine_points.size() == frame.size());
  for (size_t i = 0; i < frame.size(); ++i) {
    const Eigen::Vector3d expected = relative_pose(timestamps[i]) * frame[i];
    const bool found = std::any_of(result.fine_points.begin(), result.fine_points.end(),
                                   [&](const Eigen::Vector3d& p) { return p.isApprox(expected, 1e-9); });
    REQUIRE(found);
  }
}

TEST_CASE("DecoupledScanIndexer: keypoint_source_indices point at each keypoint's source point",
          "[decoupled_voxel_index]") {
  // Task 66: the pose covariance looks up each keypoint's timestamp through these indices.
  const auto frame = random_cloud(3000, 4.0, /*seed=*/66);
  TimestampVector timestamps;
  for (size_t i = 0; i < frame.size(); ++i) {
    timestamps.push_back(Nsec(static_cast<int64_t>(i) * 1000));
  }
  // Each point moves by a pose that depends on its own timestamp, so the source index is the only way back.
  const auto relative_pose = [](const Nsec t) -> Sophus::SE3d {
    return Sophus::SE3d(Sophus::SO3d::rotZ(1e-6 * static_cast<double>(t.count())), Eigen::Vector3d::Zero());
  };
  for (const auto strategy : {ReduceStrategy::FirstWins, ReduceStrategy::ClosestToCenter}) {
    DecoupledScanIndexer indexer;
    const auto plain = indexer.compute(frame, 0.1, 5, strategy);
    REQUIRE(plain.keypoint_source_indices.size() == plain.keypoints.size());
    for (size_t k = 0; k < plain.keypoints.size(); ++k) {
      REQUIRE(plain.keypoints[k] == frame[plain.keypoint_source_indices[k]]);
    }
    const auto deskewed = indexer.compute(frame, timestamps, 0.1, 5, relative_pose, strategy);
    REQUIRE(deskewed.keypoint_source_indices.size() == deskewed.keypoints.size());
    for (size_t k = 0; k < deskewed.keypoints.size(); ++k) {
      const uint32_t index = deskewed.keypoint_source_indices[k];
      REQUIRE(deskewed.keypoints[k].isApprox(relative_pose(timestamps[index]) * frame[index], 1e-12));
    }
  }
}
