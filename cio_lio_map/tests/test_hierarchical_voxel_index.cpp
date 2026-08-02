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

#include "cio_lio_map/hierarchical_voxel_index.hpp"
#include "cio_lio_map/sort_based_voxel_downsampler.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
#include "cio_lio_map/voxel_gaussian_aggregator.hpp"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <map>
#include <random>
#include <set>
#include <tuple>
#include <vector>

using cio_lio::map::HierarchicalScanIndexer;
using cio_lio::map::Nsec;
using cio_lio::map::ReduceStrategy;
using cio_lio::map::SortBasedVoxelDownsampler;
using cio_lio::map::TimestampVector;
using cio_lio::map::VoxelGaussian;
using cio_lio::map::point_to_voxel;
using cio_lio::map::transform_gaussian;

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

// Independent reference: groups points by voxel using a std::map and computes each voxel's
// mean/covariance_sum with a plain two-pass reduction -- same oracle style as
// test_voxel_gaussian_aggregator.cpp.
std::map<std::tuple<int, int, int>, VoxelGaussian> reference_aggregate(const std::vector<Eigen::Vector3d>& points,
                                                                        double voxel_size) {
  std::map<std::tuple<int, int, int>, std::vector<Eigen::Vector3d>> by_voxel;
  for (const auto& p : points) {
    by_voxel[voxel_key(p, voxel_size)].push_back(p);
  }

  std::map<std::tuple<int, int, int>, VoxelGaussian> result;
  for (const auto& [key, voxel_points] : by_voxel) {
    VoxelGaussian gaussian;
    gaussian.count = static_cast<int>(voxel_points.size());
    for (const auto& p : voxel_points) {
      gaussian.mean += p;
    }
    gaussian.mean /= static_cast<double>(voxel_points.size());
    for (const auto& p : voxel_points) {
      const Eigen::Vector3d delta = p - gaussian.mean;
      gaussian.covariance_sum += delta * delta.transpose();
    }
    result[key] = gaussian;
  }
  return result;
}
} // namespace

TEST_CASE("HierarchicalScanIndexer: empty input produces empty output", "[hierarchical_voxel_index]") {
  HierarchicalScanIndexer indexer(1);
  const auto result = indexer.compute({}, 0.1, 4, 2, ReduceStrategy::FirstWins);
  REQUIRE(result.keypoints.empty());
  REQUIRE(result.map_input_gaussians.empty());
}

TEST_CASE("HierarchicalScanIndexer: single point produces one keypoint and one Gaussian",
          "[hierarchical_voxel_index]") {
  HierarchicalScanIndexer indexer(1);
  const std::vector<Eigen::Vector3d> frame = {Eigen::Vector3d(1.0, 2.0, 3.0)};
  const auto result = indexer.compute(frame, 0.1, 4, 2, ReduceStrategy::FirstWins);
  REQUIRE(result.keypoints.size() == 1);
  REQUIRE(result.keypoints[0].isApprox(frame[0]));
  REQUIRE(result.map_input_gaussians.size() == 1);
  REQUIRE(result.map_input_gaussians[0].count == 1);
  REQUIRE(result.map_input_gaussians[0].mean.isApprox(frame[0]));
}

TEST_CASE("HierarchicalScanIndexer: FirstWins keypoints are bit-identical to a flat single-pass "
          "FirstWins downsample at ICP resolution",
          "[hierarchical_voxel_index]") {
  const double preprocess_voxel_size = 0.1;
  const int icp_multiplier = 5; // icp_voxel_size = 0.5
  const int map_multiplier = 10; // map_voxel_size = 1.0
  const double icp_voxel_size = preprocess_voxel_size * icp_multiplier;
  const auto frame = random_cloud(2000, 4.0, /*seed=*/1);

  HierarchicalScanIndexer indexer(1);
  const auto hierarchical = indexer.compute(frame, preprocess_voxel_size, map_multiplier, icp_multiplier,
                                             ReduceStrategy::FirstWins);

  SortBasedVoxelDownsampler flat_downsampler(1);
  const auto flat = flat_downsampler.downsample(frame, icp_voxel_size, ReduceStrategy::FirstWins);

  // Both are "one real point per occupied ICP-voxel, first encountered in scan order" -- same
  // voxel partition, and (per the exactness argument for FirstWins) the same representative point
  // per voxel, so the two point sets must match exactly (compare as sets since output order need
  // not match).
  REQUIRE(hierarchical.keypoints.size() == flat.size());

  std::set<std::tuple<double, double, double>> hierarchical_points;
  for (const auto& p : hierarchical.keypoints) {
    hierarchical_points.insert({p.x(), p.y(), p.z()});
  }
  std::set<std::tuple<double, double, double>> flat_points;
  for (const auto& p : flat) {
    flat_points.insert({p.x(), p.y(), p.z()});
  }
  REQUIRE(hierarchical_points == flat_points);
}

TEST_CASE("HierarchicalScanIndexer: ClosestToCenter keypoints partition into the same ICP voxels as "
          "a flat pass, using real observed points, even though the exact representative can differ",
          "[hierarchical_voxel_index]") {
  const double preprocess_voxel_size = 0.1;
  const int icp_multiplier = 5;
  const int map_multiplier = 10;
  const double icp_voxel_size = preprocess_voxel_size * icp_multiplier;
  const auto frame = random_cloud(2000, 4.0, /*seed=*/2);

  HierarchicalScanIndexer indexer(1);
  const auto hierarchical = indexer.compute(frame, preprocess_voxel_size, map_multiplier, icp_multiplier,
                                             ReduceStrategy::ClosestToCenter);

  SortBasedVoxelDownsampler flat_downsampler(1);
  const auto flat = flat_downsampler.downsample(frame, icp_voxel_size, ReduceStrategy::ClosestToCenter);

  // Not asserted to be identical (ClosestToCenter does not compose exactly across hierarchy
  // levels, see the class doc comment) -- but the *set of occupied ICP-voxels* must match, and
  // every returned keypoint must be a real point from the original frame.
  REQUIRE(hierarchical.keypoints.size() == flat.size());
  REQUIRE(as_voxel_set(hierarchical.keypoints, icp_voxel_size) == as_voxel_set(flat, icp_voxel_size));

  const std::set<std::tuple<double, double, double>> frame_points = [&] {
    std::set<std::tuple<double, double, double>> s;
    for (const auto& p : frame) {
      s.insert({p.x(), p.y(), p.z()});
    }
    return s;
  }();
  for (const auto& p : hierarchical.keypoints) {
    REQUIRE(frame_points.count({p.x(), p.y(), p.z()}) == 1);
  }
}

TEST_CASE("HierarchicalScanIndexer: map-side Gaussians match an independent reference Welford "
          "computation directly at map resolution",
          "[hierarchical_voxel_index]") {
  const double preprocess_voxel_size = 0.15;
  const int icp_multiplier = 3;
  const int map_multiplier = 8;
  const double map_voxel_size = preprocess_voxel_size * map_multiplier;
  const auto frame = random_cloud(3000, 5.0, /*seed=*/3);

  HierarchicalScanIndexer indexer(1);
  const auto hierarchical =
      indexer.compute(frame, preprocess_voxel_size, map_multiplier, icp_multiplier, ReduceStrategy::FirstWins);

  const auto reference = reference_aggregate(frame, map_voxel_size);
  REQUIRE(hierarchical.map_input_gaussians.size() == reference.size());

  size_t total_points = 0;
  for (const auto& gaussian : hierarchical.map_input_gaussians) {
    total_points += static_cast<size_t>(gaussian.count);
    const auto key = voxel_key(gaussian.mean, map_voxel_size);
    const auto it = reference.find(key);
    REQUIRE(it != reference.end());
    REQUIRE(gaussian.count == it->second.count);
    REQUIRE(gaussian.mean.isApprox(it->second.mean, 1e-9));
    REQUIRE(gaussian.covariance_sum.isApprox(it->second.covariance_sum, 1e-9));
  }
  REQUIRE(total_points == frame.size());
}

TEST_CASE("HierarchicalScanIndexer: matches reference across the serial/parallel threshold",
          "[hierarchical_voxel_index]") {
  const double preprocess_voxel_size = 0.1;
  const int icp_multiplier = 4;
  const int map_multiplier = 8;
  const double map_voxel_size = preprocess_voxel_size * map_multiplier;
  const double icp_voxel_size = preprocess_voxel_size * icp_multiplier;

  for (const size_t n : {size_t(1023), size_t(1024), size_t(5000)}) {
    const auto frame = random_cloud(n, 6.0, /*seed=*/static_cast<unsigned int>(n));

    HierarchicalScanIndexer indexer(1);
    const auto hierarchical =
        indexer.compute(frame, preprocess_voxel_size, map_multiplier, icp_multiplier, ReduceStrategy::FirstWins);

    SortBasedVoxelDownsampler flat_downsampler(1);
    const auto flat = flat_downsampler.downsample(frame, icp_voxel_size, ReduceStrategy::FirstWins);
    REQUIRE(hierarchical.keypoints.size() == flat.size());

    const auto reference = reference_aggregate(frame, map_voxel_size);
    REQUIRE(hierarchical.map_input_gaussians.size() == reference.size());
  }
}

// Task 32: HierarchicalScanIndexer::compute()'s timestamp-carrying overload, used when
// Config::downsample_before_deskew is set together with use_hierarchical_voxel_sizes.

TEST_CASE("HierarchicalScanIndexer: timestamp overload with a constant relative_pose exactly matches "
          "rigidly transforming the plain overload's output",
          "[hierarchical_voxel_index][task32]") {
  const double preprocess_voxel_size = 0.1;
  const int icp_multiplier = 5;
  const int map_multiplier = 10;
  const auto frame = random_cloud(2000, 4.0, /*seed=*/42);
  // Arbitrary timestamps -- irrelevant here since relative_pose ignores its argument, matching the
  // "deskew motion is constant" degenerate case (pose(t) == pose for every t).
  const TimestampVector timestamps(frame.size(), Nsec(123456789));
  const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.2, 0.05)), Eigen::Vector3d(1.0, -0.5, 0.3));

  HierarchicalScanIndexer deskewed_indexer(1);
  const auto deskewed = deskewed_indexer.compute(
      frame, timestamps, preprocess_voxel_size, map_multiplier, icp_multiplier,
      [&](const Nsec) -> Sophus::SE3d { return pose; }, ReduceStrategy::FirstWins);

  HierarchicalScanIndexer plain_indexer(1);
  const auto plain =
      plain_indexer.compute(frame, preprocess_voxel_size, map_multiplier, icp_multiplier, ReduceStrategy::FirstWins);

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

  // Voxel membership was decided pre-transform (in the raw frame) for both runs -- an axis-aligned
  // grid isn't rotation-invariant, so matching entries must be keyed by *raw-frame* voxel, not by
  // the post-transform mean's voxel (recover it for the deskewed side via pose.inverse()).
  REQUIRE(deskewed.map_input_gaussians.size() == plain.map_input_gaussians.size());
  const double map_voxel_size = preprocess_voxel_size * map_multiplier;
  std::map<std::tuple<int, int, int>, VoxelGaussian> deskewed_by_raw_voxel;
  for (const auto& g : deskewed.map_input_gaussians) {
    deskewed_by_raw_voxel[voxel_key(pose.inverse() * g.mean, map_voxel_size)] = g;
  }
  for (const auto& g : plain.map_input_gaussians) {
    const VoxelGaussian transformed = transform_gaussian(pose, g);
    const auto it = deskewed_by_raw_voxel.find(voxel_key(g.mean, map_voxel_size));
    REQUIRE(it != deskewed_by_raw_voxel.end());
    REQUIRE(it->second.count == transformed.count);
    REQUIRE(it->second.mean.isApprox(transformed.mean, 1e-9));
    REQUIRE(it->second.covariance_sum.isApprox(transformed.covariance_sum, 1e-9));
  }
}

TEST_CASE("HierarchicalScanIndexer: timestamp overload applies each finest cell's own timestamp, not "
          "a single scan-wide pose",
          "[hierarchical_voxel_index][task32]") {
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

  HierarchicalScanIndexer indexer(1);
  const auto result = indexer.compute(frame, timestamps, preprocess_voxel_size, /*map_voxel_multiplier=*/1,
                                      /*icp_voxel_multiplier=*/1, relative_pose, ReduceStrategy::FirstWins);

  REQUIRE(result.keypoints.size() == frame.size());
  for (size_t i = 0; i < frame.size(); ++i) {
    const Eigen::Vector3d expected = relative_pose(timestamps[i]) * frame[i];
    const bool found = std::any_of(result.keypoints.begin(), result.keypoints.end(),
                                   [&](const Eigen::Vector3d& p) { return p.isApprox(expected, 1e-9); });
    REQUIRE(found);
  }
  REQUIRE(result.map_input_gaussians.size() == frame.size());
  for (size_t i = 0; i < frame.size(); ++i) {
    const Eigen::Vector3d expected = relative_pose(timestamps[i]) * frame[i];
    const bool found =
        std::any_of(result.map_input_gaussians.begin(), result.map_input_gaussians.end(),
                    [&](const VoxelGaussian& g) { return g.count == 1 && g.mean.isApprox(expected, 1e-9); });
    REQUIRE(found);
  }
}
