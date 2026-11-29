// Copyright (c) 2026 Jacopo Cioni.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
// on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
// the specific language governing permissions and limitations under the License.
//
// This file is derived from RKO-LIO (https://github.com/PRBonn/rko_lio), distributed under the following
// license:
//
// MIT License
//
// Copyright (c) 2025 Meher V.R. Malladi.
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

#include "cio_lio_map/voxel_down_sample.hpp"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <set>
#include <tuple>
#include <vector>

using cio_lio::map::Nsec;
using cio_lio::map::ReduceStrategy;
using cio_lio::map::TimestampVector;
using cio_lio::map::voxel_down_sample;

namespace {
std::set<std::tuple<int, int, int>> as_voxel_set(const std::vector<Eigen::Vector3d>& points, double voxel_size) {
  std::set<std::tuple<int, int, int>> out;
  for (const auto& p : points) {
    out.emplace(static_cast<int>(std::floor(p.x() / voxel_size)),
                static_cast<int>(std::floor(p.y() / voxel_size)),
                static_cast<int>(std::floor(p.z() / voxel_size)));
  }
  return out;
}
} // namespace

TEST_CASE("voxel_down_sample: empty input -> empty output", "[voxel_down_sample]") {
  const std::vector<Eigen::Vector3d> empty;
  const auto result = voxel_down_sample(empty, 0.5);
  REQUIRE(result.empty());
}

TEST_CASE("voxel_down_sample: all points within one voxel -> 1 output", "[voxel_down_sample]") {
  const double voxel_size = 1.0;
  const std::vector<Eigen::Vector3d> points = {
      {0.1, 0.1, 0.1}, {0.2, 0.3, 0.4}, {0.5, 0.5, 0.5}, {0.99, 0.99, 0.99}};
  const auto result = voxel_down_sample(points, voxel_size);
  REQUIRE(result.size() == 1);
}

TEST_CASE("voxel_down_sample: N well-separated points -> N outputs", "[voxel_down_sample]") {
  const double voxel_size = 0.5;
  const std::vector<Eigen::Vector3d> points = {
      {0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, {0.0, 10.0, 0.0}, {0.0, 0.0, 10.0}, {10.0, 10.0, 10.0}};
  const auto result = voxel_down_sample(points, voxel_size);
  REQUIRE(result.size() == points.size());
}

TEST_CASE("voxel_down_sample: order independence", "[voxel_down_sample]") {
  const double voxel_size = 0.5;
  std::vector<Eigen::Vector3d> a = {{0.1, 0.1, 0.1}, {3.2, 1.1, 0.7}, {7.5, 4.5, 2.3}, {0.4, 0.4, 0.4}};
  std::vector<Eigen::Vector3d> b = a;
  std::reverse(b.begin(), b.end());

  const auto ra = voxel_down_sample(a, voxel_size);
  const auto rb = voxel_down_sample(b, voxel_size);

  // The picked representative may differ per voxel; the set of occupied voxels must not.
  REQUIRE(as_voxel_set(ra, voxel_size) == as_voxel_set(rb, voxel_size));
  REQUIRE(ra.size() == rb.size());
}

TEST_CASE("voxel_down_sample: doubling voxel size collapses points", "[voxel_down_sample]") {
  const std::vector<Eigen::Vector3d> points = {{0.1, 0.1, 0.1}, {0.7, 0.1, 0.1}};
  const auto small = voxel_down_sample(points, 0.5);
  const auto large = voxel_down_sample(points, 1.0);
  REQUIRE(small.size() == 2);
  REQUIRE(large.size() == 1);
}

TEST_CASE("voxel_down_sample (timestamped overload): empty input -> empty output", "[voxel_down_sample]") {
  const std::vector<Eigen::Vector3d> empty_points;
  const TimestampVector empty_timestamps;
  const auto [points, timestamps] = voxel_down_sample(empty_points, empty_timestamps, 0.5);
  REQUIRE(points.empty());
  REQUIRE(timestamps.empty());
}

TEST_CASE("voxel_down_sample (timestamped overload): kept timestamp matches kept point's original one",
          "[voxel_down_sample]") {
  const double voxel_size = 1.0;
  const std::vector<Eigen::Vector3d> points = {{0.1, 0.1, 0.1}, {0.2, 0.3, 0.4}, {0.5, 0.5, 0.5}};
  const TimestampVector timestamps = {Nsec(10), Nsec(20), Nsec(30)};

  const auto [downsampled_points, downsampled_timestamps] = voxel_down_sample(points, timestamps, voxel_size);
  REQUIRE(downsampled_points.size() == 1);
  REQUIRE(downsampled_timestamps.size() == 1);

  const auto it = std::find(points.cbegin(), points.cend(), downsampled_points.front());
  REQUIRE(it != points.cend());
  const size_t index = static_cast<size_t>(std::distance(points.cbegin(), it));
  REQUIRE(downsampled_timestamps.front() == timestamps[index]);
}

TEST_CASE("voxel_down_sample (timestamped overload): matches the non-timestamped overload's point selection",
          "[voxel_down_sample]") {
  const double voxel_size = 0.5;
  const std::vector<Eigen::Vector3d> points = {
      {0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, {0.0, 10.0, 0.0}, {0.0, 0.0, 10.0}, {10.0, 10.0, 10.0}};
  TimestampVector timestamps(points.size());
  for (size_t i = 0; i < points.size(); ++i) {
    timestamps[i] = Nsec(static_cast<int64_t>(i));
  }

  const auto without_timestamps = voxel_down_sample(points, voxel_size);
  const auto [with_timestamps, kept_timestamps] = voxel_down_sample(points, timestamps, voxel_size);

  REQUIRE(with_timestamps.size() == without_timestamps.size());
  REQUIRE(as_voxel_set(with_timestamps, voxel_size) == as_voxel_set(without_timestamps, voxel_size));
}

// Task 32 follow-up: the plain hash-map downsampler previously had no ReduceStrategy concept at
// all (always ClosestToCenter, hardcoded) -- these are the direct regression tests for it now
// honoring FirstWins too.

TEST_CASE("voxel_down_sample: FirstWins keeps the first-encountered point, not the one closest to "
          "center",
          "[voxel_down_sample][task32]") {
  const double voxel_size = 1.0;
  // Both points land in the same voxel ([0,1)^3, center at (0.5,0.5,0.5)). far is encountered
  // first but is farther from center; near is encountered second but is closer.
  const Eigen::Vector3d far(0.05, 0.05, 0.05);
  const Eigen::Vector3d near(0.5, 0.5, 0.5);
  const std::vector<Eigen::Vector3d> points = {far, near};

  const auto closest_to_center = voxel_down_sample(points, voxel_size, ReduceStrategy::ClosestToCenter);
  REQUIRE(closest_to_center.size() == 1);
  REQUIRE(closest_to_center[0].isApprox(near));

  const auto first_wins = voxel_down_sample(points, voxel_size, ReduceStrategy::FirstWins);
  REQUIRE(first_wins.size() == 1);
  REQUIRE(first_wins[0].isApprox(far));
}

TEST_CASE("voxel_down_sample: FirstWins result depends on input order, unlike ClosestToCenter",
          "[voxel_down_sample][task32]") {
  const double voxel_size = 1.0;
  const Eigen::Vector3d a(0.1, 0.1, 0.1);
  const Eigen::Vector3d b(0.9, 0.1, 0.1);
  const std::vector<Eigen::Vector3d> forward = {a, b};
  const std::vector<Eigen::Vector3d> reversed = {b, a};

  const auto forward_result = voxel_down_sample(forward, voxel_size, ReduceStrategy::FirstWins);
  const auto reversed_result = voxel_down_sample(reversed, voxel_size, ReduceStrategy::FirstWins);
  REQUIRE(forward_result.size() == 1);
  REQUIRE(reversed_result.size() == 1);
  REQUIRE(forward_result[0].isApprox(a));
  REQUIRE(reversed_result[0].isApprox(b));
  REQUIRE_FALSE(forward_result[0].isApprox(reversed_result[0]));
}

TEST_CASE("voxel_down_sample (timestamped overload): FirstWins keeps the first-encountered point "
          "and its own timestamp",
          "[voxel_down_sample][task32]") {
  const double voxel_size = 1.0;
  const std::vector<Eigen::Vector3d> points = {{0.05, 0.05, 0.05}, {0.5, 0.5, 0.5}};
  const TimestampVector timestamps = {Nsec(111), Nsec(222)};

  const auto [downsampled_points, downsampled_timestamps] =
      voxel_down_sample(points, timestamps, voxel_size, ReduceStrategy::FirstWins);
  REQUIRE(downsampled_points.size() == 1);
  REQUIRE(downsampled_points[0].isApprox(points[0]));
  REQUIRE(downsampled_timestamps[0] == timestamps[0]);
}
