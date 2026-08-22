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

// Task 47 (multi-scan windowed registration), Validation Tests 2 and 2b: the re-binning criterion
// must (2) trigger far more often on recently-window-joined scans than on older ones, given the
// same per-step pose updates, and (2b) correctly weight the rotational contribution by a scan's own
// mean point range (r_avg) -- a scan with distant points must accumulate cumulative_delta faster
// than one with close points, for an identical sequence of rotation-carrying steps.

#include "cio_lio_core/window_scan.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>

using cio_lio::core::accumulate_pose_delta;
using cio_lio::core::bin_scan;
using cio_lio::core::needs_rebin;
using cio_lio::core::refresh_world_cache;
using cio_lio::core::set_rebin_threshold;
using cio_lio::core::WindowScan;

namespace {
std::vector<Eigen::Vector3d> random_cloud_at_range(size_t n, double min_range, double max_range,
                                                    unsigned int seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> range_dist(min_range, max_range);
  std::uniform_real_distribution<double> angle_dist(0.0, 2.0 * M_PI);
  std::uniform_real_distribution<double> elevation_dist(-0.3, 0.3);
  std::vector<Eigen::Vector3d> points;
  points.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    const double r = range_dist(rng);
    const double theta = angle_dist(rng);
    const double phi = elevation_dist(rng);
    points.emplace_back(r * std::cos(theta) * std::cos(phi), r * std::sin(theta) * std::cos(phi), r * std::sin(phi));
  }
  return points;
}
} // namespace

TEST_CASE("window_scan: rebin frequency is concentrated on recently-joined (tight-threshold) scans",
          "[window_scan][task47]") {
  const double voxel_size = 1.0;
  const auto raw_points = random_cloud_at_range(200, 5.0, 15.0, /*seed=*/472);

  // Simulate a window of 5 scans at ages 0 (newest) .. 4 (oldest); age < kTightThresholdWindowScans
  // (2) get the tight threshold, older ones get the relaxed one.
  constexpr size_t kWindowSize = 5;
  std::vector<WindowScan> scans(kWindowSize);
  for (size_t age = 0; age < kWindowSize; ++age) {
    bin_scan(scans[age], raw_points, voxel_size);
    set_rebin_threshold(scans[age], voxel_size, age);
  }

  // Identical small per-step tangent update applied to every scan, every simulated "outer
  // iteration" -- the only difference between scans is their rebin_threshold (by age).
  Eigen::Vector6d dx;
  dx << 0.01, 0.01, 0.0, 0.02, 0.0, 0.0; // small translation + rotation each step

  std::vector<int> rebin_events(kWindowSize, 0);
  constexpr int kOuterIterations = 50;
  for (int iter = 0; iter < kOuterIterations; ++iter) {
    for (size_t age = 0; age < kWindowSize; ++age) {
      accumulate_pose_delta(scans[age], dx);
      if (needs_rebin(scans[age])) {
        ++rebin_events[age];
        bin_scan(scans[age], raw_points, voxel_size); // re-bin resets cumulative_delta
      }
    }
  }

  const int recent_events = rebin_events[0] + rebin_events[1]; // ages 0,1: tight threshold
  const int older_events = rebin_events[2] + rebin_events[3] + rebin_events[4]; // ages 2,3,4: relaxed

  // Recent (tight-threshold) scans must rebin at a strictly higher per-scan rate than older ones.
  REQUIRE(static_cast<double>(recent_events) / 2.0 > static_cast<double>(older_events) / 3.0);
  REQUIRE(recent_events > 0); // sanity: the tight threshold is actually being crossed at all
}

TEST_CASE("window_scan: cumulative_delta grows faster for a long-range scan than a short-range one, "
          "given identical pose updates",
          "[window_scan][task47]") {
  const double voxel_size = 1.0;
  const auto short_range_points = random_cloud_at_range(200, 1.0, 3.0, /*seed=*/473);
  const auto long_range_points = random_cloud_at_range(200, 20.0, 40.0, /*seed=*/474);

  WindowScan short_range_scan;
  WindowScan long_range_scan;
  bin_scan(short_range_scan, short_range_points, voxel_size);
  bin_scan(long_range_scan, long_range_points, voxel_size);
  REQUIRE(long_range_scan.r_avg > short_range_scan.r_avg);

  // Identical sequence of steps with a real rotational component (a pure-translation step would
  // score identically regardless of r_avg -- this test specifically exercises the rotation*r_avg
  // weighting from Subtask 3b, so it must include a nonzero rotation component).
  Eigen::Vector6d dx;
  dx << 0.005, 0.0, 0.0, 0.01, 0.0, 0.0;
  for (int i = 0; i < 10; ++i) {
    accumulate_pose_delta(short_range_scan, dx);
    accumulate_pose_delta(long_range_scan, dx);
  }

  REQUIRE(long_range_scan.cumulative_delta > short_range_scan.cumulative_delta);
}

// Task 47 perf refactor, Test 2c: world_cache is only refreshed at bin/rebin time (see
// refresh_world_cache()'s doc comment) -- this test validates that its staleness (vs. what a fresh
// transform_to_world() at the scan's CURRENT, drifted pose would give) stays bounded by the exact
// same rebin_threshold guarantee needs_rebin() already enforces for local_stats itself, for as long
// as the scan hasn't yet tripped needs_rebin(). Extends Test 2's/2b's harness rather than inventing
// a new validation methodology.
TEST_CASE("window_scan: world_cache staleness never exceeds a small multiple of rebin_threshold, for "
          "as long as needs_rebin() hasn't tripped",
          "[window_scan][task47]") {
  const double voxel_size = 1.0;
  const auto raw_points = random_cloud_at_range(200, 5.0, 15.0, /*seed=*/475);

  WindowScan scan;
  bin_scan(scan, raw_points, voxel_size);
  set_rebin_threshold(scan, voxel_size, /*age_in_window=*/0); // tight threshold
  refresh_world_cache(scan, voxel_size);

  Eigen::Vector6d dx;
  dx << 0.005, 0.0, 0.0, 0.01, 0.0, 0.0;

  // Safety factor above 1.0: rebin_threshold bounds cumulative_delta, which weights rotation by
  // r_avg (the scan's *mean* point range) -- an individual voxel's mean_local can sit further from
  // the local origin than the average, so its own position error from a frozen-rotation
  // approximation can exceed rebin_threshold by a bounded amount, not stay strictly under it.
  constexpr double kSafetyFactor = 2.0;

  int steps = 0;
  while (!needs_rebin(scan) && steps < 1000) {
    scan.pose = Sophus::SE3d::exp(dx) * scan.pose;
    accumulate_pose_delta(scan, dx);
    ++steps;

    for (const auto& [world_coord, cached] : scan.world_cache) {
      (void)world_coord;
      const Eigen::Vector3d fresh_world_mean = scan.pose.rotationMatrix() * cached.mean_local + scan.pose.translation();
      const double staleness = (fresh_world_mean - cached.world.mean).norm();
      REQUIRE(staleness < scan.rebin_threshold * kSafetyFactor);
    }
  }
  REQUIRE(steps > 0); // sanity: the loop actually ran at least one step before tripping/timing out
}
