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

// Task 47 (multi-scan windowed registration), Subtask 5: window entry/exit bookkeeping. Not one of
// the task's explicitly-required validation tests, but a direct sanity check of the plumbing those
// tests (and the windowed optimizer, Phase 5) build on.

#include "cio_lio_core/multi_scan_window.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <random>

using cio_lio::core::MultiScanWindow;
using cio_lio::map::BonxaiLocalMap;
using cio_lio::map::CovarianceInformedCell;
using cio_lio::map::localMapConfiguration;
using cio_lio::map::visualizeInformation;

namespace {
cio_lio::map::Vector3dVector cluster_at(const Eigen::Vector3d& center, size_t n, double extent, unsigned int seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dist(-extent, extent);
  cio_lio::map::Vector3dVector points;
  points.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    points.emplace_back(center + Eigen::Vector3d(dist(rng), dist(rng), dist(rng)));
  }
  return points;
}
} // namespace

TEST_CASE("MultiScanWindow: stays within window_size, pop_oldest_if_full fuses the departing scan "
          "into the persistent map",
          "[multi_scan_window][task47]") {
  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 1.0, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/3);
  REQUIRE(map.empty());

  for (int i = 0; i < 3; ++i) {
    window.push_scan(cluster_at(Eigen::Vector3d(10.0 + i, 10.0, 10.0), 40, 0.2, 480 + i), Sophus::SE3d());
    window.pop_oldest_if_full();
  }
  REQUIRE(window.size() == 3);
  REQUIRE(map.empty()); // window not yet over capacity, nothing fused out

  // 4th scan pushes the window over capacity -- the oldest (index 0) must be fused into the
  // persistent map and dropped.
  window.push_scan(cluster_at(Eigen::Vector3d(13.0, 10.0, 10.0), 40, 0.2, 483), Sophus::SE3d());
  window.pop_oldest_if_full();
  REQUIRE(window.size() == 3);
  REQUIRE_FALSE(map.empty());

  std::vector<visualizeInformation> cells;
  map.covariance_information(cells);
  REQUIRE(cells.size() >= 1); // at least the departing scan's voxel(s) landed in the map
}

TEST_CASE("MultiScanWindow: rebin_stale_scans() re-bins a scan once its cumulative_delta trips",
          "[multi_scan_window][task47]") {
  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 1.0, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/5);

  window.push_scan(cluster_at(Eigen::Vector3d(5.0, 5.0, 5.0), 100, 5.0, 484), Sophus::SE3d());
  auto& scan = window.scans().back();
  const double threshold_before = scan.rebin_threshold;
  REQUIRE(scan.cumulative_delta == 0.0);

  // Force cumulative_delta well past its threshold directly (this test targets
  // rebin_stale_scans()'s trigger/reset behavior, not accumulate_pose_delta()'s own math, which
  // test_rebinning_frequency.cpp already covers).
  scan.cumulative_delta = threshold_before * 10.0;
  window.rebin_stale_scans();

  REQUIRE(window.scans().back().cumulative_delta == 0.0); // bin_scan() reset it
  REQUIRE(window.scans().back().rebin_threshold == threshold_before); // age-based threshold unchanged by a rebin
}

// Task 47 perf refactor: voxel_size() is no longer an independent constructor parameter -- it's
// derived directly from the persistent map's own resolution, so there is a single source of truth.
TEST_CASE("MultiScanWindow: voxel_size() matches the persistent map's own resolution, with no "
          "independent parameter to drift out of sync",
          "[multi_scan_window][task47]") {
  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 0.37, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/3);
  REQUIRE(window.voxel_size() == Catch::Approx(map.voxel_size()));
}
