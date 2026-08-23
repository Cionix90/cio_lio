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
#include "cio_lio_map/voxel_down_sample.hpp"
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

  REQUIRE(window.scans().back().cumulative_delta == 0.0); // rebin_stale_scans() reset it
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

// Task 52 (dynamic-object voxel filtering): update_dynamic_voxel_state() compares each voxel's
// CURRENT window_aggregate_ spread against its value at the previous call -- strictly grown becomes
// dynamic, otherwise (shrunk, unchanged, or first observation) becomes/stays static. Uses
// window_size=1 so every push_scan()+pop_oldest_if_full() pair fully replaces the voxel's
// contributing scan, letting this test control exactly what spread is being compared at each step
// (no residual carry-over from a scan that's still in the window from an earlier step).
TEST_CASE("MultiScanWindow: update_dynamic_voxel_state() tracks growth/shrink cycles, reclassifying "
          "a voxel back to static once its spread drops again",
          "[multi_scan_window][task52]") {
  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 1.0, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/1);

  const Eigen::Vector3d center(10.5, 10.5, 10.5); // interior of voxel [10,11)^3 either way
  constexpr double kTightExtent = 0.02;
  constexpr double kWideExtent = 0.4;
  constexpr size_t kPointsPerScan = 50; // well above kMinPointsForCovariance

  const auto push_and_classify = [&](double extent, unsigned int seed) {
    window.push_scan(cluster_at(center, kPointsPerScan, extent, seed), Sophus::SE3d());
    window.pop_oldest_if_full(); // evicts the PREVIOUS scan's points, matching windowed_lio.cpp's call order
    window.update_dynamic_voxel_state();
  };
  const Eigen::Vector3i voxel_coord = cio_lio::map::point_to_voxel(center, 1.0 / window.voxel_size());
  const auto is_dynamic = [&]() { return window.is_voxel_dynamic(voxel_coord); };

  push_and_classify(kTightExtent, 900); // baseline: first-ever observation, no history to compare
  REQUIRE_FALSE(is_dynamic());

  push_and_classify(kWideExtent, 901); // spread grew tight -> wide
  REQUIRE(is_dynamic());

  push_and_classify(kTightExtent, 902); // spread shrank wide -> tight
  REQUIRE_FALSE(is_dynamic());

  push_and_classify(kWideExtent, 903); // grows again -- re-detected after having gone static
  REQUIRE(is_dynamic());
}

TEST_CASE("MultiScanWindow: is_voxel_dynamic() is false for a voxel below the minimum point count, "
          "and for one never observed at all",
          "[multi_scan_window][task52]") {
  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 1.0, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/2);

  // Never observed at all.
  REQUIRE_FALSE(window.is_voxel_dynamic(Eigen::Vector3i(999, 999, 999)));

  // Observed, but with too few points per scan (kMinPointsForCovariance=5) for a trustworthy spread.
  const Eigen::Vector3d center(3.5, 3.5, 3.5);
  const Eigen::Vector3i voxel_coord = cio_lio::map::point_to_voxel(center, 1.0 / window.voxel_size());
  window.push_scan(cluster_at(center, /*n=*/2, 0.4, 910), Sophus::SE3d());
  window.update_dynamic_voxel_state();
  REQUIRE_FALSE(window.is_voxel_dynamic(voxel_coord));
}

// Task 52 follow-up (map-fusion filtering): pop_oldest_if_full(filter_dynamic_voxels) excludes a
// departing point from the persistent map when its voxel is classified dynamic AT EVICTION TIME.
TEST_CASE("MultiScanWindow: pop_oldest_if_full(filter_dynamic_voxels=true) excludes a departing "
          "scan's dynamic-classified points from persistent-map fusion",
          "[multi_scan_window][task52]") {
  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 1.0, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/1);

  const Eigen::Vector3d center(20.5, 20.5, 20.5);
  constexpr size_t kPointsPerScan = 50;

  // Baseline (tight): first-ever observation of this voxel, no eviction yet (window not over
  // capacity), not classified dynamic.
  window.push_scan(cluster_at(center, kPointsPerScan, 0.02, 930), Sophus::SE3d());
  window.pop_oldest_if_full();
  window.update_dynamic_voxel_state();

  // Wide: evicts the baseline scan (filter left at its default false here -- this eviction is just
  // setup, not what's under test) and grows the voxel's spread enough to classify it dynamic.
  window.push_scan(cluster_at(center, kPointsPerScan, 0.4, 931), Sophus::SE3d());
  window.pop_oldest_if_full();
  window.update_dynamic_voxel_state();
  const Eigen::Vector3i voxel_coord = cio_lio::map::point_to_voxel(center, 1.0 / window.voxel_size());
  REQUIRE(window.is_voxel_dynamic(voxel_coord));
  REQUIRE(window.debug_dynamic_points_excluded_at_eviction == 0); // nothing excluded yet

  // Another scan at the SAME (now dynamic-classified) voxel -- its own eviction, WITH the filter
  // on, must exclude every one of its points from the persistent map.
  window.push_scan(cluster_at(center, kPointsPerScan, 0.4, 932), Sophus::SE3d());
  window.pop_oldest_if_full(/*filter_dynamic_voxels=*/true);

  REQUIRE(window.debug_dynamic_points_excluded_at_eviction == kPointsPerScan);
}

TEST_CASE("MultiScanWindow: pop_oldest_if_full() with the default filter_dynamic_voxels=false still "
          "fuses dynamic-classified points into the persistent map (pre-existing behavior unchanged)",
          "[multi_scan_window][task52]") {
  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 1.0, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/1);

  const Eigen::Vector3d center(20.5, 20.5, 20.5);
  constexpr size_t kPointsPerScan = 50;

  window.push_scan(cluster_at(center, kPointsPerScan, 0.02, 940), Sophus::SE3d());
  window.pop_oldest_if_full();
  window.update_dynamic_voxel_state();

  window.push_scan(cluster_at(center, kPointsPerScan, 0.4, 941), Sophus::SE3d());
  window.pop_oldest_if_full();
  window.update_dynamic_voxel_state();
  const Eigen::Vector3i voxel_coord = cio_lio::map::point_to_voxel(center, 1.0 / window.voxel_size());
  REQUIRE(window.is_voxel_dynamic(voxel_coord));

  window.push_scan(cluster_at(center, kPointsPerScan, 0.4, 942), Sophus::SE3d());
  window.pop_oldest_if_full(); // default: filter_dynamic_voxels=false

  REQUIRE(window.debug_dynamic_points_excluded_at_eviction == 0);
}
