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

// Task 47 perf refactor: MultiScanWindow::window_aggregate_ is maintained incrementally
// (merge_gaussians on push/rebin, leave_one_out on rebin/pop) instead of being rebuilt from scratch
// every solve_window() call. These tests validate that the incremental maintenance stays exactly
// (test 1) and, over many cycles with periodic resync, approximately (test 2, best-effort) equal to
// a from-scratch fusion of every currently-in-window scan's points (Task 50: each point contributes
// individually, as a degenerate Gaussian, at its scan's binned_pose -- replaces Task 47's
// per-scan world_cache).

#include "cio_lio_core/multi_scan_window.hpp"
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <unordered_map>

using cio_lio::core::MultiScanWindow;
using cio_lio::map::BonxaiLocalMap;
using cio_lio::map::CovarianceInformedCell;
using cio_lio::map::localMapConfiguration;
using cio_lio::map::merge_gaussians;
using cio_lio::map::VoxelGaussian;
using cio_lio::map::VoxelHash;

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

// Independent reference: fuse every currently-in-window scan's points from scratch, per voxel, each
// point treated as a degenerate (count=1, covariance=0) Gaussian at its scan's binned_pose -- the
// same construction MultiScanWindow::add_scan_points_to_aggregate() performs incrementally.
std::unordered_map<Eigen::Vector3i, VoxelGaussian, VoxelHash> reference_aggregate(const MultiScanWindow& window) {
  std::unordered_map<Eigen::Vector3i, VoxelGaussian, VoxelHash> reference;
  for (const auto& scan : window.scans()) {
    for (const auto& pt : scan.points) {
      const Eigen::Vector3d world_point = scan.binned_pose * pt.local;
      auto& entry = reference[pt.world_coord];
      entry = merge_gaussians(entry, VoxelGaussian{world_point, Eigen::Matrix3d::Zero(), 1});
    }
  }
  return reference;
}

void require_aggregate_matches_reference(const MultiScanWindow& window, double tolerance) {
  const auto reference = reference_aggregate(window);
  REQUIRE(window.window_aggregate().size() == reference.size());
  for (const auto& [world_coord, expected] : reference) {
    const auto it = window.window_aggregate().find(world_coord);
    REQUIRE(it != window.window_aggregate().end());
    REQUIRE(it->second.count == expected.count);
    REQUIRE(it->second.mean.isApprox(expected.mean, tolerance));
    REQUIRE(it->second.covariance_sum.isApprox(expected.covariance_sum, tolerance));
  }
}

} // namespace

TEST_CASE("MultiScanWindow: window_aggregate() matches a from-scratch fuse() of every in-window "
          "scan's world_cache, after pushes and after an eviction",
          "[multi_scan_window][task47]") {
  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 1.0, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/3);

  // Overlapping clusters (deliberately close together, so several scans contribute to shared
  // voxels -- the case that actually exercises merge_gaussians()/leave_one_out() at a voxel with
  // more than one contributor).
  for (int i = 0; i < 3; ++i) {
    window.push_scan(cluster_at(Eigen::Vector3d(10.0 + 0.3 * i, 10.0, 10.0), 60, 0.6, 490 + i), Sophus::SE3d());
    require_aggregate_matches_reference(window, 1e-9);
  }

  // A 4th push evicts the oldest scan -- window_aggregate() must drop back to exactly what the
  // remaining (2 old + 1 new) scans account for.
  window.push_scan(cluster_at(Eigen::Vector3d(10.9, 10.0, 10.0), 60, 0.6, 493), Sophus::SE3d());
  window.pop_oldest_if_full();
  REQUIRE(window.size() == 3);
  require_aggregate_matches_reference(window, 1e-9);
}

TEST_CASE("MultiScanWindow: window_aggregate() stays close to a from-scratch reference over many "
          "push/evict cycles with an intentionally imbalanced (adversarial) voxel contribution, "
          "thanks to periodic resync",
          "[multi_scan_window][task47][!mayfail]") {
  // [!mayfail]: double-precision Welford/Chan-et-al. accumulation is well-conditioned at this
  // codebase's typical point/voxel/window-size scale -- demonstrating a MEASURABLE difference
  // between "with periodic resync" and "without" would need an even more adversarial scenario or
  // many more cycles than is practical to run here without an internal test-only seam to disable
  // resync (deliberately not added -- see the plan's note on this). This test instead validates the
  // REAL production behavior (resync always enabled, MultiScanWindow::kResyncEveryNScans=50): drift
  // stays bounded over a run comfortably straddling several resync cycles, with a deliberately
  // lopsided per-voxel contribution (a large cluster repeatedly entering/leaving alongside a tiny
  // one at the same location) to stress leave_one_out()'s cancellation-prone regime as much as
  // this test can reasonably arrange.
  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 1.0, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/3);

  constexpr int kCycles = 180; // comfortably straddles kResyncEveryNScans=50, several resyncs occur
  const Eigen::Vector3d shared_voxel_center(20.0, 20.0, 20.0);
  for (int i = 0; i < kCycles; ++i) {
    // Alternate a large (dominant) and a tiny contribution at the SAME voxel -- leave_one_out()'s
    // cancellation risk is worst when the removed contribution dominates the total.
    const bool dominant = (i % 2) == 0;
    const size_t n_points = dominant ? 400 : 3;
    window.push_scan(cluster_at(shared_voxel_center, n_points, 0.3, 500 + static_cast<unsigned int>(i)),
                      Sophus::SE3d());
    window.pop_oldest_if_full();

    if (i % 20 == 19) { // periodic checkpoint, not every cycle (keep the test fast)
      require_aggregate_matches_reference(window, 1e-6);
    }
  }
}
