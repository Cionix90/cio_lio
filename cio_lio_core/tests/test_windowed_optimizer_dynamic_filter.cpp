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

// Task 52 (dynamic-object voxel filtering): WindowedOptimizerConfig::filter_dynamic_voxels, when
// true, must exclude a point whose voxel is classified dynamic from that outer iteration's residual
// terms entirely -- verified end to end here through solve_window(), not just at the
// classification level (test_multi_scan_window.cpp covers update_dynamic_voxel_state()/
// is_voxel_dynamic() directly).

#include "cio_lio_core/multi_scan_window.hpp"
#include "cio_lio_core/windowed_optimizer.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
#include <catch2/catch_test_macros.hpp>
#include <random>

using cio_lio::core::MultiScanWindow;
using cio_lio::core::solve_window;
using cio_lio::core::WindowedOptimizerConfig;
using cio_lio::map::BonxaiLocalMap;
using cio_lio::map::CovarianceInformedCell;
using cio_lio::map::localMapConfiguration;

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

TEST_CASE("windowed_optimizer: filter_dynamic_voxels excludes a dynamic voxel's points, leaving "
          "scans sharing only that voxel unmoved by solve_window()",
          "[windowed_optimizer][task52]") {
  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 1.0, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/2);

  const Eigen::Vector3d center(10.5, 10.5, 10.5);
  const Eigen::Vector3i voxel_coord = cio_lio::map::point_to_voxel(center, 1.0 / window.voxel_size());

  window.push_scan(cluster_at(center, 50, 0.02, 920), Sophus::SE3d()); // tight baseline
  window.pop_oldest_if_full();
  window.update_dynamic_voxel_state(); // first observation of this voxel -- not dynamic yet

  const Sophus::SE3d perturbation(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.02)),
                                  Eigen::Vector3d(0.05, 0.0, 0.0));
  window.push_scan(cluster_at(center, 50, 0.4, 921), perturbation); // much wider, same voxel
  window.pop_oldest_if_full();
  window.update_dynamic_voxel_state();
  REQUIRE(window.is_voxel_dynamic(voxel_coord)); // sanity: the setup actually triggers the classification

  const Sophus::SE3d pose_before = window.scans().back().pose;

  WindowedOptimizerConfig config;
  config.max_outer_iterations = 5;
  config.filter_dynamic_voxels = true;
  solve_window(window, config);

  const Sophus::SE3d pose_after = window.scans().back().pose;
  // No residual term is ever built for either scan (both scans' points live entirely in the one
  // dynamic voxel) -- the scan's pose must therefore be untouched, not just "close".
  REQUIRE((pose_before.inverse() * pose_after).log().norm() < 1e-9);
}

TEST_CASE("windowed_optimizer: the same perturbed scan IS pulled toward alignment when "
          "filter_dynamic_voxels is left at its default (false)",
          "[windowed_optimizer][task52]") {
  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 1.0, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/2);

  const Eigen::Vector3d center(10.5, 10.5, 10.5);

  window.push_scan(cluster_at(center, 50, 0.02, 920), Sophus::SE3d());
  window.pop_oldest_if_full();
  window.update_dynamic_voxel_state();

  const Sophus::SE3d perturbation(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.02)),
                                  Eigen::Vector3d(0.05, 0.0, 0.0));
  window.push_scan(cluster_at(center, 50, 0.4, 921), perturbation);
  window.pop_oldest_if_full();
  window.update_dynamic_voxel_state();

  const Sophus::SE3d pose_before = window.scans().back().pose;

  WindowedOptimizerConfig config;
  config.max_outer_iterations = 5;
  // filter_dynamic_voxels left at its default (false): the classification above is computed but
  // never acted on, so this scan's points still contribute residual terms as usual.
  solve_window(window, config);

  const Sophus::SE3d pose_after = window.scans().back().pose;
  // Even under the "weak correction" effect Task 50 measured for the self-inclusive residual
  // (~1-2mm over a scan's window residency), the pose must move measurably -- confirming the
  // previous test's zero-movement result is actually caused by the filter, not some other reason
  // this scenario happens to leave the scan motionless.
  REQUIRE((pose_before.inverse() * pose_after).log().norm() > 1e-6);
}
