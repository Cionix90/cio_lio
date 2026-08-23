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

// Task 53, Validation Test 2: compute_stage_a()'s reported cost must match an independent,
// from-scratch summation over raw per-point residuals (sum_k (x_k-target_mean)^T*Omega*
// (x_k-target_mean)) -- the algebraic (parallel-axis/bias-variance) decomposition into a
// mean-quadratic term plus a trace(Omega*covariance_sum) term guarantees this in theory; this test
// confirms it in practice, including the min_contributors voxel-exclusion guard being applied
// consistently on both sides of the comparison.

#include "cio_lio_core/stage_a_alignment.hpp"
#include "cio_lio_core/stage_b_alignment.hpp"
#include "cio_lio_core/voxel_map_stats.hpp"
#include "synthetic_clouds.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <random>
#include <unordered_map>
#include <unordered_set>

using cio_lio::core::compute_stage_a;
using cio_lio::core::compute_stage_b;
using cio_lio::core::information_from_gaussian;
using cio_lio::core::MultiScanWindow;
using cio_lio::map::BonxaiLocalMap;
using cio_lio::map::CovarianceInformedCell;
using cio_lio::map::localMapConfiguration;
using cio_lio::map::Vector3dVector;

namespace {
Vector3dVector transform_points(const Vector3dVector& points, const Sophus::SE3d& pose) {
  Vector3dVector out;
  out.reserve(points.size());
  for (const auto& p : points) {
    out.push_back(pose * p);
  }
  return out;
}
} // namespace

TEST_CASE("stage_a_alignment: compute_stage_a() cost matches a direct raw-point-residual summation",
          "[stage_a_alignment][task53]") {
  // Voxel size (0.8) deliberately coarser than the point spacing (0.2) -- each scan contributes
  // MULTIPLE points to most voxels, so the trace (covariance-mismatch) term is genuinely exercised,
  // not trivially zero.
  const auto world_points = cio_lio::tests::make_hollow_cube(/*spacing=*/0.2, /*half_extent=*/2.0);

  const std::vector<Sophus::SE3d> ground_truth_poses = {
      Sophus::SE3d(),
      Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.04)), Eigen::Vector3d(0.10, 0.0, 0.0)),
      Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.08)), Eigen::Vector3d(0.20, 0.05, 0.0)),
  };

  std::mt19937 rng(5301);
  std::uniform_real_distribution<double> trans_noise(-0.05, 0.05);
  std::uniform_real_distribution<double> rot_noise(-0.02, 0.02);

  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 0.8, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/ground_truth_poses.size());

  for (const auto& gt_pose : ground_truth_poses) {
    const Vector3dVector local_points = transform_points(world_points, gt_pose.inverse());
    const Sophus::SE3d perturbation(
        Sophus::SO3d::exp(Eigen::Vector3d(rot_noise(rng), rot_noise(rng), rot_noise(rng))),
        Eigen::Vector3d(trans_noise(rng), trans_noise(rng), trans_noise(rng)));
    window.push_scan(local_points, perturbation * gt_pose);
  }

  constexpr int kMinContributors = 2;
  const auto stage_a = compute_stage_a(window, kMinContributors, /*imu_translation_weight=*/0.0,
                                       /*imu_rotation_weight=*/0.0);

  // Independent reference: which voxels have >= kMinContributors DISTINCT contributing scans
  // (mirrors compute_stage_a()'s own guard, applied here from scratch against raw scan.points).
  const auto& scans = window.scans();
  const size_t n = scans.size();
  std::unordered_map<Eigen::Vector3i, std::unordered_set<size_t>, cio_lio::map::VoxelHash> voxel_contributors;
  for (size_t i = 0; i < n; ++i) {
    for (const auto& pt : scans[i].points) {
      voxel_contributors[pt.world_coord].insert(i);
    }
  }

  double reference_cost = 0.0;
  for (size_t i = 1; i < n; ++i) { // scan 0 is the fixed anchor, excluded from the residual set
    for (const auto& pt : scans[i].points) {
      if (voxel_contributors.at(pt.world_coord).size() < static_cast<size_t>(kMinContributors)) {
        continue;
      }
      const auto& target = window.window_aggregate().at(pt.world_coord);
      const Eigen::Matrix3d omega = information_from_gaussian(target);
      const Eigen::Vector3d world_point = scans[i].pose * pt.local;
      const Eigen::Vector3d residual = world_point - target.mean;
      reference_cost += residual.transpose() * omega * residual;
    }
  }

  REQUIRE_THAT(stage_a.cost, Catch::Matchers::WithinRel(reference_cost, 1e-9));
}

TEST_CASE("stage_b_alignment: compute_stage_b() cost matches a direct raw-point-residual summation",
          "[stage_b_alignment][task53]") {
  const auto world_points = cio_lio::tests::make_hollow_cube(/*spacing=*/0.2, /*half_extent=*/2.0);

  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 0.8, .clipping_distance = 1000.0, .single_cell_search = false});
  // Seed the persistent map with the SAME structure the window is registered against (identity
  // pose, matching ground_truth_poses[0] below) -- gives realistic, non-degenerate residuals.
  map.update(world_points, Sophus::SE3d());

  const std::vector<Sophus::SE3d> ground_truth_poses = {
      Sophus::SE3d(),
      Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.04)), Eigen::Vector3d(0.10, 0.0, 0.0)),
      Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.08)), Eigen::Vector3d(0.20, 0.05, 0.0)),
  };
  std::mt19937 rng(5302);
  std::uniform_real_distribution<double> trans_noise(-0.05, 0.05);
  std::uniform_real_distribution<double> rot_noise(-0.02, 0.02);

  MultiScanWindow window(map, /*window_size=*/ground_truth_poses.size());
  for (const auto& gt_pose : ground_truth_poses) {
    const Vector3dVector local_points = transform_points(world_points, gt_pose.inverse());
    const Sophus::SE3d perturbation(
        Sophus::SO3d::exp(Eigen::Vector3d(rot_noise(rng), rot_noise(rng), rot_noise(rng))),
        Eigen::Vector3d(trans_noise(rng), trans_noise(rng), trans_noise(rng)));
    window.push_scan(local_points, perturbation * gt_pose);
  }

  const Sophus::SE3d delta_T(Sophus::SO3d::exp(Eigen::Vector3d(0.01, -0.02, 0.03)),
                             Eigen::Vector3d(0.03, -0.01, 0.02));
  constexpr int kMinMapPoints = 5;
  const auto stage_b = compute_stage_b(window, delta_T, kMinMapPoints);

  // Independent reference: every point of EVERY in-window scan (Stage B treats the whole window as
  // one rigid block -- no scan-0 exclusion, unlike Stage A), transformed by delta_T*scan.pose,
  // against the map's own per-voxel aggregate (only where it meets kMinMapPoints).
  double reference_cost = 0.0;
  for (const auto& scan : window.scans()) {
    for (const auto& pt : scan.points) {
      const Eigen::Vector3d representative =
          cio_lio::map::voxel_center(pt.world_coord, window.voxel_size());
      const auto map_stats = map.get_voxel_aggregate(representative);
      if (!map_stats.has_value() || map_stats->count < kMinMapPoints) {
        continue;
      }
      const Eigen::Matrix3d omega = information_from_gaussian(*map_stats);
      const Eigen::Vector3d world_point = delta_T * (scan.pose * pt.local);
      const Eigen::Vector3d residual = world_point - map_stats->mean;
      reference_cost += residual.transpose() * omega * residual;
    }
  }

  REQUIRE_THAT(stage_b.cost, Catch::Matchers::WithinRel(reference_cost, 1e-9));
}
