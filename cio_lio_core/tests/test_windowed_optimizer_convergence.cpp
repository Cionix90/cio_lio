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

// Task 47 (multi-scan windowed registration), Validation Test 4: the windowed solver, given a
// perturbed initial guess for each scan's pose but exact per-scan point correspondence to a common
// scene, must converge back to a mutually consistent alignment -- i.e. jointly optimizing scans
// against each other's (leave-one-out fused) evidence actually reduces relative pose error, not
// just leaves it unchanged or diverges.

#include "cio_lio_core/windowed_optimizer.hpp"
#include "synthetic_clouds.hpp"
#include <catch2/catch_test_macros.hpp>
#include <random>

using cio_lio::core::MultiScanWindow;
using cio_lio::core::solve_window;
using cio_lio::core::WindowedOptimizerConfig;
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

TEST_CASE("windowed_optimizer: solve_window reduces relative pose error from a perturbed initial guess",
          "[windowed_optimizer][task47]") {
  // A dense-ish scene every scan observes fully (same world points, expressed in each scan's own
  // local/sensor frame via the inverse of its ground-truth pose) -- exercises the joint leave-one-out
  // alignment without needing a realistic partial-overlap sensor model.
  const auto world_points = cio_lio::tests::make_hollow_cube(/*spacing=*/0.4, /*half_extent=*/3.0);

  const std::vector<Sophus::SE3d> ground_truth_poses = {
      Sophus::SE3d(),
      Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.05)), Eigen::Vector3d(0.15, 0.0, 0.0)),
      Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.10)), Eigen::Vector3d(0.30, 0.05, 0.0)),
  };

  std::mt19937 rng(474);
  std::uniform_real_distribution<double> trans_noise(-0.08, 0.08);
  std::uniform_real_distribution<double> rot_noise(-0.03, 0.03);

  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 0.4, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/ground_truth_poses.size(), /*voxel_size=*/0.4);

  for (const auto& gt_pose : ground_truth_poses) {
    const Vector3dVector local_points = transform_points(world_points, gt_pose.inverse());
    const Sophus::SE3d perturbation(
        Sophus::SO3d::exp(Eigen::Vector3d(rot_noise(rng), rot_noise(rng), rot_noise(rng))),
        Eigen::Vector3d(trans_noise(rng), trans_noise(rng), trans_noise(rng)));
    window.push_scan(local_points, perturbation * gt_pose);
  }

  // Relative pose error (scan 0 as anchor) before optimizing.
  auto relative_error = [&](size_t i) {
    const Sophus::SE3d gt_relative = ground_truth_poses[0].inverse() * ground_truth_poses[i];
    const Sophus::SE3d est_relative = window.scans()[0].pose.inverse() * window.scans()[i].pose;
    return (gt_relative.inverse() * est_relative).log().norm();
  };

  const double error_before_1 = relative_error(1);
  const double error_before_2 = relative_error(2);
  REQUIRE(error_before_1 > 1e-3); // sanity: the perturbation actually introduced meaningful error

  WindowedOptimizerConfig config;
  config.max_outer_iterations = 15;
  config.max_inner_iterations_per_scan = 8;
  solve_window(window, config);

  const double error_after_1 = relative_error(1);
  const double error_after_2 = relative_error(2);

  REQUIRE(error_after_1 < error_before_1 * 0.5);
  REQUIRE(error_after_2 < error_before_2 * 0.5);
}
