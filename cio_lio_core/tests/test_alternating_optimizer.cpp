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

// Task 53, Validation Tests 3/4 + acceptance criteria: monotonicity of the combined cost,
// final-pose consistency (scans[0].pose reflects the LAST executed Stage B step, not an
// intermediate one), T_1-fixed Hessian sizing, and the min_contributors/min_map_points guards
// (Task 53's leave-one-out replacement).

#include "cio_lio_core/alternating_optimizer.hpp"
#include "synthetic_clouds.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <random>

using cio_lio::core::AlternatingOptimizerConfig;
using cio_lio::core::AlternatingOptimizerState;
using cio_lio::core::compute_stage_a;
using cio_lio::core::compute_stage_b;
using cio_lio::core::MultiScanWindow;
using cio_lio::core::optimize_window_alternating;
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

// Shared scenario builder: a map seeded with the world cloud, plus a window of perturbed scans
// registered against it -- mirrors test_stage_equivalence.cpp's setup.
struct Scenario {
  BonxaiLocalMap<CovarianceInformedCell> map;
  MultiScanWindow window;

  explicit Scenario(unsigned int rng_seed)
      : map(localMapConfiguration{.voxel_size = 0.8, .clipping_distance = 1000.0, .single_cell_search = false}),
        window(map, /*window_size=*/4) {
    const auto world_points = cio_lio::tests::make_hollow_cube(/*spacing=*/0.2, /*half_extent=*/2.0);
    map.update(world_points, Sophus::SE3d());

    const std::vector<Sophus::SE3d> ground_truth_poses = {
        Sophus::SE3d(),
        Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.04)), Eigen::Vector3d(0.10, 0.0, 0.0)),
        Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.08)), Eigen::Vector3d(0.20, 0.05, 0.0)),
        Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.12)), Eigen::Vector3d(0.30, 0.10, 0.0)),
    };
    std::mt19937 rng(rng_seed);
    std::uniform_real_distribution<double> trans_noise(-0.06, 0.06);
    std::uniform_real_distribution<double> rot_noise(-0.03, 0.03);
    for (const auto& gt_pose : ground_truth_poses) {
      const Vector3dVector local_points = transform_points(world_points, gt_pose.inverse());
      const Sophus::SE3d perturbation(
          Sophus::SO3d::exp(Eigen::Vector3d(rot_noise(rng), rot_noise(rng), rot_noise(rng))),
          Eigen::Vector3d(trans_noise(rng), trans_noise(rng), trans_noise(rng)));
      window.push_scan(local_points, perturbation * gt_pose);
    }
  }
};

} // namespace

TEST_CASE("alternating_optimizer: combined cost decreases most outer iterations, "
          "consecutive_non_decrease stays bounded",
          "[alternating_optimizer][task53]") {
  Scenario scenario(5310);

  AlternatingOptimizerConfig config;
  AlternatingOptimizerState state;

  std::vector<double> costs;
  int max_seen_non_decrease = 0;
  constexpr int kOuterIterations = 15;
  for (int i = 0; i < kOuterIterations; ++i) {
    AlternatingOptimizerConfig one_step_config = config;
    one_step_config.max_outer_iterations = 1;
    optimize_window_alternating(scenario.window, one_step_config, state);
    costs.push_back(state.prev_combined_cost);
    max_seen_non_decrease = std::max(max_seen_non_decrease, state.consecutive_non_decrease);
  }

  int decreases = 0;
  for (size_t i = 1; i < costs.size(); ++i) {
    if (costs[i] < costs[i - 1]) {
      ++decreases;
    }
  }
  CAPTURE(costs, max_seen_non_decrease);
  REQUIRE(decreases > static_cast<int>(costs.size() / 2)); // most iterations improve
  REQUIRE(max_seen_non_decrease < kOuterIterations); // bounded, not growing every single iteration
}

TEST_CASE("alternating_optimizer: scans[0].pose reflects the last EXECUTED Stage B step, "
          "not an intermediate one",
          "[alternating_optimizer][task53]") {
  Scenario scenario(5311);
  const Sophus::SE3d pose0_before = scenario.window.scans()[0].pose;

  // Independently compute what Stage B's very first step should be (same config/damping the loop
  // itself uses for its first, consecutive_non_decrease==0 iteration).
  AlternatingOptimizerConfig config;
  const auto stage_b = compute_stage_b(scenario.window, Sophus::SE3d(), config.min_map_points);
  Eigen::Matrix6d H_damped = stage_b.H;
  H_damped.diagonal().array() += config.levenberg_marquardt_damping;
  const Eigen::Vector6d delta_xi_b = H_damped.ldlt().solve(-stage_b.b);
  const Sophus::SE3d expected_step = Sophus::SE3d::exp(delta_xi_b);
  const Sophus::SE3d expected_pose0 = expected_step * pose0_before;

  // Run for exactly one outer iteration (forces an "early stop" relative to the config's own
  // max_outer_iterations, matching the early-convergence-break scenario this test targets).
  config.max_outer_iterations = 1;
  AlternatingOptimizerState state;
  optimize_window_alternating(scenario.window, config, state);

  const Sophus::SE3d& pose0_after = scenario.window.scans()[0].pose;
  REQUIRE((expected_pose0.inverse() * pose0_after).log().norm() < 1e-9);
}

TEST_CASE("alternating_optimizer: compute_stage_a() Hessian is sized 6*(n-1), scan 0 is never a "
          "free variable",
          "[alternating_optimizer][task53]") {
  Scenario scenario(5312);
  const size_t n = scenario.window.scans().size();
  const auto stage_a = compute_stage_a(scenario.window, /*min_contributors=*/2, 0.0, 0.0);
  REQUIRE(static_cast<size_t>(stage_a.H.rows()) == 6 * (n - 1));
  REQUIRE(static_cast<size_t>(stage_a.H.cols()) == 6 * (n - 1));
  REQUIRE(static_cast<size_t>(stage_a.b.size()) == 6 * (n - 1));

  // A large, artificial perturbation applied ONLY to scan 0 must never appear reflected in H's
  // sizing/structure -- it isn't a variable at all, so there is no block index for it to corrupt.
  scenario.window.scans()[0].pose =
      Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(1.0, 1.0, 1.0)), Eigen::Vector3d(50.0, 50.0, 50.0));
  const auto stage_a_after = compute_stage_a(scenario.window, /*min_contributors=*/2, 0.0, 0.0);
  REQUIRE(static_cast<size_t>(stage_a_after.H.rows()) == 6 * (n - 1));
}

TEST_CASE("alternating_optimizer: min_contributors excludes a single-scan voxel from Stage A",
          "[alternating_optimizer][task53]") {
  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 0.8, .clipping_distance = 1000.0, .single_cell_search = false});
  MultiScanWindow window(map, /*window_size=*/2);

  // Two scans sharing NO voxels at all (spatially disjoint clusters) -- every voxel has exactly 1
  // contributor, so min_contributors=2 must exclude everything (H/b stay exactly zero).
  const auto cluster_a = cio_lio::tests::make_hollow_cube(/*spacing=*/0.2, /*half_extent=*/0.5);
  Vector3dVector cluster_b;
  for (const auto& p : cluster_a) {
    cluster_b.push_back(p + Eigen::Vector3d(100.0, 100.0, 100.0));
  }
  window.push_scan(cluster_a, Sophus::SE3d());
  window.push_scan(cluster_b, Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(100.0, 100.0, 100.0)));

  const auto stage_a = compute_stage_a(window, /*min_contributors=*/2, 0.0, 0.0);
  REQUIRE(stage_a.cost == 0.0);
  REQUIRE(stage_a.H.isZero(1e-12));
  REQUIRE(stage_a.b.isZero(1e-12));

  // With min_contributors=1 (degenerate, effectively disabling the guard), the SAME voxels
  // contribute -- a non-regression sanity check that the guard, not something else, was excluding
  // them.
  const auto stage_a_lenient = compute_stage_a(window, /*min_contributors=*/1, 0.0, 0.0);
  REQUIRE(stage_a_lenient.cost > 0.0);
}

TEST_CASE("alternating_optimizer: min_map_points excludes a below-threshold map voxel from Stage B",
          "[alternating_optimizer][task53]") {
  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = 0.8, .clipping_distance = 1000.0, .single_cell_search = false});
  // Seed the map with a single point (count=1, far below any reasonable min_map_points).
  map.update(Vector3dVector{Eigen::Vector3d(0.1, 0.1, 0.1)}, Sophus::SE3d());

  MultiScanWindow window(map, /*window_size=*/1);
  const auto cluster = cio_lio::tests::make_hollow_cube(/*spacing=*/0.2, /*half_extent=*/0.5);
  window.push_scan(cluster, Sophus::SE3d());

  const auto stage_b_strict = compute_stage_b(window, Sophus::SE3d(), /*min_map_points=*/5);
  REQUIRE(stage_b_strict.cost == 0.0);
  REQUIRE(stage_b_strict.H.isZero(1e-12));

  const auto stage_b_lenient = compute_stage_b(window, Sophus::SE3d(), /*min_map_points=*/1);
  REQUIRE(stage_b_lenient.cost > 0.0);
}
