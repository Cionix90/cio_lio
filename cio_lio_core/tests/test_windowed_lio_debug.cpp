#include "cio_lio_core/multi_scan_window.hpp"
#include "cio_lio_core/windowed_optimizer.hpp"
#include "synthetic_clouds.hpp"
#include <catch2/catch_test_macros.hpp>
#include <iostream>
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

// Reproduces WindowedLIO::register_scan()'s sliding pattern (push, solve, pop) over MANY cycles,
// with a real forward-moving trajectory (not the static-repeat scenario test_windowed_lio.cpp
// uses), to see whether the same real-bag divergence reproduces in a fast, debuggable, non-ROS
// setting.
TEST_CASE("DEBUG sliding window over a moving trajectory", "[.debug]") {
  const auto world_points = cio_lio::tests::make_hollow_cube(/*spacing=*/0.4, /*half_extent=*/8.0);
  const double voxel_size = 0.5;
  constexpr size_t kWindowSize = 5;
  constexpr int kNumScans = 150;

  BonxaiLocalMap<CovarianceInformedCell> map(
      localMapConfiguration{.voxel_size = voxel_size, .clipping_distance = 100.0, .single_cell_search = true});
  MultiScanWindow window(map, kWindowSize);

  WindowedOptimizerConfig config;
  config.max_outer_iterations = 10;
  config.max_inner_iterations_per_scan = 5;

  std::mt19937 rng(600);
  std::uniform_real_distribution<double> noise(-0.15, 0.15);

  Sophus::SE3d gt_pose; // ground truth, starts at identity
  for (int i = 0; i < kNumScans; ++i) {
    // Forward motion with a gentle turn -- ~0.3m/scan forward, ~2deg/scan yaw.
    const Sophus::SE3d gt_step(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.035)), Eigen::Vector3d(0.3, 0.0, 0.0));
    gt_pose = gt_pose * gt_step;

    const Vector3dVector local_points = transform_points(world_points, gt_pose.inverse());
    const Sophus::SE3d prediction_noise(
        Sophus::SO3d::exp(Eigen::Vector3d(noise(rng), noise(rng), noise(rng))),
        Eigen::Vector3d(noise(rng), noise(rng), noise(rng)));
    const Sophus::SE3d predicted_pose = prediction_noise * gt_pose;

    window.push_scan(local_points, predicted_pose);
    solve_window(window, config);
    window.pop_oldest_if_full();

    const Sophus::SE3d& solved_pose = window.scans().back().pose;
    const double pos_error = (gt_pose.inverse() * solved_pose).translation().norm();
    std::cerr << "[DBG] scan=" << i << " window.size=" << window.size() << " gt_t=" << gt_pose.translation().transpose()
              << " solved_t=" << solved_pose.translation().transpose() << " pos_error=" << pos_error << "\n";

    if (pos_error > 1e6) {
      break; // already diverged beyond any doubt -- no point continuing
    }
  }
}
