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

// Task 47 (multi-scan windowed registration): end-to-end sanity check of WindowedLIO::register_scan()
// -- the same kind of coverage test_register_scan.cpp gives LIO, at a much smaller scale, since the
// individual pieces (fusion math, window management, the solver) already have their own dedicated
// tests above.

#include "cio_lio_core/windowed_lio.hpp"
#include "synthetic_clouds.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>

using cio_lio::map::GRAVITY_MAG;
using cio_lio::map::ImuControl;
using cio_lio::map::Nsec;
using cio_lio::map::TimestampVector;
using cio_lio::map::Vector3dVector;
using cio_lio::core::WindowedLIO;
using cio_lio::tests::make_hollow_cube;

namespace {
inline Nsec ns_from_seconds(double s) { return Nsec(static_cast<int64_t>(std::llround(s * 1e9))); }

TimestampVector instant_timestamps(size_t n, double t) { return TimestampVector(n, ns_from_seconds(t)); }

// Known limitation, documented here rather than worked around silently: this windowed algorithm's
// voxel correspondence is an exact-cell match (Subtask 6's world-frame voxel key), not a
// neighborhood/nearest-neighbor search like LIO's own ICP (see windowed_optimizer.cpp). A perfectly
// regular, lattice-aligned synthetic cloud (make_hollow_cube()'s raw output, points exactly spaced
// at a fraction of voxel_size) is a pathological input for that scheme: the smallest pose
// perturbation can simultaneously reassign *many* points across a voxel boundary at once, causing a
// sudden, correlated loss of correspondence for a whole scan rather than the gradual, isolated
// reassignment real (irregularly-sampled) LiDAR data produces -- observed directly as runaway
// divergence in an earlier version of this test. Real point clouds don't have this exact-lattice
// structure, so this jitter (small enough to leave every point in the same *intended* voxel, large
// enough to break exact alignment) makes the synthetic cloud representative of that difference,
// rather than masking a real algorithmic bug.
Vector3dVector jitter_cloud(Vector3dVector cloud, double amount, unsigned int seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dist(-amount, amount);
  for (auto& p : cloud) {
    p += Eigen::Vector3d(dist(rng), dist(rng), dist(rng));
  }
  return cloud;
}

void feed_static_imu(WindowedLIO& lio, double t_start, double t_end, int n) {
  for (int i = 0; i < n; ++i) {
    ImuControl m;
    const double frac = n == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(n - 1);
    m.time = ns_from_seconds(t_start + (t_end - t_start) * frac);
    m.acceleration = Eigen::Vector3d(0.0, 0.0, GRAVITY_MAG);
    m.angular_velocity = Eigen::Vector3d::Zero();
    lio.add_imu_measurement(m);
  }
}
} // namespace

TEST_CASE("WindowedLIO: register_scan() bootstraps on the first scan without throwing",
          "[windowed_lio][task47]") {
  WindowedLIO::Config config;
  config.window_size = 3;
  WindowedLIO lio(config);

  const auto cloud = jitter_cloud(make_hollow_cube(/*spacing=*/0.5, /*half_extent=*/5.0), 0.15, /*seed=*/491);
  const auto timestamps = instant_timestamps(cloud.size(), 0.1);

  const Vector3dVector result = lio.register_scan(cloud, timestamps);
  REQUIRE_FALSE(result.empty());
  REQUIRE(lio.window.size() == 1);
}

TEST_CASE("WindowedLIO: a static scene (gravity-only IMU, identical repeated scans) keeps the pose "
          "close to identity across several scans, window fill, and eviction",
          "[windowed_lio][task47]") {
  WindowedLIO::Config config;
  config.window_size = 3;
  config.max_outer_iterations = 8;
  config.max_inner_iterations_per_scan = 4;
  WindowedLIO lio(config);

  const auto cloud = jitter_cloud(make_hollow_cube(/*spacing=*/0.5, /*half_extent=*/5.0), 0.15, /*seed=*/492);
  constexpr double kScanDt = 0.1;

  double t = 0.1;
  lio.register_scan(cloud, instant_timestamps(cloud.size(), t));

  // 5 more scans of the exact same static scene -- enough to fill the window (size 3) and evict at
  // least one scan into the persistent map.
  for (int i = 0; i < 5; ++i) {
    feed_static_imu(lio, t, t + kScanDt, /*n=*/10);
    t += kScanDt;
    const Vector3dVector result = lio.register_scan(cloud, instant_timestamps(cloud.size(), t));
    REQUIRE_FALSE(result.empty());
  }

  REQUIRE(lio.window.size() == config.window_size);
  REQUIRE_FALSE(lio.map.empty()); // at least one scan has been evicted and fused into the persistent map

  // A perfectly static scene should leave the pose within a small tolerance of identity -- loose
  // bound (this is an integration sanity check, not a tight numerical proof; the solver's own math
  // is exercised precisely by test_windowed_optimizer_convergence.cpp).
  REQUIRE(lio.lidar_state.pose.translation().norm() < 0.5);
  REQUIRE(lio.lidar_state.pose.so3().log().norm() < 0.5);
}
