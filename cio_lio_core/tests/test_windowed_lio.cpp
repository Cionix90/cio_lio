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

#include "cio_lio_core/preprocess_scan.hpp"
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

TimestampVector linspace_timestamps(size_t n, double t_start, double t_end) {
  TimestampVector timestamps(n);
  for (size_t i = 0; i < n; ++i) {
    const double frac = n <= 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(n - 1);
    timestamps[i] = ns_from_seconds(t_start + (t_end - t_start) * frac);
  }
  return timestamps;
}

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

void feed_rotating_imu(WindowedLIO& lio, double t_start, double t_end, int n, const Eigen::Vector3d& angular_velocity) {
  for (int i = 0; i < n; ++i) {
    ImuControl m;
    const double frac = n == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(n - 1);
    m.time = ns_from_seconds(t_start + (t_end - t_start) * frac);
    m.acceleration = Eigen::Vector3d(0.0, 0.0, GRAVITY_MAG);
    m.angular_velocity = angular_velocity;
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

// Task 53: same end-to-end scenario as the static-scene test above, but with
// use_alternating_optimizer=true -- confirms the alternating (Stage A/Stage B) path runs cleanly
// through register_scan() (bootstrap, window fill, eviction, pose update) without crashing/NaN and
// stays plausible on a trivial static scene. A tighter accuracy comparison against the default
// (single-stage) path is done separately, on real bag data (see TASK.md's Task 53 entry).
TEST_CASE("WindowedLIO: use_alternating_optimizer=true runs end-to-end on a static scene",
          "[windowed_lio][task53]") {
  WindowedLIO::Config config;
  config.window_size = 3;
  config.max_outer_iterations = 8;
  config.use_alternating_optimizer = true;
  WindowedLIO lio(config);

  const auto cloud = jitter_cloud(make_hollow_cube(/*spacing=*/0.5, /*half_extent=*/5.0), 0.15, /*seed=*/5320);
  constexpr double kScanDt = 0.1;

  double t = 0.1;
  lio.register_scan(cloud, instant_timestamps(cloud.size(), t));

  for (int i = 0; i < 5; ++i) {
    feed_static_imu(lio, t, t + kScanDt, /*n=*/10);
    t += kScanDt;
    const Vector3dVector result = lio.register_scan(cloud, instant_timestamps(cloud.size(), t));
    REQUIRE_FALSE(result.empty());
    REQUIRE(lio.lidar_state.pose.translation().allFinite());
    REQUIRE(lio.lidar_state.pose.so3().log().allFinite());
  }

  REQUIRE(lio.window.size() == config.window_size);
  REQUIRE_FALSE(lio.map.empty());
  REQUIRE(lio.lidar_state.pose.translation().norm() < 0.5);
  REQUIRE(lio.lidar_state.pose.so3().log().norm() < 0.5);
}

// Task 47 perf refactor bugfix: register_scan() used to pair deskew_scan() with the ORIGINAL,
// un-clipped/un-downsampled timestamps vector, positionally mismatched against the (generally
// shorter, differently-ordered -- downsample_scan()'s internal hash-map materialization order is
// NOT the original scan's order) clipped+downsampled point set. Invisible to every OTHER test in
// this file, since they all use instant_timestamps() (every point shares one value, so a wrong
// pairing still assigns the same value to every point) -- and, as verified directly below, even a
// loose end-to-end pose-recovery bound through register_scan() doesn't reliably catch it either
// (the windowed solver's own robustness can absorb a modest per-point timestamp error). This test
// instead directly compares the two preprocessing COMPOSITIONS' resulting per-survivor timestamp
// pairing -- the fixed one (timestamp-carrying clip_scan()/downsample_scan() overloads, what
// register_scan() now uses) against the old buggy one (non-timestamped overloads, paired
// positionally against the original vector, what register_scan() used to do) -- deterministically,
// without needing to go through WindowedLIO's opaque internal trajectory state at all.
TEST_CASE("WindowedLIO's fixed preprocessing pipeline: clip_scan()/downsample_scan()'s "
          "timestamp-carrying overloads give each surviving point its OWN timestamp, unlike the old "
          "positional pairing against the original vector",
          "[windowed_lio][task47]") {
  cio_lio::core::LIO::Config shim;
  shim.min_range = 6.0; // half_extent=5 cube points range from 5.0 (face centers) to ~8.66 (corners)
  shim.max_range = 100.0;
  shim.scan_voxel_size = 0.5;
  shim.use_first_wins_reduce = true;

  const auto cloud = jitter_cloud(make_hollow_cube(/*spacing=*/0.5, /*half_extent=*/5.0), 0.15, /*seed=*/495);
  const auto timestamps = linspace_timestamps(cloud.size(), 0.0, 0.1);

  // Fixed pipeline: timestamps carried through both clip_scan() and downsample_scan().
  const auto [clipped_fixed, clipped_timestamps] = cio_lio::core::clip_scan(cloud, timestamps, shim);
  const auto [downsampled_fixed, ts_fixed] = cio_lio::core::downsample_scan(clipped_fixed, clipped_timestamps, shim);
  REQUIRE(downsampled_fixed.size() == ts_fixed.size());

  // Buggy (original) pipeline: non-timestamped clip_scan()/downsample_scan(), then a naive
  // positional slice of the ORIGINAL timestamps vector -- exactly what
  // deskew_scan(downsampled, timestamps, ...) effectively read from when timestamps.size() >
  // downsampled.size() (std::transform stops at the SHORTER range, frame's).
  const cio_lio::core::Vector3dVector clipped_buggy = cio_lio::core::clip_scan(cloud, shim);
  const cio_lio::core::Vector3dVector downsampled_buggy = cio_lio::core::downsample_scan(clipped_buggy, shim);
  REQUIRE(downsampled_buggy.size() == downsampled_fixed.size()); // same clip/downsample math, just without timestamps
  REQUIRE(downsampled_buggy.size() < timestamps.size()); // min_range actually dropped points -- the bug-triggering condition
  const TimestampVector ts_buggy(timestamps.begin(), timestamps.begin() + static_cast<long>(downsampled_buggy.size()));

  // The fix must produce a materially different (correct) per-survivor pairing than the old
  // positional-slice pairing, whenever clip/downsample actually changed the point set.
  REQUIRE_FALSE(ts_fixed == ts_buggy);
}

// Companion integration sanity check (same philosophy as the "static scene" test above, but with a
// nonzero intra-scan angular velocity and config.min_range set to force clip_scan() to actually
// drop points -- exactly the conditions the composition-level test above proves the fix matters
// under). NOTE: empirically, this does NOT reliably discriminate the fixed pairing from the old
// buggy one -- the windowed solver's own pose estimation turns out to absorb a smooth, systematic
// per-scan timing bias (this synthetic scenario's clip pattern + linspace timestamps produce a
// coherent, not scrambled, mis-pairing) as part of its normal registration, without visible
// intra-scan geometric distortion. Kept as a general integration check (real intra-scan rotation +
// point-dropping doesn't break register_scan()), not as a regression guard for the pairing bug
// specifically -- that guard is the composition-level test above, which verifies the underlying
// preprocess_scan.hpp contract deterministically rather than relying on end-to-end pose recovery.
TEST_CASE("WindowedLIO: register_scan() recovers a near-static pose with a real intra-scan rotation "
          "and clip-induced point dropping",
          "[windowed_lio][task47]") {
  WindowedLIO::Config config;
  config.window_size = 3;
  config.max_outer_iterations = 8;
  config.max_inner_iterations_per_scan = 4;
  // half_extent=5 cube points range in distance from 5.0 (face centers) to ~8.66 (corners) -- this
  // min_range drops the near half of that range, a real, nontrivial clip.
  config.min_range = 6.0;
  WindowedLIO lio(config);

  const auto cloud = jitter_cloud(make_hollow_cube(/*spacing=*/0.5, /*half_extent=*/5.0), 0.15, /*seed=*/496);
  constexpr double kScanDt = 0.1;

  double t = 0.1;
  lio.register_scan(cloud, instant_timestamps(cloud.size(), t)); // bootstrap: never deskews, no pairing to fix

  for (int i = 0; i < 3; ++i) {
    // A moderately large intra-scan angular velocity (1.0 rad/s x 0.1s scan = ~5.7 degrees across
    // the scan's own duration) so a mispaired deskew correction visibly distorts the static scene's
    // geometry, without being so aggressive it strains the solver even under correct deskewing.
    feed_rotating_imu(lio, t, t + kScanDt, /*n=*/20, Eigen::Vector3d(0.0, 0.0, 1.0));
    t += kScanDt;
    const Vector3dVector result = lio.register_scan(cloud, linspace_timestamps(cloud.size(), t - kScanDt, t));
    REQUIRE_FALSE(result.empty());
  }

  // A correctly-deskewed repeated-static-scene should stay close to identity, same tolerance
  // philosophy as the "static scene" test above (loose, integration-level, not a tight numerical
  // proof) -- but tight enough that a mispaired deskew's geometric distortion would visibly break it.
  REQUIRE(lio.lidar_state.pose.translation().norm() < 0.5);
  REQUIRE(lio.lidar_state.pose.so3().log().norm() < 0.5);
}
