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

#include "eigen_approx.hpp"
#include "cio_lio_core/lio.hpp"
#include "synthetic_clouds.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>

using cio_lio::core::GRAVITY_MAG;
using cio_lio::core::ImuControl;
using cio_lio::core::LIO;
using cio_lio::core::Nsec;
using cio_lio::core::TimestampVector;
using cio_lio::core::to_seconds;
using cio_lio::core::Vector3dVector;
using cio_lio::tests::approx_equal;
using cio_lio::tests::make_hollow_cube;
using Catch::Matchers::WithinAbs;

namespace {
inline Nsec ns_from_seconds(double s) { return Nsec(static_cast<int64_t>(std::llround(s * 1e9))); }
}

namespace {
// dt between consecutive scans, used to derive the IMU values that produce a
// given initial-guess pose. With v0 = 0 the kinematic model collapses to
//   tau.head = a * DT^2 / 2,  tau.tail = omega * DT,  initial_guess = SE3::exp(tau).
constexpr double DT = 1.0;
constexpr double FIRST_SCAN_END = 0.1;
constexpr double SECOND_SCAN_END = FIRST_SCAN_END + DT;

TimestampVector linspace_timestamps(size_t n, double t_start, double t_end) {
  TimestampVector ts;
  ts.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    const double frac = n == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(n - 1);
    ts.emplace_back(ns_from_seconds(t_start + (t_end - t_start) * frac));
  }
  return ts;
}

// Single-instant timestamps for the second scan: deskewing reduces to identity
// when every point shares end_time.
TimestampVector instant_timestamps(size_t n, double t) {
  return TimestampVector(n, ns_from_seconds(t));
}

void feed_imu(LIO& lio, double t_start, double t_end, int n,
              const Eigen::Vector3d& acceleration, const Eigen::Vector3d& angular_velocity) {
  for (int i = 0; i < n; ++i) {
    ImuControl m;
    const double frac = n == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(n - 1);
    m.time = ns_from_seconds(t_start + (t_end - t_start) * frac);
    m.acceleration = acceleration;
    m.angular_velocity = angular_velocity;
    lio.add_imu_measurement(m);
  }
}

void feed_static_imu(LIO& lio, double t_start, double t_end, int n) {
  feed_imu(lio, t_start, t_end, n, {0.0, 0.0, GRAVITY_MAG}, Eigen::Vector3d::Zero());
}

// Same as feed_imu but with per-sample Gaussian noise added to accel and gyro.
// Seed is fixed at the call site so the test is deterministic.
void feed_imu_noisy(LIO& lio, double t_start, double t_end, int n,
                    const Eigen::Vector3d& acceleration, const Eigen::Vector3d& angular_velocity,
                    double accel_stddev, double gyro_stddev, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> a_noise(0.0, accel_stddev);
  std::normal_distribution<double> g_noise(0.0, gyro_stddev);
  for (int i = 0; i < n; ++i) {
    ImuControl m;
    const double frac = n == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(n - 1);
    m.time = ns_from_seconds(t_start + (t_end - t_start) * frac);
    m.acceleration = acceleration + Eigen::Vector3d{a_noise(rng), a_noise(rng), a_noise(rng)};
    m.angular_velocity = angular_velocity + Eigen::Vector3d{g_noise(rng), g_noise(rng), g_noise(rng)};
    lio.add_imu_measurement(m);
  }
}

// Noise levels for the [!mayfail] robustness variants. Small enough that ICP
// should still close the gap to ground truth; large enough to perturb the
// IMU-derived initial guess noticeably.
constexpr double NOISY_ACCEL_STDDEV = 0.05; // m/s^2
constexpr double NOISY_GYRO_STDDEV = 5e-3;  // rad/s

// Shared body for the Task 30 preprocessing-option correctness checks below: same combined
// translation+rotation scenario as "Full SE(3): translation + rotation combined", just
// parameterized on cfg so each option (and their combination) can be exercised without
// duplicating the whole scenario per flag.
Sophus::SE3d run_full_se3_case(LIO::Config cfg) {
  cfg.voxel_size = 0.3;
  cfg.scan_voxel_size = 0.3;
  LIO lio(cfg);
  const auto cloud = make_hollow_cube();

  lio.register_scan(cloud, linspace_timestamps(cloud.size(), 0.0, FIRST_SCAN_END));

  const double yaw = 3.0 * M_PI / 180.0;
  const Eigen::Vector3d t(0.5, 0.3, 0.0);
  const Eigen::Vector3d a_body = 2.0 * t / (DT * DT);
  const Eigen::Vector3d imu_accel = a_body + Eigen::Vector3d{0.0, 0.0, GRAVITY_MAG};
  const Eigen::Vector3d omega(0.0, 0.0, yaw / DT);
  feed_imu(lio, FIRST_SCAN_END + 0.05, SECOND_SCAN_END - 0.05, 10, imu_accel, omega);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(yaw), t);
  const Sophus::SE3d T_inv = T_expected.inverse();
  Vector3dVector cloud2;
  cloud2.reserve(cloud.size());
  for (const auto& p : cloud) {
    cloud2.emplace_back(T_inv * p);
  }
  lio.register_scan(cloud2, instant_timestamps(cloud2.size(), SECOND_SCAN_END));
  return lio.lidar_state.pose;
}
} // namespace

TEST_CASE("First scan: empty map -> populated, single pose at lidar_state.time", "[register_scan]") {
  LIO::Config cfg{};
  cfg.voxel_size = 0.3; // o altro valore coerente con lo spacing di make_hollow_cube
  cfg.scan_voxel_size = 0.3;
  LIO lio(cfg);
  const auto cloud = make_hollow_cube();
  const auto ts = linspace_timestamps(cloud.size(), 0.0, FIRST_SCAN_END);

  REQUIRE(lio.map.empty());
  REQUIRE(lio.poses_with_timestamps.empty());

  lio.register_scan(cloud, ts);

  REQUIRE_FALSE(lio.map.empty());
  REQUIRE(lio.poses_with_timestamps.size() == 1);
  REQUIRE_THAT(to_seconds(lio.lidar_state.time), WithinAbs(FIRST_SCAN_END, 1e-9));
  REQUIRE(approx_equal(lio.lidar_state.pose, Sophus::SE3d{}, 1e-12));
  REQUIRE_THAT(to_seconds(lio.poses_with_timestamps[0].first), WithinAbs(FIRST_SCAN_END, 1e-9));
}

TEST_CASE("Identity registration: same cloud twice -> pose ~= identity", "[register_scan]") {
  LIO::Config cfg{};
  cfg.voxel_size = 0.3; // o altro valore coerente con lo spacing di make_hollow_cube
  cfg.scan_voxel_size = 0.3;
  LIO lio(cfg);
  const auto cloud = make_hollow_cube();

  lio.register_scan(cloud, linspace_timestamps(cloud.size(), 0.0, FIRST_SCAN_END));
  feed_static_imu(lio, FIRST_SCAN_END + 0.05, SECOND_SCAN_END - 0.05, 10);
  lio.register_scan(cloud, instant_timestamps(cloud.size(), SECOND_SCAN_END));

  REQUIRE(lio.poses_with_timestamps.size() == 2);
  REQUIRE(lio.lidar_state.pose.translation().norm() < 1e-2);
  REQUIRE(lio.lidar_state.pose.so3().log().norm() < 1e-3);
}

TEST_CASE("deskew = false: register_scan still produces a valid pose", "[register_scan]") {
  LIO::Config cfg{};
  cfg.voxel_size = 0.3; // o altro valore coerente con lo spacing di make_hollow_cube
  cfg.scan_voxel_size = 0.3;
  cfg.deskew = false;
  LIO lio(cfg);
  const auto cloud = make_hollow_cube();

  lio.register_scan(cloud, linspace_timestamps(cloud.size(), 0.0, FIRST_SCAN_END));
  feed_static_imu(lio, FIRST_SCAN_END + 0.05, SECOND_SCAN_END - 0.05, 10);
  lio.register_scan(cloud, instant_timestamps(cloud.size(), SECOND_SCAN_END));

  REQUIRE(lio.poses_with_timestamps.size() == 2);
  REQUIRE(lio.lidar_state.pose.translation().norm() < 1e-2);
  REQUIRE(lio.lidar_state.pose.so3().log().norm() < 1e-3);
}

TEST_CASE("Pure translation: recover +1m in x", "[register_scan]") {
  LIO::Config cfg{};
  cfg.voxel_size = 0.3; // o altro valore coerente con lo spacing di make_hollow_cube
  cfg.scan_voxel_size = 0.3;
  LIO lio(cfg);
  const auto cloud = make_hollow_cube();

  lio.register_scan(cloud, linspace_timestamps(cloud.size(), 0.0, FIRST_SCAN_END));

  // Body accel a such that a * DT^2 / 2 = 1m in x  =>  a = 2 m/s^2. Add gravity for
  // the raw IMU value so compensated body accel comes out to (a, 0, 0).
  const Eigen::Vector3d t(1.0, 0.0, 0.0);
  const Eigen::Vector3d a_body = 2.0 * t / (DT * DT);
  const Eigen::Vector3d imu_accel = a_body + Eigen::Vector3d{0.0, 0.0, GRAVITY_MAG};
  feed_imu(lio, FIRST_SCAN_END + 0.05, SECOND_SCAN_END - 0.05, 10, imu_accel, Eigen::Vector3d::Zero());

  Vector3dVector cloud2;
  cloud2.reserve(cloud.size());
  for (const auto& p : cloud) {
    cloud2.emplace_back(p - t);
  }
  lio.register_scan(cloud2, instant_timestamps(cloud2.size(), SECOND_SCAN_END));

  const auto& pose = lio.lidar_state.pose;
  REQUIRE(approx_equal(pose.translation(), t, 1e-2));
  REQUIRE(pose.so3().log().norm() < 1e-2);
}

TEST_CASE("Rejected ICP update falls back to the IMU-based prior state", "[register_scan]") {
  LIO::Config cfg{};
  cfg.voxel_size = 0.3;
  cfg.scan_voxel_size = 0.3;
  cfg.max_pose_delta = 0.0;
  LIO lio(cfg);
  const auto cloud = make_hollow_cube();

  lio.register_scan(cloud, linspace_timestamps(cloud.size(), 0.0, FIRST_SCAN_END));

  const Eigen::Vector3d t(1.0, 0.0, 0.0);
  const Eigen::Vector3d a_body = 2.0 * t / (DT * DT);
  const Eigen::Vector3d imu_accel = a_body + Eigen::Vector3d{0.0, 0.0, GRAVITY_MAG};
  feed_imu(lio, FIRST_SCAN_END + 0.05, SECOND_SCAN_END - 0.05, 10, imu_accel, Eigen::Vector3d::Zero());

  Vector3dVector cloud2;
  cloud2.reserve(cloud.size());
  for (const auto& p : cloud) {
    cloud2.emplace_back(p - 2.0 * t);
  }
  lio.register_scan(cloud2, instant_timestamps(cloud2.size(), SECOND_SCAN_END));

  const auto& pose = lio.lidar_state.pose;
  REQUIRE(approx_equal(pose.translation(), t, 5e-2));
  REQUIRE(pose.so3().log().norm() < 5e-2);
}

TEST_CASE("Pure rotation: recover 5 deg yaw", "[register_scan]") {
  LIO::Config cfg{};
  cfg.voxel_size = 0.3; // o altro valore coerente con lo spacing di make_hollow_cube
  cfg.scan_voxel_size = 0.3;
  LIO lio(cfg);
  const auto cloud = make_hollow_cube();

  lio.register_scan(cloud, linspace_timestamps(cloud.size(), 0.0, FIRST_SCAN_END));

  // omega * DT = yaw (5 deg) about z  =>  omega = yaw/DT rad/s.
  const double yaw = 5.0 * M_PI / 180.0;
  const Eigen::Vector3d omega(0.0, 0.0, yaw / DT);
  feed_imu(lio,
           FIRST_SCAN_END + 0.05,
           SECOND_SCAN_END - 0.05,
           10,
           {0.0, 0.0, GRAVITY_MAG},
           omega);

  const Sophus::SO3d R = Sophus::SO3d::rotZ(yaw);
  const Sophus::SO3d R_inv = R.inverse();
  Vector3dVector cloud2;
  cloud2.reserve(cloud.size());
  for (const auto& p : cloud) {
    cloud2.emplace_back(R_inv * p);
  }
  lio.register_scan(cloud2, instant_timestamps(cloud2.size(), SECOND_SCAN_END));

  const auto& pose = lio.lidar_state.pose;
  REQUIRE(approx_equal(pose.so3(), R, 1e-3));
  REQUIRE(pose.translation().norm() < 1e-2);
}

TEST_CASE("Full SE(3): translation + rotation combined", "[register_scan]") {
  LIO::Config cfg{};
  cfg.voxel_size = 0.3; // o altro valore coerente con lo spacing di make_hollow_cube
  cfg.scan_voxel_size = 0.3;
  LIO lio(cfg);
  const auto cloud = make_hollow_cube();

  lio.register_scan(cloud, linspace_timestamps(cloud.size(), 0.0, FIRST_SCAN_END));

  // Combined yaw + acceleration
  const double yaw = 3.0 * M_PI / 180.0;
  const Eigen::Vector3d t(0.5, 0.3, 0.0);
  const Eigen::Vector3d a_body = 2.0 * t / (DT * DT);
  const Eigen::Vector3d imu_accel = a_body + Eigen::Vector3d{0.0, 0.0, GRAVITY_MAG};
  const Eigen::Vector3d omega(0.0, 0.0, yaw / DT);
  feed_imu(lio, FIRST_SCAN_END + 0.05, SECOND_SCAN_END - 0.05, 10, imu_accel, omega);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(yaw), t);
  const Sophus::SE3d T_inv = T_expected.inverse();
  Vector3dVector cloud2;
  cloud2.reserve(cloud.size());
  for (const auto& p : cloud) {
    cloud2.emplace_back(T_inv * p);
  }
  lio.register_scan(cloud2, instant_timestamps(cloud2.size(), SECOND_SCAN_END));

  REQUIRE(approx_equal(lio.lidar_state.pose, T_expected, 1e-2));
}

// ===========================================================================
// Task 30 preprocessing options: each must still recover the same Full SE(3)
// pose as the baseline (within the same tolerance), individually and combined.
// ===========================================================================

TEST_CASE("Task 30, Option 1: downsample_before_deskew=true still recovers Full SE(3)", "[register_scan][task30]") {
  LIO::Config cfg{};
  cfg.downsample_before_deskew = true;
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("Task 30, Option 2: deskew_time_bucket_eps set still recovers Full SE(3)", "[register_scan][task30]") {
  LIO::Config cfg{};
  cfg.deskew_time_bucket_eps = 1e-4; // 0.1ms, glim's starting point
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("Task 30, Option 3: use_sort_based_downsampler=true still recovers Full SE(3)", "[register_scan][task30]") {
  LIO::Config cfg{};
  cfg.use_sort_based_downsampler = true;
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("Task 33: downsample_before_deskew=true + use_sort_based_downsampler=true explicitly "
          "together still recover Full SE(3)",
          "[register_scan][task33]") {
  // Explicit even though both already default true today -- exercises
  // SortBasedVoxelDownsampler's timestamp-carrying overload (deskew fused into the parallel
  // reduce), not the hash-map path, regardless of how the defaults evolve later.
  LIO::Config cfg{};
  cfg.downsample_before_deskew = true;
  cfg.use_sort_based_downsampler = true;
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("Task 33: downsample_before_deskew=true + use_sort_based_downsampler=true with deskew "
          "disabled still recovers a valid pose",
          "[register_scan][task33]") {
  // config.deskew=false takes the sort-based downsampler's plain (points-only) overload instead
  // of the timestamp+deskew one -- a distinct branch from the case above, not exercised by any
  // existing test.
  LIO::Config cfg{};
  cfg.voxel_size = 0.3;
  cfg.scan_voxel_size = 0.3;
  cfg.downsample_before_deskew = true;
  cfg.use_sort_based_downsampler = true;
  cfg.deskew = false;
  LIO lio(cfg);
  const auto cloud = make_hollow_cube();

  lio.register_scan(cloud, linspace_timestamps(cloud.size(), 0.0, FIRST_SCAN_END));
  feed_static_imu(lio, FIRST_SCAN_END + 0.05, SECOND_SCAN_END - 0.05, 10);
  lio.register_scan(cloud, instant_timestamps(cloud.size(), SECOND_SCAN_END));

  REQUIRE(lio.poses_with_timestamps.size() == 2);
  REQUIRE(lio.lidar_state.pose.translation().norm() < 1e-2);
  REQUIRE(lio.lidar_state.pose.so3().log().norm() < 1e-3);
}

// (the pre-existing "use_sort_based_map_update=true still recovers Full SE(3)" test above already
// regresses Task 33's add_points_sorted() reimplementation -- no need to duplicate it here.)

TEST_CASE("Task 33: downsample_before_deskew + use_sort_based_downsampler + "
          "use_sort_based_map_update all combined still recover Full SE(3)",
          "[register_scan][task33]") {
  LIO::Config cfg{};
  cfg.downsample_before_deskew = true;
  cfg.use_sort_based_downsampler = true;
  cfg.use_sort_based_map_update = true;
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("Task 30: all three options combined still recover Full SE(3)", "[register_scan][task30]") {
  LIO::Config cfg{};
  cfg.downsample_before_deskew = true;
  cfg.deskew_time_bucket_eps = 1e-4;
  cfg.use_sort_based_downsampler = true;
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("use_sort_based_map_update=true still recovers Full SE(3)", "[register_scan]") {
  LIO::Config cfg{};
  cfg.use_sort_based_map_update = true;
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("Task 30 options + use_sort_based_map_update combined still recover Full SE(3)", "[register_scan][task30]") {
  LIO::Config cfg{};
  cfg.downsample_before_deskew = true;
  cfg.deskew_time_bucket_eps = 1e-4;
  cfg.use_sort_based_downsampler = true;
  cfg.use_sort_based_map_update = true;
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("power-of-two scan_voxel_size + first-wins reduce, combined with map update sorting, still "
          "recover Full SE(3)",
          "[register_scan][task30]") {
  // downsample_before_deskew is intentionally left at its default (false): that path uses the
  // timestamp-carrying downsample_scan() overload, which never reads effective_scan_voxel_size()/
  // use_first_wins_reduce (out of scope, see plan) -- so this test exercises the non-timestamp
  // overload instead, where the new options are actually wired in.
  // run_full_se3_case() sets voxel_size = scan_voxel_size = 0.3 internally; this override takes
  // effect instead, since use_power_of_two_scan_voxel_size derives scan_voxel_size from voxel_size.
  // step=1 -> scan_voxel_size = 0.3 / 2 = 0.15, finer than the map's own voxel_size.
  LIO::Config cfg{};
  cfg.use_sort_based_downsampler = true;
  cfg.use_sort_based_map_update = true;
  cfg.use_power_of_two_scan_voxel_size = true;
  cfg.scan_voxel_log2_step = 1;
  cfg.use_first_wins_reduce = true;
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("use_per_scan_gaussian_map_input=true still recovers Full SE(3)", "[register_scan]") {
  // ICP itself is unaffected by this flag (keypoints are computed exactly as before, see the
  // flag's doc comment) -- it only changes what update()s the map after registration. With only
  // two scans in run_full_se3_case(), the map is seeded once, at the first (bootstrap) scan, whose
  // pose is identity -- exactly the case where update_with_gaussians() matches update() exactly
  // (see BonxaiLocalMap::update_with_gaussians()'s doc comment), so this is expected to pass with
  // the same tolerance as the baseline, not just approximately.
  LIO::Config cfg{};
  cfg.use_per_scan_gaussian_map_input = true;
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("Task 30 options + use_sort_based_map_update + use_per_scan_gaussian_map_input combined still "
          "recover Full SE(3)",
          "[register_scan][task30]") {
  LIO::Config cfg{};
  cfg.downsample_before_deskew = true;
  cfg.deskew_time_bucket_eps = 1e-4;
  cfg.use_sort_based_downsampler = true;
  cfg.use_sort_based_map_update = true;
  cfg.use_per_scan_gaussian_map_input = true;
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("use_hierarchical_voxel_sizes=true still recovers Full SE(3)", "[register_scan]") {
  // run_full_se3_case() overwrites cfg.voxel_size/scan_voxel_size to 0.3, but those fields are
  // ignored by effective_voxel_size()/effective_scan_voxel_size() once use_hierarchical_voxel_sizes
  // is set -- preprocess_voxel_size * {map,icp}_voxel_multiplier (0.1 * 3 = 0.3) take over instead,
  // matching the same 0.3 resolution as the baseline for a fair comparison.
  LIO::Config cfg{};
  cfg.use_hierarchical_voxel_sizes = true;
  cfg.preprocess_voxel_size = 0.1;
  cfg.map_voxel_multiplier = 3;
  cfg.icp_voxel_multiplier = 3;
  cfg.use_first_wins_reduce = true; // recommended for this path, see Config's doc comment
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("use_hierarchical_voxel_sizes=true with ClosestToCenter still recovers Full SE(3)",
          "[register_scan]") {
  LIO::Config cfg{};
  cfg.use_hierarchical_voxel_sizes = true;
  cfg.preprocess_voxel_size = 0.1;
  cfg.map_voxel_multiplier = 3;
  cfg.icp_voxel_multiplier = 3;
  cfg.use_first_wins_reduce = false; // exercises ClosestToCenter at both hierarchy levels
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("use_hierarchical_voxel_sizes=true with independent map/ICP multipliers still recovers "
          "Full SE(3)",
          "[register_scan]") {
  // map_voxel_multiplier != icp_voxel_multiplier: map voxel (0.4) coarser than ICP voxel (0.2),
  // the realistic configuration this feature targets (see reports/map_update_batching.md).
  LIO::Config cfg{};
  cfg.use_hierarchical_voxel_sizes = true;
  cfg.preprocess_voxel_size = 0.1;
  cfg.map_voxel_multiplier = 4;
  cfg.icp_voxel_multiplier = 2;
  cfg.use_first_wins_reduce = true;
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("Task 32: downsample_before_deskew=true + use_hierarchical_voxel_sizes=true combined still "
          "recover Full SE(3)",
          "[register_scan][task32]") {
  // Before Task 32, use_hierarchical_voxel_sizes was only reachable when downsample_before_deskew
  // was false -- this is the direct regression test for the two now composing (deskewing happens
  // inside HierarchicalScanIndexer's timestamp-carrying compute() overload instead of on the full
  // scan up front).
  LIO::Config cfg{};
  cfg.downsample_before_deskew = true;
  cfg.use_hierarchical_voxel_sizes = true;
  cfg.preprocess_voxel_size = 0.1;
  cfg.map_voxel_multiplier = 3;
  cfg.icp_voxel_multiplier = 3;
  cfg.use_first_wins_reduce = true;
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

TEST_CASE("Task 32: downsample_before_deskew=true + use_hierarchical_voxel_sizes=true + "
          "deskew_time_bucket_eps combined still recover Full SE(3)",
          "[register_scan][task32]") {
  // deskew_time_bucket_eps only affects deskew_scan()'s own per-point loop (the non-hierarchical
  // path); the hierarchical timestamp overload doesn't bucket (it's already O(P), P = occupied
  // preprocess-voxels, not O(n)) -- this confirms setting it alongside hierarchical mode is at
  // least harmless (silently unused on this path), not a correctness hazard.
  LIO::Config cfg{};
  cfg.downsample_before_deskew = true;
  cfg.use_hierarchical_voxel_sizes = true;
  cfg.preprocess_voxel_size = 0.1;
  cfg.map_voxel_multiplier = 3;
  cfg.icp_voxel_multiplier = 3;
  cfg.use_first_wins_reduce = true;
  cfg.deskew_time_bucket_eps = 1e-4;
  const Sophus::SE3d pose = run_full_se3_case(cfg);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(3.0 * M_PI / 180.0), Eigen::Vector3d(0.5, 0.3, 0.0));
  REQUIRE(approx_equal(pose, T_expected, 1e-2));
}

// ===========================================================================
// Noisy variants. The IMU-derived initial guess is perturbed by Gaussian noise;
// ICP has to refine it. Tagged [!mayfail] so a borderline failure surfaces in
// the report without breaking the suite -- drop the tag to make these strict.
// ===========================================================================

TEST_CASE("Noisy: pure translation +1m in x", "[register_scan][!mayfail]") {
  LIO::Config cfg{};
  cfg.voxel_size = 0.3; // o altro valore coerente con lo spacing di make_hollow_cube
  cfg.scan_voxel_size = 0.3;
  LIO lio(cfg);
  const auto cloud = make_hollow_cube();

  lio.register_scan(cloud, linspace_timestamps(cloud.size(), 0.0, FIRST_SCAN_END));

  const Eigen::Vector3d t(1.0, 0.0, 0.0);
  const Eigen::Vector3d a_body = 2.0 * t / (DT * DT);
  const Eigen::Vector3d imu_accel = a_body + Eigen::Vector3d{0.0, 0.0, GRAVITY_MAG};
  feed_imu_noisy(lio, FIRST_SCAN_END + 0.05, SECOND_SCAN_END - 0.05, 10, imu_accel,
                 Eigen::Vector3d::Zero(), NOISY_ACCEL_STDDEV, NOISY_GYRO_STDDEV, /*seed=*/1u);

  Vector3dVector cloud2;
  cloud2.reserve(cloud.size());
  for (const auto& p : cloud) {
    cloud2.emplace_back(p - t);
  }
  lio.register_scan(cloud2, instant_timestamps(cloud2.size(), SECOND_SCAN_END));

  const auto& pose = lio.lidar_state.pose;
  CAPTURE(pose.translation().transpose(), pose.so3().log().transpose());
  CHECK(approx_equal(pose.translation(), t, 1e-2));
  CHECK(pose.so3().log().norm() < 1e-2);
}

TEST_CASE("Noisy: pure rotation 5 deg yaw", "[register_scan][!mayfail]") {
  LIO::Config cfg{};
  cfg.voxel_size = 0.3; // o altro valore coerente con lo spacing di make_hollow_cube
  cfg.scan_voxel_size = 0.3;
  LIO lio(cfg);
  const auto cloud = make_hollow_cube();

  lio.register_scan(cloud, linspace_timestamps(cloud.size(), 0.0, FIRST_SCAN_END));

  const double yaw = 5.0 * M_PI / 180.0;
  const Eigen::Vector3d omega(0.0, 0.0, yaw / DT);
  feed_imu_noisy(lio, FIRST_SCAN_END + 0.05, SECOND_SCAN_END - 0.05, 10,
                 {0.0, 0.0, GRAVITY_MAG}, omega, NOISY_ACCEL_STDDEV, NOISY_GYRO_STDDEV,
                 /*seed=*/2u);

  const Sophus::SO3d R = Sophus::SO3d::rotZ(yaw);
  const Sophus::SO3d R_inv = R.inverse();
  Vector3dVector cloud2;
  cloud2.reserve(cloud.size());
  for (const auto& p : cloud) {
    cloud2.emplace_back(R_inv * p);
  }
  lio.register_scan(cloud2, instant_timestamps(cloud2.size(), SECOND_SCAN_END));

  const auto& pose = lio.lidar_state.pose;
  CAPTURE(pose.translation().transpose(), pose.so3().log().transpose());
  CHECK(approx_equal(pose.so3(), R, 1e-3));
  CHECK(pose.translation().norm() < 1e-2);
}

TEST_CASE("Noisy: full SE(3) translation + rotation", "[register_scan][!mayfail]") {
  LIO::Config cfg{};
  cfg.voxel_size = 0.3; // o altro valore coerente con lo spacing di make_hollow_cube
  cfg.scan_voxel_size = 0.3;
  LIO lio(cfg);
  const auto cloud = make_hollow_cube();

  lio.register_scan(cloud, linspace_timestamps(cloud.size(), 0.0, FIRST_SCAN_END));

  const double yaw = 3.0 * M_PI / 180.0;
  const Eigen::Vector3d t(0.5, 0.3, 0.0);
  const Eigen::Vector3d a_body = 2.0 * t / (DT * DT);
  const Eigen::Vector3d imu_accel = a_body + Eigen::Vector3d{0.0, 0.0, GRAVITY_MAG};
  const Eigen::Vector3d omega(0.0, 0.0, yaw / DT);
  feed_imu_noisy(lio, FIRST_SCAN_END + 0.05, SECOND_SCAN_END - 0.05, 10, imu_accel, omega,
                 NOISY_ACCEL_STDDEV, NOISY_GYRO_STDDEV, /*seed=*/3u);

  const Sophus::SE3d T_expected(Sophus::SO3d::rotZ(yaw), t);
  const Sophus::SE3d T_inv = T_expected.inverse();
  Vector3dVector cloud2;
  cloud2.reserve(cloud.size());
  for (const auto& p : cloud) {
    cloud2.emplace_back(T_inv * p);
  }
  lio.register_scan(cloud2, instant_timestamps(cloud2.size(), SECOND_SCAN_END));

  CAPTURE(lio.lidar_state.pose.translation().transpose(),
          lio.lidar_state.pose.so3().log().transpose());
  CHECK(approx_equal(lio.lidar_state.pose, T_expected, 1e-2));
}

TEST_CASE("register_scan: empty timestamps throws instead of UB", "[register_scan]") {
  LIO::Config cfg{};
  cfg.voxel_size = 0.3; // o altro valore coerente con lo spacing di make_hollow_cube
  cfg.scan_voxel_size = 0.3;
  LIO lio(cfg);
  const auto cloud = make_hollow_cube();
  const TimestampVector empty_timestamps;
  REQUIRE_THROWS_AS(lio.register_scan(cloud, empty_timestamps), std::invalid_argument);
}
