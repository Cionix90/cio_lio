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

// Task 45: cross-validates cio_lio_core's from-scratch on-manifold IMU preintegration
// (imu_preintegration.hpp) against gtsam::PreintegratedImuMeasurements, the reference
// implementation it's modeled on. GTSAM is a test-only dependency here -- gated behind
// CIO_LIO_CORE_BUILD_GTSAM_VALIDATION_TEST (default OFF), never linked into the shipped
// cio_lio_core library. The deskew self-consistency test at the bottom needs no GTSAM
// and always builds.

#include "eigen_approx.hpp"
#include "cio_lio_core/cloud_deskewing.hpp"
#include "cio_lio_core/imu_preintegration.hpp"
#include "cio_lio_map/util.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef CIO_LIO_CORE_GTSAM_VALIDATION
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/navigation/NavState.h>
#include <gtsam/navigation/PreintegrationParams.h>
#endif

using cio_lio::core::DenseTrajectoryBuffer;
using cio_lio::core::ImuBias;
using cio_lio::core::ImuControl;
using cio_lio::core::ImuSampleBuffer;
using cio_lio::core::interpolate;
using cio_lio::core::Nsec;
using cio_lio::core::to_seconds;
using cio_lio::map::gravity;
using cio_lio::map::GRAVITY_MAG;
using cio_lio::tests::approx_equal;

namespace {
inline Nsec ns_from_seconds(double s) { return Nsec(static_cast<int64_t>(std::llround(s * 1e9))); }

// Relative-tolerance comparison, per Task 45's acceptance criteria (1e-6 relative) --
// falls back to an absolute floor near zero, where a pure relative check is meaningless.
bool within_relative(double actual, double expected, double rel_tol, double abs_floor) {
  const double scale = std::max(std::abs(expected), abs_floor);
  return std::abs(actual - expected) <= rel_tol * scale;
}

bool within_relative(const Eigen::Vector3d& actual, const Eigen::Vector3d& expected, double rel_tol,
                     double abs_floor) {
  const double scale = std::max(expected.norm(), abs_floor);
  return (actual - expected).norm() <= rel_tol * scale;
}

/// One synthetic IMU sequence: constant body-frame acceleration + constant angular
/// velocity, sampled at `rate_hz` over `duration_s` seconds -- covers straight-line
/// (zero omega), gentle-curve (small omega), and sharp-turn (larger omega) scenarios
/// depending on the values passed in, at both 10Hz- and 20Hz-equivalent LiDAR intervals.
std::vector<ImuControl> make_constant_motion_sequence(const Eigen::Vector3d& body_accel,
                                                       const Eigen::Vector3d& angular_velocity, double rate_hz,
                                                       double duration_s) {
  std::vector<ImuControl> samples;
  const double dt = 1.0 / rate_hz;
  const int n = static_cast<int>(std::round(duration_s / dt));
  samples.reserve(static_cast<size_t>(n));
  for (int i = 1; i <= n; ++i) {
    ImuControl m;
    m.time = ns_from_seconds(i * dt);
    // Raw reading = body accel + gravity's "+g at rest" contribution, matching
    // add_imu_measurement()'s own convention (see feed_static_imu/feed_imu in
    // test_register_scan.cpp) -- assumes near-identity orientation over this short
    // window, consistent with all scenarios below.
    m.acceleration = body_accel + Eigen::Vector3d(0.0, 0.0, GRAVITY_MAG);
    m.angular_velocity = angular_velocity;
    samples.push_back(m);
  }
  return samples;
}

#ifdef CIO_LIO_CORE_GTSAM_VALIDATION
struct GtsamPrediction {
  Sophus::SE3d pose;
  Eigen::Vector3d velocity_world;
};

GtsamPrediction predict_with_gtsam(const std::vector<ImuControl>& samples, const ImuBias& bias) {
  const auto params = gtsam::PreintegrationParams::MakeSharedU(GRAVITY_MAG);
  const gtsam::imuBias::ConstantBias gtsam_bias(bias.accelerometer, bias.gyroscope);
  gtsam::PreintegratedImuMeasurements pim(params, gtsam_bias);

  double last_t = 0.0;
  for (const auto& sample : samples) {
    const double t = to_seconds(sample.time);
    pim.integrateMeasurement(sample.acceleration, sample.angular_velocity, t - last_t);
    last_t = t;
  }

  const gtsam::NavState state_i(gtsam::Rot3(), gtsam::Point3::Zero(), gtsam::Velocity3::Zero());
  const gtsam::NavState state_j = pim.predict(state_i, gtsam_bias);

  const Eigen::Quaterniond q(state_j.attitude().toQuaternion());
  GtsamPrediction result;
  result.pose = Sophus::SE3d(Sophus::SO3d(q), Eigen::Vector3d(state_j.position()));
  result.velocity_world = state_j.v();
  return result;
}

void check_scenario(const Eigen::Vector3d& body_accel, const Eigen::Vector3d& angular_velocity, double rate_hz,
                    double duration_s) {
  const auto samples = make_constant_motion_sequence(body_accel, angular_velocity, rate_hz, duration_s);
  const ImuBias bias; // zero

  ImuSampleBuffer buffer(samples.size());
  for (const auto& s : samples) {
    buffer.push_back(s);
  }

  DenseTrajectoryBuffer dense;
  const Sophus::SE3d state_i_pose; // identity
  const Eigen::Vector3d state_i_velocity = Eigen::Vector3d::Zero();
  const Nsec state_i_time = ns_from_seconds(0.0);
  const Nsec target_time = samples.back().time; // no trailing coast gap -- isolates the
                                                 // core integration math from Subtask 3's
                                                 // zero-order-hold extrapolation.
  integrate_dense(buffer, state_i_pose, state_i_velocity, state_i_time, target_time, bias, gravity(), dense);
  const Sophus::SE3d mine_pose = dense.poses().back();

  // Recompute the final velocity directly (integrate_dense()/DenseTrajectoryBuffer only
  // track poses, not velocity -- deskewing/the initial guess never need it) by replaying
  // the same samples through integrate_step()/predict_absolute() one more time.
  cio_lio::core::ImuPreintegratedDelta delta;
  double last_t = 0.0;
  for (const auto& s : samples) {
    const double t = to_seconds(s.time);
    integrate_step(delta, s.acceleration, s.angular_velocity, bias, t - last_t);
    last_t = t;
  }
  const auto predicted = cio_lio::core::predict_absolute(state_i_pose, state_i_velocity, delta, gravity(), last_t);

  const GtsamPrediction reference = predict_with_gtsam(samples, bias);

  constexpr double kRelTol = 1e-6;
  constexpr double kAbsFloor = 1e-9;
  CAPTURE(rate_hz, duration_s, body_accel.transpose(), angular_velocity.transpose());
  REQUIRE(within_relative(mine_pose.translation(), reference.pose.translation(), kRelTol, kAbsFloor));
  REQUIRE(approx_equal(mine_pose.so3(), reference.pose.so3(), 1e-6));

  // Velocity frame conversion: predict_absolute()'s output is body-frame (state_j's own
  // frame, matching cio_lio_core::State::velocity's convention elsewhere), while GTSAM's
  // NavState::v() is world-frame -- rotate mine into world before comparing.
  const Eigen::Vector3d mine_velocity_world = mine_pose.so3() * predicted.velocity;
  REQUIRE(within_relative(mine_velocity_world, reference.velocity_world, kRelTol, kAbsFloor));
}
#endif
} // namespace

#ifdef CIO_LIO_CORE_GTSAM_VALIDATION
TEST_CASE("integrate_dense matches gtsam::PreintegratedImuMeasurements: straight line, 10Hz", "[imu_preintegration][gtsam]") {
  check_scenario(Eigen::Vector3d(1.5, 0.0, 0.0), Eigen::Vector3d::Zero(), 200.0, 0.1);
}

TEST_CASE("integrate_dense matches gtsam::PreintegratedImuMeasurements: straight line, 20Hz", "[imu_preintegration][gtsam]") {
  check_scenario(Eigen::Vector3d(1.5, 0.0, 0.0), Eigen::Vector3d::Zero(), 200.0, 0.05);
}

TEST_CASE("integrate_dense matches gtsam::PreintegratedImuMeasurements: gentle curve, 10Hz", "[imu_preintegration][gtsam]") {
  check_scenario(Eigen::Vector3d(1.0, 0.0, 0.0), Eigen::Vector3d(0.0, 0.0, 0.2), 200.0, 0.1);
}

TEST_CASE("integrate_dense matches gtsam::PreintegratedImuMeasurements: sharp turn, 10Hz", "[imu_preintegration][gtsam]") {
  check_scenario(Eigen::Vector3d(0.5, 0.2, 0.0), Eigen::Vector3d(0.1, -0.1, 1.5), 200.0, 0.1);
}

TEST_CASE("integrate_dense matches gtsam::PreintegratedImuMeasurements: sharp turn, 20Hz", "[imu_preintegration][gtsam]") {
  check_scenario(Eigen::Vector3d(0.5, 0.2, 0.0), Eigen::Vector3d(0.1, -0.1, 1.5), 200.0, 0.05);
}
#endif

TEST_CASE("Deskew interpolation is self-consistent with the dense trajectory", "[imu_preintegration][deskew]") {
  // Build a simple, non-trivial dense trajectory (constant angular velocity about z,
  // constant forward speed) directly, without going through integrate_dense() -- this
  // test is about interpolate()'s own LERP/SLERP correctness, not the preintegration
  // math already covered above.
  DenseTrajectoryBuffer traj(11);
  const Eigen::Vector3d omega(0.0, 0.0, 0.3);
  const double speed = 2.0;
  for (int i = 0; i <= 10; ++i) {
    const double t = i * 0.1;
    const Sophus::SO3d R = Sophus::SO3d::exp(omega * t);
    const Eigen::Vector3d p = R * Eigen::Vector3d(speed * t, 0.0, 0.0);
    traj.push_back(t, Sophus::SE3d(R, p));
  }

  // Query at the exact sample times: interpolation should reproduce them exactly.
  for (int i = 0; i <= 10; ++i) {
    const double t = i * 0.1;
    const Sophus::SE3d interpolated = interpolate(traj, t);
    REQUIRE(approx_equal(interpolated, traj.poses()[static_cast<size_t>(i)], 1e-9));
  }

  // Query at a midpoint: SLERP/LERP should land close to (not necessarily exactly, since
  // the underlying trajectory isn't itself linear in translation once rotating) the
  // analytically-known pose at that exact time, computed the same way the trajectory
  // itself was built above -- a strong self-consistency check for a smooth, slowly
  // rotating trajectory like this one.
  const double t_mid = 0.35;
  const Sophus::SO3d R_mid = Sophus::SO3d::exp(omega * t_mid);
  const Eigen::Vector3d p_mid = R_mid * Eigen::Vector3d(speed * t_mid, 0.0, 0.0);
  const Sophus::SE3d expected_mid(R_mid, p_mid);
  const Sophus::SE3d interpolated_mid = interpolate(traj, t_mid);
  REQUIRE(approx_equal(interpolated_mid, expected_mid, 1e-2));

  // Out-of-range queries clamp to the first/last pose rather than extrapolating.
  REQUIRE(approx_equal(interpolate(traj, -1.0), traj.poses().front(), 1e-12));
  REQUIRE(approx_equal(interpolate(traj, 100.0), traj.poses().back(), 1e-12));
}
