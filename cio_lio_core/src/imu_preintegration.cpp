/*
 * MIT License
 *
 * Copyright (c) 2025 Jacopo Cioni.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "cio_lio_core/imu_preintegration.hpp"

namespace cio_lio::core {

void integrate_step(ImuPreintegratedDelta& state, const Eigen::Vector3d& accel_measured,
                    const Eigen::Vector3d& gyro_measured, const ImuBias& bias, double dt) {
  const Eigen::Vector3d a = accel_measured - bias.accelerometer;
  const Eigen::Vector3d w = gyro_measured - bias.gyroscope;

  // state.v/state.p are accumulated in the FIXED frame at the start of the
  // preintegration window ("frame i"); a/w are raw measurements in the CURRENT body
  // frame. Rotate the frame-i delta velocity back into the current body frame before
  // combining it with the current-body-frame acceleration.
  const Eigen::Vector3d v_body = state.R.inverse() * state.v;

  const Eigen::Vector3d xi_p = v_body * dt + 0.5 * a * dt * dt;
  const Eigen::Vector3d xi_v = a * dt;
  const Eigen::Vector3d xi_R = w * dt;

  // Update p/v using the rotation *before* this step's update -- see the doc comment on
  // this ordering pitfall in imu_preintegration.hpp.
  state.p = state.p + state.R * xi_p;
  state.v = state.v + state.R * xi_v;
  state.R = state.R * Sophus::SO3d::exp(xi_R);
}

PredictedState predict_absolute(const Sophus::SE3d& state_i_pose, const Eigen::Vector3d& state_i_velocity,
                                const ImuPreintegratedDelta& delta, const Eigen::Vector3d& gravity_vec,
                                double total_dt) {
  const Sophus::SO3d& R_i = state_i_pose.so3();
  // gravity_vec is world-frame; delta.p/delta.v and state_i_velocity are all frame-i
  // (state_i's own body frame) -- express gravity's contribution in that same frame
  // before combining, then rotate the combined position delta into world at the end.
  const Eigen::Vector3d gravity_frame_i = R_i.inverse() * gravity_vec;

  const Eigen::Vector3d v_j_frame_i = state_i_velocity + delta.v + gravity_frame_i * total_dt;
  const Eigen::Vector3d p_j_frame_i =
      state_i_velocity * total_dt + delta.p + 0.5 * gravity_frame_i * total_dt * total_dt;

  PredictedState result;
  result.pose = Sophus::SE3d(R_i * delta.R, state_i_pose.translation() + R_i * p_j_frame_i);
  // Convert the frame-i-referenced velocity to state_j's own body frame (delta.R maps
  // frame i to frame j, so delta.R.inverse() maps a frame-i vector to frame j), matching
  // the body-frame State::velocity convention used elsewhere in this codebase.
  result.velocity = delta.R.inverse() * v_j_frame_i;
  return result;
}

void integrate_dense(const ImuSampleBuffer& samples, const Sophus::SE3d& state_i_pose,
                     const Eigen::Vector3d& state_i_velocity, const Nsec& state_i_time, const Nsec& target_time,
                     const ImuBias& bias, const Eigen::Vector3d& gravity_vec, DenseTrajectoryBuffer& out,
                     Eigen::Vector3d* end_velocity) {
  out.reset();
  const double t0 = to_seconds(state_i_time);
  out.push_back(t0, state_i_pose);
  if (end_velocity != nullptr) {
    *end_velocity = state_i_velocity;
  }

  ImuPreintegratedDelta delta;
  double last_t = t0;
  // Fallback (no samples at all): a net-zero-after-debiasing reading, the closest
  // available substitute for "no information".
  Eigen::Vector3d last_accel = bias.accelerometer;
  Eigen::Vector3d last_gyro = bias.gyroscope;
  for (const auto& sample : samples.samples()) {
    const double t = to_seconds(sample.time);
    const double dt = t - last_t;
    if (dt <= 0.0) {
      // Out-of-order/duplicate timestamp -- skip, matching add_imu_measurement()'s own
      // handling of IMU messages received from the past.
      continue;
    }
    integrate_step(delta, sample.acceleration, sample.angular_velocity, bias, dt);
    const PredictedState predicted = predict_absolute(state_i_pose, state_i_velocity, delta, gravity_vec, t - t0);
    out.push_back(t, predicted.pose);
    if (end_velocity != nullptr) {
      *end_velocity = predicted.velocity;
    }
    last_t = t;
    last_accel = sample.acceleration;
    last_gyro = sample.angular_velocity;
  }

  const double t_target = to_seconds(target_time);
  const double trailing_dt = t_target - last_t;
  if (trailing_dt > 0.0) {
    // No real sample reaches all the way to target_time (the current LiDAR scan's
    // timestamp) -- zero-order-hold the last real reading forward (or, if there were no
    // samples at all, the net-zero-after-debiasing fallback above) instead of silently
    // truncating the trajectory at the last real sample, which would systematically
    // under-predict motion by whatever happens in this trailing gap. Deliberately NOT a
    // "zero raw reading" coast: since gravity is cancelled once, over the *full*
    // total_dt, in predict_absolute (not per-step here), every step -- real or held --
    // must keep contributing the same raw-reading convention (including gravity's "+g"
    // at rest) for that single cancellation term to balance correctly; holding the last
    // real reading naturally preserves whatever convention (at rest or accelerating)
    // was actually in effect.
    integrate_step(delta, last_accel, last_gyro, bias, trailing_dt);
    const PredictedState predicted =
        predict_absolute(state_i_pose, state_i_velocity, delta, gravity_vec, t_target - t0);
    out.push_back(t_target, predicted.pose);
    if (end_velocity != nullptr) {
      *end_velocity = predicted.velocity;
    }
  }
}

} // namespace cio_lio::core
