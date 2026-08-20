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

#include "cio_lio_core/windowed_lio.hpp"
#include "cio_lio_core/cloud_deskewing.hpp"
#include "cio_lio_core/lio.hpp"
#include "cio_lio_core/preprocess_scan.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace cio_lio::core {

namespace {

/** clip_scan()/downsample_scan() (preprocess_scan.hpp) take a full LIO::Config -- this shim
 *  populates just the fields they actually read (min_range, max_range, scan_voxel_size,
 *  use_first_wins_reduce) from WindowedLIO::Config, rather than duplicating those two functions'
 *  logic or widening preprocess_scan.hpp's signature for a single new caller. */
LIO::Config make_preprocess_shim(const WindowedLIO::Config& config) {
  LIO::Config shim;
  shim.min_range = config.min_range;
  shim.max_range = config.max_range;
  shim.scan_voxel_size = config.scan_voxel_size;
  shim.use_first_wins_reduce = config.use_first_wins_reduce;
  return shim;
}
} // namespace

WindowedLIO::WindowedLIO(const Config& config_)
    : config(config_),
      map(cio_lio::map::localMapConfiguration{.voxel_size = config_.voxel_size,
                                              .clipping_distance = config_.max_range,
                                              .single_cell_search = config_.single_cell_search}),
      window(map, config_.window_size, config_.voxel_size) {}

void WindowedLIO::add_imu_measurement(const cio_lio::map::ImuControl& base_imu) {
  std::lock_guard<std::mutex> lock(_imu_buffer_mutex);
  imu_sample_buffer.push_back(base_imu);
}

void WindowedLIO::add_imu_measurement(const Sophus::SE3d& extrinsic_imu2base,
                                      const cio_lio::map::ImuControl& raw_imu) {
  cio_lio::map::ImuControl base_imu;
  base_imu.time = raw_imu.time;
  base_imu.angular_velocity = extrinsic_imu2base.so3() * raw_imu.angular_velocity;
  // Same lever-arm-free approximation LIO::add_imu_measurement() makes for a static extrinsic
  // rotation (no lever-arm term) -- acceptable for the IMU-base extrinsics this workspace targets
  // (see lio.cpp's own comment at the equivalent call site).
  base_imu.acceleration = extrinsic_imu2base.so3() * raw_imu.acceleration;
  add_imu_measurement(base_imu);
}

cio_lio::map::Vector3dVector WindowedLIO::register_scan(const cio_lio::map::Vector3dVector& scan,
                                                        const cio_lio::map::TimestampVector& timestamps) {
  if (timestamps.empty()) {
    throw std::invalid_argument("WindowedLIO::register_scan: timestamps must not be empty.");
  }
  const cio_lio::map::Nsec current_lidar_time = *std::max_element(timestamps.cbegin(), timestamps.cend());
  const LIO::Config shim = make_preprocess_shim(config);

  if (!_bootstrapped) {
    // First scan ever: no prior state to predict from or deskew against -- clip/downsample only,
    // pose at identity, same minimal bootstrap LIO::bootstrap_first_scan() performs when
    // config.initialization_phase is off.
    lidar_state = cio_lio::map::State{};
    lidar_state.time = current_lidar_time;
    dense_traj_buffer.reset();
    dense_traj_buffer.push_back(to_seconds(current_lidar_time), lidar_state.pose);

    const cio_lio::core::Vector3dVector clipped = clip_scan(scan, shim);
    const cio_lio::core::Vector3dVector filtered = downsample_scan(clipped, shim);
    window.push_scan(filtered, lidar_state.pose);
    window.pop_oldest_if_full();

    // Also seed the persistent map directly with the bootstrap scan (LIO::bootstrap_first_scan()
    // does the same for the single-scan algorithm). Without this, solve_window() has no anchor at
    // all until the window's first eviction: every scan currently in the window is free to move,
    // so a common rigid transform applied to the *whole* window leaves the leave-one-out cost
    // completely unchanged (a 6-DoF null space in the block-diagonal H), which Gauss-Newton can
    // drift along arbitrarily. Seeding the map here breaks that symmetry from the very next scan.
    map.update(filtered, lidar_state.pose);

    {
      std::lock_guard<std::mutex> lock(_imu_buffer_mutex);
      imu_sample_buffer.reset();
    }
    _bootstrapped = true;
    return filtered;
  }

  if (std::chrono::abs(current_lidar_time - lidar_state.time) > std::chrono::seconds(3)) {
    const double diff_seconds = to_seconds(current_lidar_time - lidar_state.time);
    throw std::invalid_argument("WindowedLIO::register_scan: received LiDAR scan with " +
                                std::to_string(diff_seconds) + " seconds delta to previous scan.");
  }

  // Snapshot-and-reset the accumulated IMU samples under the lock only briefly (a copy + clear),
  // then work with the local snapshot unlocked for the rest of this call -- see
  // register_scan()'s doc comment on why this matters more here than for LIO's own equivalent
  // locked section.
  ImuSampleBuffer imu_samples_snapshot;
  {
    std::lock_guard<std::mutex> lock(_imu_buffer_mutex);
    imu_samples_snapshot = imu_sample_buffer;
    imu_sample_buffer.reset();
  }
  if (imu_samples_snapshot.empty()) {
    std::cerr << "[WARNING] No Imu measurements in interval to integrate. Assuming zero motion.\n";
  }
  integrate_dense(imu_samples_snapshot, lidar_state.pose, lidar_state.velocity, lidar_state.time, current_lidar_time,
                  imu_bias, cio_lio::map::gravity(), dense_traj_buffer);
  Sophus::SE3d predicted_pose = dense_traj_buffer.poses().back();

  // Velocity sanity clamp: if lidar_state.velocity ever becomes physically implausible (root-caused
  // to real IMU-integration edge cases together with the windowed solver's own occasional bad
  // steps; see the implementation writeup's "runaway divergence on real bag data" section), it
  // otherwise perpetuates and grows every subsequent call, since integrate_dense() uses it as the
  // starting condition for the *next* prediction too -- an uncorrected feedback loop regardless of
  // where the badness first originated. Detected via the predicted jump itself (before solve_window
  // gets a chance to also reject it): a real ground/aerial platform between two LiDAR scans (~0.1s
  // apart) never legitimately moves kilometers. On trip, discard the IMU prediction for this one
  // interval (zero-motion fallback) and reset velocity to zero, breaking the loop at the cost of
  // this single scan's motion prior rather than corrupting every scan after it.
  constexpr double kMaxPlausiblePredictedJumpMeters = 50.0;
  const double predicted_jump = (lidar_state.pose.inverse() * predicted_pose).translation().norm();
  if (predicted_jump > kMaxPlausiblePredictedJumpMeters) {
    std::cerr << "[WARNING] WindowedLIO::register_scan: IMU-predicted jump (" << predicted_jump
              << "m) implausible for one scan interval -- resetting velocity, falling back to "
                 "zero-motion for this scan.\n";
    predicted_pose = lidar_state.pose;
    lidar_state.velocity.setZero();
    lidar_state.angular_velocity.setZero();
    dense_traj_buffer.reset();
    dense_traj_buffer.push_back(to_seconds(current_lidar_time), predicted_pose);
  }

  const cio_lio::core::Vector3dVector clipped = clip_scan(scan, shim);
  const cio_lio::core::Vector3dVector downsampled = downsample_scan(clipped, shim);

  const Sophus::SE3d scan_state_pose = lidar_state.pose;
  const auto relative_pose_at_time = [scan_state_pose, this](const cio_lio::map::Nsec time) -> Sophus::SE3d {
    return scan_state_pose.inverse() * interpolate(dense_traj_buffer, to_seconds(time));
  };
  const cio_lio::core::Vector3dVector deskewed =
      config.deskew
          ? deskew_scan(downsampled, timestamps, current_lidar_time, relative_pose_at_time,
                        config.deskew_time_bucket_eps)
          : downsampled;

  window.push_scan(deskewed, predicted_pose);

  WindowedOptimizerConfig optimizer_config;
  optimizer_config.max_outer_iterations = config.max_outer_iterations;
  optimizer_config.max_inner_iterations_per_scan = config.max_inner_iterations_per_scan;
  optimizer_config.convergence_criterion = config.convergence_criterion;
  solve_window(window, optimizer_config);

  // Safety valve (see Config::max_pose_delta's doc comment): reject an implausible jump from the
  // IMU prediction rather than let it reach lidar_state (and, on the next eviction, the shared
  // persistent map). This only reverts the newest scan's own pose -- it does not undo any
  // contamination the same bad solve_window() call may have caused to older window scans it also
  // updated, a known partial mitigation, not a complete one (see the implementation writeup).
  const double delta_norm = (predicted_pose.inverse() * window.scans().back().pose).translation().norm();
  if (delta_norm > config.max_pose_delta) {
    std::cerr << "[WARNING] WindowedLIO::register_scan: rejecting solve_window() update (delta_norm="
              << delta_norm << "m > max_pose_delta=" << config.max_pose_delta
              << "m), falling back to the IMU-predicted pose.\n";
    window.scans().back().pose = predicted_pose;
  }
  const Sophus::SE3d new_pose = window.scans().back().pose;
  window.pop_oldest_if_full();

  // Same body-frame finite-difference velocity update LIO::align_and_update() uses, guarded
  // against a near-zero dt (e.g. duplicate/near-duplicate real-sensor timestamps) blowing the
  // division up into a huge velocity that would then corrupt every subsequent integrate_dense()
  // prediction -- keep the previous velocity estimate instead in that case.
  const double dt = to_seconds(current_lidar_time - lidar_state.time);
  constexpr double kMinDtSeconds = 1e-3;
  if (dt > kMinDtSeconds) {
    const Sophus::SE3d motion_from_prev = lidar_state.pose.inverse() * new_pose;
    const Eigen::Vector6d local_velocity = motion_from_prev.log() / dt;
    lidar_state.velocity = local_velocity.head<3>();
    lidar_state.angular_velocity = local_velocity.tail<3>();
  }
  lidar_state.pose = new_pose;
  lidar_state.time = current_lidar_time;

  return deskewed;
}

} // namespace cio_lio::core
