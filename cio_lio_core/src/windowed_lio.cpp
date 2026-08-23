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

// Same helper as LIO's own file-local align_accel_to_z_world() (lio.cpp) -- duplicated rather than
// exposed via a header for one four-line utility. Unobservable in the gravity direction, and the z
// in R.log() will always be 0.
inline Sophus::SO3d align_accel_to_z_world(const Eigen::Vector3d& accel) {
  const Eigen::Vector3d z_world = {0.0, 0.0, 1.0};
  const Eigen::Quaterniond quat_accel = Eigen::Quaterniond::FromTwoVectors(accel, z_world);
  return Sophus::SO3d(quat_accel);
}
} // namespace

WindowedLIO::WindowedLIO(const Config& config_)
    : config(config_),
      map(cio_lio::map::localMapConfiguration{.voxel_size = config_.voxel_size,
                                              .clipping_distance = config_.max_range,
                                              .single_cell_search = config_.single_cell_search}),
      window(map, config_.window_size) {}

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
    // First scan ever: no prior state to predict from or deskew against -- clip/downsample only.
    // Unlike LIO's minimal bootstrap_first_scan() path (used when config.initialization_phase is
    // off, pose stays at raw identity with zero IMU bias), this always estimates initial
    // orientation and accelerometer/gyroscope bias from whatever IMU samples arrived before this
    // first scan, matching LIO::initialize()'s formula exactly -- the platform is assumed static
    // during this interval, same assumption LIO::Config::initialization_phase documents. Without
    // this, imu_bias stays permanently zero, and any real (non-negligible) sensor bias compounds
    // into lidar_state.velocity every subsequent register_scan() call (velocity is carried forward
    // as integrate_dense()'s starting condition for the *next* prediction, so a small constant bias
    // acts like an unbounded integrator) -- root-caused directly as a major contributor to the
    // real-bag pose divergence this task's implementation writeup documents.
    lidar_state = cio_lio::map::State{};
    lidar_state.time = current_lidar_time;
    if (config.estimate_initial_bias) {
      std::lock_guard<std::mutex> lock(_imu_buffer_mutex);
      if (!imu_sample_buffer.empty()) {
        Eigen::Vector3d accel_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d gyro_sum = Eigen::Vector3d::Zero();
        for (const auto& sample : imu_sample_buffer.samples()) {
          accel_sum += sample.acceleration;
          gyro_sum += sample.angular_velocity;
        }
        const double count = static_cast<double>(imu_sample_buffer.samples().size());
        const Eigen::Vector3d avg_accel = accel_sum / count;
        const Eigen::Vector3d avg_gyro = gyro_sum / count;
        lidar_state.pose.so3() = align_accel_to_z_world(avg_accel);
        const Eigen::Vector3d local_gravity = lidar_state.pose.so3().inverse() * cio_lio::map::gravity();
        imu_bias.accelerometer = avg_accel + local_gravity;
        imu_bias.gyroscope = avg_gyro;
      } else {
        std::cerr << "[WARNING] WindowedLIO::register_scan: no IMU measurements before the first "
                     "scan -- initial orientation/bias left at identity/zero.\n";
      }
    }
    // Task 51 validation experiment: config.estimate_initial_bias=false skips the block above
    // entirely -- lidar_state.pose stays raw identity and imu_bias stays zero-initialized, exactly
    // matching LIO::bootstrap_first_scan()'s config.initialization_phase=false path. Still consumes
    // (and clears) imu_sample_buffer below either way, since those samples are stale after this
    // point regardless of whether they were used.
    dense_traj_buffer.reset();
    dense_traj_buffer.push_back(to_seconds(current_lidar_time), lidar_state.pose);

    const cio_lio::core::Vector3dVector clipped = clip_scan(scan, shim);
    const cio_lio::core::Vector3dVector filtered = downsample_scan(clipped, shim);
    window.push_scan(filtered, lidar_state.pose);
    window.pop_oldest_if_full(config.filter_dynamic_voxels);
    window.update_dynamic_voxel_state();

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
  // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): unconditional (not gated by the
  // 50m implausibility threshold) per-scan log of the RAW IMU-integrated jump and the current velocity
  // estimate feeding it -- isolates whether a divergence episode's pose growth originates UPSTREAM of
  // solve_window() (a compounding velocity/IMU feedback loop, per this block's own doc comment above)
  // or is instead solve_window() itself pulling an otherwise-reasonable initial guess further away
  // (see the paired [DBG-SOLVEDELTA] log below, isolating solve_window()'s own contribution). Remove
  // once root-caused.
  std::cerr << "[DBG-PREDICT] predicted_jump=" << predicted_jump << " velocity_norm=" << lidar_state.velocity.norm()
            << "\n";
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

  // Task 47 perf refactor bugfix: use the timestamp-carrying clip_scan()/downsample_scan()
  // overloads (preprocess_scan.hpp), not the plain ones -- clip and voxel-downsample both drop and
  // reorder points, so pairing deskew_scan() below with the ORIGINAL, un-clipped/un-downsampled
  // timestamps vector (as this used to do) positionally mismatched surviving points with the wrong
  // timestamps whenever any point was actually dropped/reordered by either step.
  // Task 47 perf refactor bugfix: use the timestamp-carrying clip_scan()/downsample_scan()
  // overloads (preprocess_scan.hpp), not the plain ones -- clip and voxel-downsample both drop and
  // reorder points, so pairing deskew_scan() below with the ORIGINAL, un-clipped/un-downsampled
  // timestamps vector (as this used to do) positionally mismatched surviving points with the wrong
  // timestamps whenever any point was actually dropped/reordered by either step.
  // Task 47 perf refactor bugfix: use the timestamp-carrying clip_scan()/downsample_scan()
  // overloads (preprocess_scan.hpp), not the plain ones -- clip and voxel-downsample both drop and
  // reorder points, so pairing deskew_scan() below with the ORIGINAL, un-clipped/un-downsampled
  // timestamps vector (as this used to do) positionally mismatched surviving points with the wrong
  // timestamps whenever any point was actually dropped/reordered by either step.
  const auto [clipped, clipped_timestamps] = clip_scan(scan, timestamps, shim);
  const auto [downsampled, downsampled_timestamps] = downsample_scan(clipped, clipped_timestamps, shim);

  const Sophus::SE3d scan_state_pose = lidar_state.pose;
  const auto relative_pose_at_time = [scan_state_pose, this](const cio_lio::map::Nsec time) -> Sophus::SE3d {
    return scan_state_pose.inverse() * interpolate(dense_traj_buffer, to_seconds(time));
  };
  const cio_lio::core::Vector3dVector deskewed =
      config.deskew
          ? deskew_scan(downsampled, downsampled_timestamps, current_lidar_time, relative_pose_at_time,
                        config.deskew_time_bucket_eps)
          : downsampled;

  // Task 50 IMU-factor follow-up: lidar_state.pose (BEFORE this scan is pushed) is this scan's
  // immediate temporal predecessor's own final converged pose from the previous register_scan()
  // call -- the relative transform to predicted_pose is exactly the IMU-preintegrated delta between
  // them, already computed above via integrate_dense(), reused here rather than re-integrated.
  // WindowScan::imu_relative_to_predecessor's doc comment.
  const Sophus::SE3d imu_relative_to_predecessor = lidar_state.pose.inverse() * predicted_pose;
  window.push_scan(deskewed, predicted_pose, imu_relative_to_predecessor);

  // Task 53: the two optimizers are independently selectable (not one replacing the other) so
  // they can be A/B compared on the same real-bag data -- see Config::use_alternating_optimizer's
  // doc comment.
  if (config.use_alternating_optimizer) {
    AlternatingOptimizerConfig alternating_config;
    alternating_config.max_outer_iterations = config.max_outer_iterations;
    alternating_config.min_contributors = config.alternating_min_contributors;
    alternating_config.min_map_points = config.alternating_min_map_points;
    alternating_config.imu_translation_weight = config.imu_translation_weight;
    alternating_config.imu_rotation_weight = config.imu_rotation_weight;
    alternating_config.convergence_criterion = config.convergence_criterion;
    alternating_config.levenberg_marquardt_damping = config.levenberg_marquardt_damping;
    alternating_config.damping_multiplier_step = config.alternating_damping_multiplier_step;
    alternating_config.max_damping_multiplier = config.alternating_max_damping_multiplier;
    optimize_window_alternating(window, alternating_config, alternating_state_);
  } else {
    WindowedOptimizerConfig optimizer_config;
    optimizer_config.max_outer_iterations = config.max_outer_iterations;
    optimizer_config.max_inner_iterations_per_scan = config.max_inner_iterations_per_scan;
    optimizer_config.convergence_criterion = config.convergence_criterion;
    optimizer_config.min_points_per_voxel = config.min_points_per_voxel;
    optimizer_config.levenberg_marquardt_damping = config.levenberg_marquardt_damping;
    optimizer_config.max_step_norm = config.max_step_norm;
    optimizer_config.max_total_pose_delta = config.max_total_pose_delta;
    optimizer_config.imu_translation_weight = config.imu_translation_weight;
    optimizer_config.imu_rotation_weight = config.imu_rotation_weight;
    optimizer_config.dilute_point_residual_by_count = config.dilute_point_residual_by_count;
    optimizer_config.filter_dynamic_voxels = config.filter_dynamic_voxels;
    optimizer_config.search_map_neighbors_if_empty = config.search_map_neighbors_if_empty;
    optimizer_config.cost_verified_line_search = config.cost_verified_line_search;
    solve_window(window, optimizer_config);
  }

  // Safety valve (see Config::max_pose_delta's doc comment): reject an implausible jump from the
  // IMU prediction rather than let it reach lidar_state (and, on the next eviction, the shared
  // persistent map). This only reverts the newest scan's own pose -- it does not undo any
  // contamination the same bad solve_window() call may have caused to older window scans it also
  // updated, a known partial mitigation, not a complete one (see the implementation writeup).
  const double delta_norm = (predicted_pose.inverse() * window.scans().back().pose).translation().norm();
  // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): unconditional log of
  // delta_norm -- solve_window()'s OWN contribution to the newest scan's pose, isolated from
  // whatever predicted_pose already was (see the paired [DBG-PREDICT] log above). Only the >
  // max_pose_delta case was previously logged (as a [WARNING], only at the moment of rejection);
  // logging every call's value shows the trend leading up to that point. Remove once root-caused.
  std::cerr << "[DBG-SOLVEDELTA] delta_norm=" << delta_norm << " max_pose_delta=" << config.max_pose_delta << "\n";
  if (delta_norm > config.max_pose_delta) {
    std::cerr << "[WARNING] WindowedLIO::register_scan: rejecting solve_window() update (delta_norm="
              << delta_norm << "m > max_pose_delta=" << config.max_pose_delta
              << "m), falling back to the IMU-predicted pose.\n";
    window.scans().back().pose = predicted_pose;
  }
  const Sophus::SE3d new_pose = window.scans().back().pose;
  window.pop_oldest_if_full(config.filter_dynamic_voxels);
  window.update_dynamic_voxel_state();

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
