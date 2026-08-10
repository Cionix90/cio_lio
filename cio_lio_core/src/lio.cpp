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

#include "cio_lio_core/lio.hpp"
#include "cio_lio_map/bonxai_local_map.hpp"
#include "cio_lio_core/preprocess_scan.hpp"
#include "cio_lio_core/profiler.hpp"
#include "cio_lio_map/util.hpp"
// other
#include <Eigen/Core>
#include <chrono>
#include <sophus/se3.hpp>
// tbb
#include <tbb/blocked_range.h>
#include <tbb/global_control.h>
#include <tbb/parallel_reduce.h>
#include <tbb/task_arena.h>
// stl
#include <algorithm>
#include <functional>
#include <iostream>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_map>


namespace {
constexpr double EPSILON = 1e-8;
constexpr auto EPSILON_TIME = std::chrono::nanoseconds(10);
using namespace cio_lio::core;

inline void transform_points(const Sophus::SE3d& T, Vector3dVector& points) {
  std::transform(points.begin(), points.end(), points.begin(), [&](const auto& point) { return T * point; });
}

// Task 34: factored out of what used to be register_scan()'s inline relative_pose_at_time lambda so
// preprocess() can build two equivalent lambdas from it -- one referencing `this` while _state_mutex is
// held, one capturing a State snapshot by value for safe use after the lock is released -- without
// duplicating the underlying math.
Sophus::SE3d relative_motion(const State& state, const Eigen::Vector3d& avg_body_accel,
                             const Eigen::Vector3d& avg_ang_vel, const Nsec time) {
  const double dt = to_seconds(time - state.time);
  Eigen::Vector6d tau;
  tau.head<3>() = state.velocity * dt + (avg_body_accel * square(dt) / 2);
  tau.tail<3>() = avg_ang_vel * dt;
  return Sophus::SE3d::exp(tau);
}

struct BodyAccelKF {
  Eigen::Vector3d mean;
  Eigen::Matrix3d covariance;
};

struct AccelFilterStep {
  std::optional<AccelInfo> info;
  BodyAccelKF updated;
};

AccelFilterStep step_body_accel_filter(const BodyAccelKF& prev,
                                       const IntervalStats& stats,
                                       const Sophus::SO3d& rotation_estimate,
                                       const Nsec dt,
                                       const double max_expected_jerk) {
  if (stats.imu_count <= 1) {
    std::cerr << "[WARNING] " << stats.imu_count
              << " IMU message(s) in interval between two lidar scans. Cannot compute "
                 "acceleration statistics for orientation regularisation. Please check your data and its "
                 "timestamping as likely there should not be so few IMU measurements between two LiDAR scans.\n";
    return {.info = std::nullopt, .updated = prev};
  }

  const Eigen::Vector3d avg_imu_accel = stats.imu_acceleration_sum / stats.imu_count;
  const double accel_mag_variance = stats.welford_sum_of_squares / (stats.imu_count - 1);
  const Eigen::Vector3d body_accel_measurement = avg_imu_accel + rotation_estimate.inverse() * gravity();

  const double max_acceleration_change = max_expected_jerk * to_seconds(dt);
  // assume [j, -j] range for uniform dist. on jerk. variance is (2j)^2 / 12 = j^2/3. multiply by dt^2 for accel
  const Eigen::Matrix3d process_noise = square(max_acceleration_change) / 3 * Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d cov_pred = prev.covariance + process_noise;

  // isotropic accel mag variance
  const Eigen::Matrix3d measurement_noise = accel_mag_variance / 3 * Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d S = cov_pred + measurement_noise;
  const Eigen::Matrix3d kalman_gain = cov_pred * S.inverse();

  const Eigen::Vector3d new_mean = prev.mean + kalman_gain * (body_accel_measurement - prev.mean);
  const Eigen::Matrix3d new_cov = cov_pred - kalman_gain * cov_pred;

  const Eigen::Vector3d local_gravity_estimate = avg_imu_accel - new_mean; // points upwards
  return {.info = AccelInfo{.accel_mag_variance = accel_mag_variance, .local_gravity_estimate = local_gravity_estimate},
          .updated = BodyAccelKF{.mean = new_mean, .covariance = new_cov}};
}

template <typename Functor>
  requires requires(Functor f, Nsec stamp) {
    { f(stamp) } -> std::same_as<Sophus::SE3d>;
  }
Vector3dVector deskew_scan(const Vector3dVector& frame,
                           const TimestampVector& timestamps,
                           const Nsec end_time,
                           const Functor& relative_pose_at_time,
                           const double time_bucket_eps_s = 0.0) {
  const Sophus::SE3d scan_to_scan_motion_inverse = relative_pose_at_time(end_time).inverse();

  if (time_bucket_eps_s <= 0.0) {
    Vector3dVector deskewed(frame.size());
    std::transform(frame.cbegin(), frame.cend(), timestamps.cbegin(), deskewed.begin(),
                   [&](const Eigen::Vector3d& point, const Nsec timestamp) {
                     return (scan_to_scan_motion_inverse * relative_pose_at_time(timestamp)) * point;
                   });
    return deskewed;
  }

  // Task 30, Option 2: bucket per-point timestamps within time_bucket_eps_s so the expensive
  // relative_pose_at_time() (a real Sophus::SE3d::exp()) runs once per bucket instead of once per
  // raw point, then apply the cached pose via a cheap lookup + transform. Mirrors glim's
  // CloudDeskewing::deskew (0.1ms-deduplicated bucket table + SLERP-once-per-bucket).
  const int64_t bucket_ns = static_cast<int64_t>(time_bucket_eps_s * 1e9);
  std::unordered_map<int64_t, Sophus::SE3d> bucket_pose_cache;
  // Task 38: the number of distinct buckets is bounded by (scan duration / time_bucket_eps_s), order
  // ~100 for typical scan durations and the shipped eps -- not frame.size() (hundreds, post-downsample
  // on the default path), which was reserving a hash table sized for a bucket count that never occurs.
  constexpr size_t kTypicalBucketCountReserve = 256;
  bucket_pose_cache.reserve(kTypicalBucketCountReserve);
  Vector3dVector deskewed(frame.size());
  for (size_t i = 0; i < frame.size(); ++i) {
    const int64_t bucket_key = timestamps[i].count() / bucket_ns;
    // Task 38: cache the fully-composed pose (scan_to_scan_motion_inverse * relative_pose), not just
    // relative_pose_at_time()'s raw result -- that composition is identical for every point sharing a
    // bucket, so this hoists it out of the per-point path instead of recomputing it on every iteration.
    auto [it, inserted] = bucket_pose_cache.try_emplace(bucket_key, Sophus::SE3d{});
    if (inserted) {
      it->second = scan_to_scan_motion_inverse * relative_pose_at_time(timestamps[i]);
    }
    deskewed[i] = it->second * frame[i];
  }
  return deskewed;
}

using LinearSystem = std::tuple<Eigen::Matrix6d, Eigen::Vector6d, double>;
LinearSystem build_icp_linear_system(const Sophus::SE3d& current_pose,
                                     const cio_lio::core::Vector3dVector& frame,
                                     const cio_lio::core::BonxaiLocalMap<CovarianceInformedCell>& voxel_map,
                                     const double& max_correspondence_distance) {
  // Task: the correspondence count used to travel as a std::atomic<int>, incremented once per
  // in-range point from every TBB worker -- a single shared cache line contended by all threads on
  // the hot per-point path. It's folded into the reduction tuple instead: each range/thread accumulates
  // its own local count (via the same std::transform_reduce/parallel_reduce combine that already
  // privatizes H/b/chi per range), and counts are only summed across ranges at TBB's own merge step
  // (O(log ranges), not O(points)) -- no atomic, no cross-core contention.
  using ReducedSystem = std::tuple<Eigen::Matrix6d, Eigen::Vector6d, double, int>;
  auto linear_system_reduce = [](ReducedSystem lhs, const ReducedSystem& rhs) {
    auto& [lhs_H, lhs_b, lhs_chi, lhs_n] = lhs;
    const auto& [rhs_H, rhs_b, rhs_chi, rhs_n] = rhs;
    lhs_H += rhs_H;
    lhs_b += rhs_b;
    lhs_chi += rhs_chi;
    lhs_n += rhs_n;
    return lhs;
  };

  // The only parallel part
  using points_iterator = std::vector<Eigen::Vector3d>::const_iterator;
  const auto& [H_icp, b_icp, chi_icp, num_correspondences] = tbb::parallel_reduce(
      // Range
      tbb::blocked_range<points_iterator>{frame.cbegin(), frame.cend()},
      // Identity
      ReducedSystem(Eigen::Matrix6d::Zero(), Eigen::Vector6d::Zero(), 0.0, 0),
      // 1st Lambda: Parallel computation
      [&](const tbb::blocked_range<points_iterator>& r, ReducedSystem J) -> ReducedSystem {
        // Task 37: one accessor per TBB range, reused across every point in it, instead of one per
        // point -- lets Bonxai's ConstAccessor node-cache actually do its job across spatially-coherent
        // consecutive queries instead of starting cold on every single point.
        auto accessor = voxel_map.create_const_accessor();
        return std::transform_reduce(r.begin(), r.end(), std::move(J), linear_system_reduce, [&](const auto& point) {
          // Compute data association and linear system
          LinearSystem ls;
          double closest_distance = 0.0;
          const Eigen::Vector3d transformed_point = current_pose * point;
          if(voxel_map.get_closest_neighbor(accessor, transformed_point,ls,closest_distance))
          {
            if (closest_distance < max_correspondence_distance) {
              const auto& [H, b, chi] = ls;
              return ReducedSystem(H, b, chi, 1);
            }
          }
          // TODO (meher): additional 0 add flops, which may hurt single threaded perf slightly
          return ReducedSystem(Eigen::Matrix6d::Zero(), Eigen::Vector6d::Zero(), 0.0, 0);
        });
      },
      // 2nd Lambda: Parallel reduction of the private Jacobians
      linear_system_reduce);

  if (num_correspondences == 0) {
    throw std::runtime_error("Number of correspondences are 0.");
  }

  return {H_icp / num_correspondences, b_icp / num_correspondences, 0.5 * chi_icp};
}

LinearSystem build_orientation_linear_system(const Sophus::SE3d& current_pose,
                                             const Eigen::Vector3d& local_gravity_estimate) {
  const Sophus::SO3d& current_rotation = current_pose.so3();
  const Eigen::Vector3d predicted_gravity =
      current_rotation.inverse() * (-1 * gravity()); // points upwards, same as local_gravity_estimate
  const Eigen::Vector3d residual = predicted_gravity - local_gravity_estimate;

  Eigen::Matrix3_6d J_ori = Eigen::Matrix3_6d::Zero();
  J_ori.block<3, 3>(0, 3) = current_rotation.inverse().matrix() * Sophus::SO3d::hat(-1 * gravity()).matrix();

  return LinearSystem{J_ori.transpose() * J_ori, J_ori.transpose() * residual, 0.5 * residual.squaredNorm()};
}

Sophus::SE3d icp(const Vector3dVector& frame,
                 const BonxaiLocalMap<CovarianceInformedCell>& voxel_map,
                 const Sophus::SE3d& initial_guess,
                 const LIO::Config& config,
                 const std::optional<AccelInfo>& optional_accel_info) {
  // in case config disables it, or we don't have valid IMU information for this icp loop, beta is -1
  const double beta = (config.min_beta > 0 && optional_accel_info.has_value())
                          ? (config.min_beta * (1 + optional_accel_info->accel_mag_variance))
                          : -1;
  // Scaled off the *effective* ICP resolution rather than a fixed value -- see
  // max_correspondence_distance_multiplier's doc comment for why a static distance starves ICP of
  // correspondences once icp_voxel_multiplier/preprocess_voxel_size coarsen the actual point spacing.
  const double max_correspondence_distance =
      effective_scan_voxel_size(config) * config.max_correspondence_distance_multiplier;

  Sophus::SE3d current_pose = initial_guess;

  for (size_t i = 0; i < config.max_iterations; ++i) {
    const auto& [H, b, chi] = std::invoke([&]() -> LinearSystem {
      const auto& [H_icp, b_icp, chi_icp] =
          build_icp_linear_system(current_pose, frame, voxel_map, max_correspondence_distance);
      if (beta >= 0) {
        const auto& [H_ori, b_ori, chi_ori] =
            build_orientation_linear_system(current_pose, optional_accel_info->local_gravity_estimate);
        return {H_icp + H_ori / beta, b_icp + b_ori / beta, chi_icp + (chi_ori / beta)};
      }
      return {H_icp, b_icp, chi_icp};
    });

    const Eigen::Vector6d dx = H.ldlt().solve(-b);
    current_pose = Sophus::SE3d::exp(dx) * current_pose;

    if (dx.norm() < config.convergence_criterion || i == (config.max_iterations - 1)) {
      // TODO: proper debug logging
      // std::cout << "iter " << i << ", beta: " << beta << ", chi: " << chi << ", num_assoc: " <<
      // correspondences.size() << "\n";
      break;
    }
  }
  return current_pose;
}

inline Sophus::SO3d align_accel_to_z_world(const Eigen::Vector3d& accel) {
  //  unobservable in the gravity direction, and the z in R.log() will always be 0
  const Eigen::Vector3d z_world = {0.0, 0.0, 1.0};
  const Eigen::Quaterniond quat_accel = Eigen::Quaterniond::FromTwoVectors(accel, z_world);
  return Sophus::SO3d(quat_accel);
}
} // namespace

// ==========================
//   actual LIO class stuff
// ==========================

namespace cio_lio::core {
    LIO::LIO(const Config& config_)
        : config(config_), map(localMapConfiguration{.voxel_size = effective_voxel_size(config_), .clipping_distance =config_.max_range, .single_cell_search = config_.single_cell_search}) {
    // Pin TBB's worker pool to config.max_num_threads (0 = leave at TBB default).
    [[maybe_unused]] static const auto tbb_thread_limit = [&] {
        const int threads = config.max_num_threads > 0 ? config.max_num_threads : tbb::this_task_arena::max_concurrency();
        return tbb::global_control(tbb::global_control::max_allowed_parallelism, static_cast<size_t>(threads));
    }();
    if (config.use_decoupled_downsampling) {
        _decoupled_indexer.emplace();
    }
    if (config.preprocess_num_threads > 0) {
        _preprocess_arena.emplace(config.preprocess_num_threads);
    }
    }
    // ==========================
    //          private
    // ==========================

    void LIO::initialize(const Nsec lidar_time) {
    if (interval_stats.imu_count == 0) {
        std::cerr << "[WARNING] Cannot initialize. No imu measurements received.\n";
        // lidar_state.time has the time from the previous lidar, which we didn't log if init_phase was on
        poses_with_timestamps.emplace_back(lidar_state.time, lidar_state.pose);
        _initialized = true;
        return;
    }

    const Eigen::Vector3d avg_accel = interval_stats.imu_acceleration_sum / interval_stats.imu_count;
    const Eigen::Vector3d avg_gyro = interval_stats.angular_velocity_sum / interval_stats.imu_count;

    const Sophus::SO3d initial_rotation = align_accel_to_z_world(avg_accel);
    lidar_state.pose.so3() = initial_rotation;
    imu_state = lidar_state;

    // lidar_state.time has the time from the previous lidar, which we didn't log if init_phase was on
    poses_with_timestamps.emplace_back(lidar_state.time, lidar_state.pose);

    // the pose for the current time gets logged at the end of register_scan in the typical fashion
    lidar_state.time = lidar_time;
    imu_state.time = lidar_time;

    const Eigen::Vector3d local_gravity = imu_state.pose.so3().inverse() * gravity();
    imu_bias.accelerometer = avg_accel + local_gravity;
    imu_bias.gyroscope = avg_gyro;

    _initialized = true;
    std::cout << "[INFO] Odometry map frame initialized using " << interval_stats.imu_count
                << " IMU measurements. Estimated initial rotation [se(3)] is " << imu_state.pose.so3().log().transpose()
                << "\n";
    std::cout << "[INFO] Estimated accel bias: " << imu_bias.accelerometer.transpose()
                << ", gyro bias: " << imu_bias.gyroscope.transpose() << "\n";
    }

    Vector3dVector LIO::bootstrap_first_scan(const Vector3dVector& scan, const Nsec current_lidar_time) {
    lidar_state.time = current_lidar_time;
    imu_state = lidar_state;

    if (_decoupled_indexer.has_value()) {
        // Decoupled path bypasses preprocess_scan()/downsample_scan() entirely -- keypoints aren't
        // needed here (no ICP happens against an empty map), only the map input (fine_points).
        Vector3dVector filtered_frame = clip_scan(scan, config);
        if (!config.initialization_phase) {
            const auto strategy =
                config.use_first_wins_reduce ? ReduceStrategy::FirstWins : ReduceStrategy::ClosestToCenter;
            const auto decoupled_result =
                _decoupled_indexer->compute(filtered_frame, config.preprocess_voxel_size,
                                            config.icp_voxel_multiplier, strategy);
            map.update(decoupled_result.fine_points, lidar_state.pose);
            std::cout << "[INFO] Odometry map frame initialized with first lidar scan.\n";
        }
        return filtered_frame;
    }

    auto preproc = preprocess_scan(scan, config);
    if (!config.initialization_phase) {
        map.update(preproc.keypoints, lidar_state.pose);
        std::cout << "[INFO] Odometry map frame initialized with first lidar scan.\n";
    }
    return std::move(preproc.filtered_frame);
    }

    std::pair<Eigen::Vector3d, Eigen::Vector3d> LIO::motion_priors_from_imu(const Nsec current_lidar_time) {
    if (config.initialization_phase && !_initialized) {
        // assume static and
        initialize(current_lidar_time);
        return {Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
    }
    if (interval_stats.imu_count == 0) {
        std::cerr << "[WARNING] No Imu measurements in interval to average. Assuming constant velocity motion.\n";
        return {Eigen::Vector3d::Zero(), lidar_state.angular_velocity};
    }
    const Eigen::Vector3d avg_body_accel = interval_stats.body_acceleration_sum / interval_stats.imu_count;
    const Eigen::Vector3d avg_ang_vel = interval_stats.angular_velocity_sum / interval_stats.imu_count;
    if (avg_body_accel.norm() > 50.0) {
        std::cerr << "[WARNING] Erratic body acceleration computed, norm > 50 m/s2. Either IMU data is corrupted, or you "
                    "should report an issue.";
    }
    return {avg_body_accel, avg_ang_vel};
    }

    // ==========================
    //          public
    // ==========================

    // ============================ imu ===============================

    void LIO::add_imu_measurement(const ImuControl& base_imu) {
    // Task 34: guards lidar_state (read)/imu_state/interval_stats (read+write) -- also touched by
    // align_and_update()'s commit, possibly concurrently on another thread. This function is already cheap
    // (no point-cloud work), so the lock covers its whole body.
    std::lock_guard<std::mutex> lock(_state_mutex);

    if (lidar_state.time < EPSILON_TIME) {
        static bool warning_skip_till_first_lidar = false;
        if (!warning_skip_till_first_lidar) {
        std::cerr << "[WARNING - ONCE] Skipping IMU, waiting for first LiDAR message.\n";
        warning_skip_till_first_lidar = true;
        }
        _last_real_imu_time = base_imu.time;
        _last_real_base_imu_ang_vel = base_imu.angular_velocity;
        return;
    }

    if (imu_state.time < EPSILON_TIME) {
        imu_state = lidar_state;
    }

    const double dt = to_seconds(base_imu.time - imu_state.time);

    if (dt < 0.0) {
        // messages are out of sync. thats a problem, since we integrate gyro from last lidar time onwards
        std::cerr << "[WARNING] Received IMU message from the past. Can result in errors.\n";
        // maybe skip this imu reading?
    }

    const Eigen::Vector3d unbiased_ang_vel = base_imu.angular_velocity - imu_bias.gyroscope;
    const Eigen::Vector3d unbiased_accel = base_imu.acceleration - imu_bias.accelerometer;

    const Eigen::Vector3d local_gravity = imu_state.pose.so3().inverse() * gravity();
    const Eigen::Vector3d compensated_accel = unbiased_accel + local_gravity;

    // imu state update
    Eigen::Vector6d tau;
    tau.head<3>() = imu_state.velocity * dt + compensated_accel * square(dt) / 2;
    tau.tail<3>() = unbiased_ang_vel * dt;
    imu_state.pose = imu_state.pose * Sophus::SE3d::exp(tau);
    imu_state.velocity += compensated_accel * dt;
    imu_state.angular_velocity = unbiased_ang_vel;
    imu_state.time = base_imu.time;

    interval_stats.update(unbiased_ang_vel, unbiased_accel, compensated_accel);

    _last_real_imu_time = base_imu.time;
    _last_real_base_imu_ang_vel = base_imu.angular_velocity;
    }

    void LIO::add_imu_measurement(const Sophus::SE3d& extrinsic_imu2base, const ImuControl& raw_imu) {
    if (extrinsic_imu2base.log().norm() < EPSILON) {
        add_imu_measurement(raw_imu);
        return;
    }

    if (_last_real_imu_time < EPSILON_TIME) {
        // skip IMU message as we need a previous imu time for extrinsic compensation
        _last_real_imu_time = raw_imu.time;
        return;
    }

    // accounting for the transport-rate
    ImuControl base_imu = raw_imu;
    const Sophus::SO3d& extrinsic_rotation = extrinsic_imu2base.so3();
    base_imu.angular_velocity = extrinsic_rotation * raw_imu.angular_velocity;

    const Eigen::Vector3d& lever_arm = -1 * extrinsic_imu2base.translation();
    const Nsec dt = raw_imu.time - _last_real_imu_time;

    const Eigen::Vector3d angular_acceleration = std::invoke([&]() -> Eigen::Vector3d {
        if (std::chrono::abs(dt) < std::chrono::microseconds(200)) {
        // if dt is less than the equivalent of a 5000 Hz imu, assuming zero ang accel,
        // causes numerical issues otherwise
        static bool warning_imu_too_close = false;
        if (!warning_imu_too_close) {
            std::cerr << "[WARNING - ONCE] Received IMU message with a very short delta to previous IMU message. Ignoring "
                        "all such messages.\n";
            warning_imu_too_close = true;
        }
        return Eigen::Vector3d::Zero();
        } else {
        const Eigen::Vector3d angular_acceleration =
            (base_imu.angular_velocity - _last_real_base_imu_ang_vel) / to_seconds(dt);
        return angular_acceleration;
        }
    });

    base_imu.acceleration = extrinsic_rotation * raw_imu.acceleration + angular_acceleration.cross(lever_arm) +
                            base_imu.angular_velocity.cross(base_imu.angular_velocity.cross(lever_arm));

    this->add_imu_measurement(base_imu);
    }

    // ============================ lidar ===============================

    LIO::PreprocessedFrame LIO::preprocess(const Vector3dVector& scan, const TimestampVector& timestamps) {
    if (timestamps.empty()) {
        throw std::invalid_argument("LIO::preprocess: timestamps must not be empty.");
    }
    // TODO: redundant max compute as its available after process_timestamps
    const Nsec current_lidar_time = *std::max_element(timestamps.cbegin(), timestamps.cend());

    Sophus::SE3d initial_guess;
    std::optional<AccelInfo> accel_info;
    State scan_state;
    Eigen::Vector3d avg_body_accel;
    Eigen::Vector3d avg_ang_vel;
    {
        // Task 34: guards lidar_state/interval_stats/mean_body_acceleration/body_acceleration_covariance --
        // the scan-to-scan state also written by align_and_update() for a previous scan, possibly
        // concurrently on another thread. Held only for this snapshot-and-update, never for the point-cloud
        // work below.
        std::lock_guard<std::mutex> lock(_state_mutex);

        if (lidar_state.time < EPSILON_TIME) {
            const auto filtered_scan = bootstrap_first_scan(scan, current_lidar_time);
            if (poses_with_timestamps.empty()) {
                poses_with_timestamps.emplace_back(lidar_state.time, lidar_state.pose);
            }
            PreprocessedFrame bootstrap_pre;
            bootstrap_pre.bootstrap = true;
            bootstrap_pre.current_lidar_time = current_lidar_time;
            bootstrap_pre.filtered_frame = filtered_scan;
            return bootstrap_pre;
        }

        if (std::chrono::abs(current_lidar_time - lidar_state.time) > std::chrono::seconds(3)) {
            const double diff_seconds = to_seconds(current_lidar_time - lidar_state.time);
            // TODO: std::expected with tl::expected (because ros humble)
            throw std::invalid_argument("Received LiDAR scan with " + std::to_string(diff_seconds) +
                                        " seconds delta to previous scan.");
        }

        //const auto [avg_body_accel, avg_ang_vel] = motion_priors_from_imu(current_lidar_time);
        const std::pair<Eigen::Vector3d, Eigen::Vector3d> motion_priors = motion_priors_from_imu(current_lidar_time);
        avg_body_accel = motion_priors.first;
        avg_ang_vel = motion_priors.second;
        scan_state = lidar_state;

        // compute relative motion using controls -- referencing `this`/lidar_state directly is safe here,
        // still under _state_mutex.
        const auto relative_pose_at_time_locked = [&](const Nsec time) -> Sophus::SE3d {
            return relative_motion(lidar_state, avg_body_accel, avg_ang_vel, time);
        };

        initial_guess = lidar_state.pose * relative_pose_at_time_locked(current_lidar_time);

        // body acceleration filter
        const auto kf_step =
            step_body_accel_filter({.mean = mean_body_acceleration, .covariance= body_acceleration_covariance}, interval_stats,
                                    initial_guess.so3(), current_lidar_time - lidar_state.time, config.max_expected_jerk);
        mean_body_acceleration = kf_step.updated.mean;
        body_acceleration_covariance = kf_step.updated.covariance;
        accel_info = kf_step.info;

        // Consumed just above (motion_priors_from_imu + step_body_accel_filter); reset now rather than
        // after ICP/map-update like before Task 34, so a preprocess() call for the next scan -- which may
        // run concurrently with align_and_update() for this one on another thread -- never reads IMU stats
        // meant for this scan.
        interval_stats.reset();
    }

    // Task 39/40: the point-cloud work below (downsampling in particular) can be genuinely CPU-parallel;
    // running it inside a dedicated tbb::task_arena (config.preprocess_num_threads slots) instead of
    // inline keeps it from competing with align_and_update()'s ICP parallel_reduce for the same
    // process-wide TBB pool during Task 34's preprocess/odometry thread overlap -- see
    // Config::preprocess_num_threads's doc comment. Falls back to running inline, unchanged, when no
    // arena is configured (the default).
    auto preprocess_body = [&]() -> PreprocessedFrame {
    // Task 34: everything from here on touches only by-value-captured locals (scan_state/avg_body_accel/
    // avg_ang_vel/config/scan/timestamps) and this LIO's preprocessing scratch member (_decoupled_indexer,
    // exclusively touched by whichever single thread calls preprocess() in sequence) -- never
    // `lidar_state`/`interval_stats`/etc again, so it's safe to run unlocked, concurrently with
    // align_and_update() still finishing a previous scan on another thread.
    const auto relative_pose_at_time = [scan_state, avg_body_accel, avg_ang_vel](const Nsec time) -> Sophus::SE3d {
        return relative_motion(scan_state, avg_body_accel, avg_ang_vel, time);
    };

#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
    double clip_time_ms = 0.0;
    double deskew_time_ms = 0.0;
    double downsample_time_ms = 0.0;
    double decoupled_preprocess_time_ms = 0.0;
#endif
    Vector3dVector filtered_frame;
    Vector3dVector keypoints;

    if (_decoupled_indexer.has_value()) {
        // Task 41: deskew-after-downsample is now the only ordering (see Config's removed
        // downsample_before_deskew field) -- clip the raw scan first (glim's order), then run the
        // decoupled base pass on the still-undeskewed clipped points; DecoupledScanIndexer's
        // timestamp-carrying overload deskews each finest preprocess-voxel's representative point
        // internally, right after the base pass builds it, before the ICP regroup runs.
        // deskew_time_ms stays 0.0, same convention as downsample_time_ms elsewhere: folded into
        // decoupled_preprocess_time_ms since it now happens inside that one pass.
        const auto strategy =
            config.use_first_wins_reduce ? ReduceStrategy::FirstWins : ReduceStrategy::ClosestToCenter;
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        const auto clip_start_time = std::chrono::steady_clock::now();
#endif
        auto [clipped_points, clipped_timestamps] = clip_scan(scan, timestamps, config);
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        clip_time_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - clip_start_time).count();
        const auto decoupled_start_time = std::chrono::steady_clock::now();
#endif
        DecoupledPreprocessResult decoupled_result;
        if (config.deskew) {
            const Sophus::SE3d scan_to_scan_motion_inverse = relative_pose_at_time(current_lidar_time).inverse();
            decoupled_result = _decoupled_indexer->compute(
                clipped_points, clipped_timestamps, config.preprocess_voxel_size, config.icp_voxel_multiplier,
                [&](const Nsec t) -> Sophus::SE3d { return scan_to_scan_motion_inverse * relative_pose_at_time(t); },
                strategy);
        } else {
            decoupled_result = _decoupled_indexer->compute(clipped_points, config.preprocess_voxel_size,
                                                            config.icp_voxel_multiplier, strategy);
        }
        keypoints = std::move(decoupled_result.keypoints);
        // The map input is DecoupledScanIndexer's own (denser) base-pass output -- this is what
        // reaches map.update()'s plain per-point path (see align_and_update()'s dispatch).
        filtered_frame = std::move(decoupled_result.fine_points);
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        decoupled_preprocess_time_ms = std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - decoupled_start_time)
                                           .count();
#endif
    } else {
        // Task 30, Option 1 / Task 41: clip + downsample the raw scan first (glim's order), then
        // deskew only the surviving, already-reduced points -- deskewing the full-resolution scan
        // before downsampling discards it is pure waste (Task 32), so that ordering no longer
        // exists as an option.
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        const auto clip_start_time = std::chrono::steady_clock::now();
#endif
        auto [clipped_points, clipped_timestamps] = clip_scan(scan, timestamps, config);
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        clip_time_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - clip_start_time).count();
        const auto downsample_start_time = std::chrono::steady_clock::now();
#endif
        auto [downsampled_points, downsampled_timestamps] = downsample_scan(clipped_points, clipped_timestamps, config);
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        downsample_time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                       downsample_start_time)
                                 .count();
        const auto deskew_start_time = std::chrono::steady_clock::now();
#endif
        Vector3dVector deskewed = config.deskew
            ? deskew_scan(downsampled_points, downsampled_timestamps, current_lidar_time, relative_pose_at_time,
                          config.deskew_time_bucket_eps)
            : std::move(downsampled_points);
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        deskew_time_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - deskew_start_time).count();
#endif
        // Under this ordering there's only ever one resolution: what would otherwise be a separate
        // full-resolution "filtered_frame" is the same downsampled+deskewed set as the ICP keypoints.
        keypoints = deskewed;
        filtered_frame = std::move(deskewed);
    }

    if (keypoints.size() < 10) {
        const std::string error_msg =
            "Keypoints for ICP registration = " + std::to_string(keypoints.size()) +
            ", this is too little for ICP and likely unintended. Input scan size = " + std::to_string(scan.size()) +
            ". Config voxel size = " + std::to_string(effective_voxel_size(config)) +
            ". Either the input scan is corrupt (empty) or the downsampling is too aggressive.";
        throw std::invalid_argument(error_msg);
    }

    PreprocessedFrame pre;
    pre.current_lidar_time = current_lidar_time;
    pre.initial_guess = initial_guess;
    pre.filtered_frame = std::move(filtered_frame);
    pre.keypoints = std::move(keypoints);
    pre.accel_info = accel_info;
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
    pre.preprocess_time_ms = clip_time_ms + deskew_time_ms + downsample_time_ms;
    pre.clip_time_ms = clip_time_ms;
    pre.deskew_time_ms = deskew_time_ms;
    pre.downsample_time_ms = downsample_time_ms;
    pre.decoupled_preprocess_time_ms = decoupled_preprocess_time_ms;
#endif
    return pre;
    };

    if (_preprocess_arena) {
        return _preprocess_arena->execute(preprocess_body);
    }
    return preprocess_body();
    }

    Vector3dVector LIO::align_and_update(const PreprocessedFrame& pre) {
    if (pre.bootstrap) {
        // bootstrap_first_scan() already did everything (state stamped, map seeded) inside preprocess().
        return pre.filtered_frame;
    }

    const Vector3dVector& map_input = pre.keypoints;
    bool accept_icp_update = true;
    Sophus::SE3d candidate_pose = pre.initial_guess;
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
    ICPDebugInfo debug_info;
    debug_info.initial_guess = pre.initial_guess;
    debug_info.lidar_time = pre.current_lidar_time;
    debug_info.optimized_pose = pre.initial_guess;
    debug_info.accepted_pose = pre.initial_guess;
    debug_info.accepted = false;
    debug_info.delta_norm = 0.0;
    debug_info.preprocess_time_ms = pre.preprocess_time_ms;
    debug_info.clip_time_ms = pre.clip_time_ms;
    debug_info.deskew_time_ms = pre.deskew_time_ms;
    debug_info.downsample_time_ms = pre.downsample_time_ms;
    debug_info.decoupled_preprocess_time_ms = pre.decoupled_preprocess_time_ms;
    debug_info.keypoints_count = static_cast<double>(pre.keypoints.size());
    debug_info.filtered_frame_count = static_cast<double>(pre.filtered_frame.size());
#endif
    const bool map_is_empty = map.empty();
    if (!map_is_empty) {
        SCOPED_PROFILER("ICP");
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        const auto icp_start_time = std::chrono::steady_clock::now();
#endif
        const Sophus::SE3d optimized_pose = icp(pre.keypoints, map, pre.initial_guess, config, pre.accel_info);
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        debug_info.icp_time_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - icp_start_time).count();
#endif

        const Sophus::SE3d motion = pre.initial_guess.inverse() * optimized_pose;
        const double delta_norm = motion.translation().norm();
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        debug_info.optimized_pose = optimized_pose;
        debug_info.delta_norm = delta_norm;
#endif
        if (delta_norm > config.max_pose_delta) {
            std::cerr << "[WARNING] Rejecting ICP update: translation delta " << delta_norm
                      << " exceeds max_pose_delta=" << config.max_pose_delta << "\n";
            accept_icp_update = false;
            candidate_pose = pre.initial_guess;
        } else {
            accept_icp_update = true;
            candidate_pose = optimized_pose;
        }
    } else {
        accept_icp_update = false;
    }

    {
        // Task 34: guards the lidar_state/imu_state/poses_with_timestamps commit -- the same state
        // preprocess() reads (under this same mutex) for a later scan, possibly concurrently on another
        // thread. Released before map.update() below, which only this phase ever touches (see
        // BaseNode::local_map_mutex for its own synchronization against the map-publish thread).
        std::lock_guard<std::mutex> lock(_state_mutex);

        const double dt = to_seconds(pre.current_lidar_time - lidar_state.time);
        const Eigen::Vector3d previous_velocity = lidar_state.velocity;
        const Sophus::SE3d motion_from_prev = lidar_state.pose.inverse() * candidate_pose;
        Eigen::Vector6d local_velocity;
        Eigen::Vector3d local_linear_acceleration;
        if(dt != 0.0){
            local_velocity = motion_from_prev.log() / dt;
            local_linear_acceleration =
            (local_velocity.head<3>() - motion_from_prev.so3().inverse() * previous_velocity) / dt;
        }
        else{
            local_velocity = Eigen::Vector6d::Zero();
            local_linear_acceleration = Eigen::Vector3d::Zero();
        }
        lidar_state.pose = candidate_pose;
        lidar_state.velocity = local_velocity.head<3>();
        lidar_state.angular_velocity = local_velocity.tail<3>();
        lidar_state.linear_acceleration = local_linear_acceleration;

        // even if map is empty, time should still update
        lidar_state.time = pre.current_lidar_time;
        // reset imu to last know lidar state
        imu_state = lidar_state;

        poses_with_timestamps.emplace_back(lidar_state.time, lidar_state.pose);
    }

    if (map_is_empty || accept_icp_update) {
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        const auto map_update_start_time = std::chrono::steady_clock::now();
#endif
        if (config.use_decoupled_downsampling) {
            // Task 44: dense fine_points (via pre.filtered_frame), plain per-point path.
            map.update(pre.filtered_frame, lidar_state.pose);
        } else {
            map.update(map_input, lidar_state.pose);
        }
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        debug_info.map_update_time_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - map_update_start_time).count();
#endif
    }
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
    debug_info.accepted = accept_icp_update;
    debug_info.accepted_pose = lidar_state.pose;
    last_debug_info = debug_info;
#endif

    return pre.filtered_frame;
    }

    Vector3dVector LIO::register_scan(const Vector3dVector& scan, const TimestampVector& timestamps) {
    return align_and_update(preprocess(scan, timestamps));
    }

    Vector3dVector LIO::register_scan(const Sophus::SE3d& extrinsic_lidar2base,
                                    const Vector3dVector& scan,
                                    const TimestampVector& timestamps) {
    if (extrinsic_lidar2base.log().norm() < EPSILON) {
        return register_scan(scan, timestamps);
    }

    Vector3dVector transformed_scan(scan.size());
    std::transform(scan.cbegin(), scan.cend(), transformed_scan.begin(),
                    [&](const Eigen::Vector3d& p) { return extrinsic_lidar2base * p; });
    Vector3dVector frame = register_scan(transformed_scan, timestamps);
    transform_points(extrinsic_lidar2base.inverse(), frame);
    return frame;
    }

    double effective_voxel_size(const LIO::Config& config) {
        return config.voxel_size;
    }

    double effective_scan_voxel_size(const LIO::Config& config) {
        if (!config.use_decoupled_downsampling) {
            return config.scan_voxel_size;
        }
        return config.preprocess_voxel_size * static_cast<double>(config.icp_voxel_multiplier);
    }
};