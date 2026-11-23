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
#include "cio_lio_core/cloud_deskewing.hpp"
#include "cio_lio_core/imu_preintegration.hpp"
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

// deskew_scan() moved to cloud_deskewing.hpp (Task 47) so the windowed multi-scan registration's
// own per-scan deskewing can reuse it directly instead of duplicating it.

using LinearSystem = std::tuple<Eigen::Matrix6d, Eigen::Vector6d, double>;
using CountedLinearSystem = std::tuple<Eigen::Matrix6d, Eigen::Vector6d, double, int>;

// Configures the process-wide cell model (CovarianceInformedCell::setModelConfig) and returns the map
// configuration.
cio_lio::map::localMapConfiguration configure_map(const LIO::Config& config) {
  cio_lio::map::CellModelConfig cell;
  cell.residual_sigma = config.residual_sigma;
  cell.quad_n_floor = config.quad_n_floor;
  cell.quad_n_cls = config.quad_n_cls;
  cell.quad_n_cls_second = config.quad_n_cls_second;
  cell.quad_n_ratio = config.quad_n_ratio;
  cell.map_min_scans = config.map_min_scans;
  cell.map_scan_weight = config.map_scan_weight;
  cell.robust_scale = config.quad_n_robust;
  CovarianceInformedCell::setModelConfig(cell);

  return cio_lio::map::localMapConfiguration{.voxel_size = effective_voxel_size(config),
                                             .clipping_distance = config.max_range,
                                             .single_cell_search = config.single_cell_search,
                                             .clip_every = config.map_clip_every};
}

// Task 75: sigma per metre of the windows' systematic drift, [translation; roll, pitch, yaw] (PoseCovWindow).
Eigen::Vector6d drift_rates(const LIO::Config& config) {
  Eigen::Vector6d rates;
  rates << config.pose_cov_drift_trans, config.pose_cov_drift_trans, config.pose_cov_drift_trans,
      config.pose_cov_drift_roll, config.pose_cov_drift_pitch, config.pose_cov_drift_yaw;
  return rates;
}

// Task 73 (I3): a non-null `cells` (one entry per point of `frame`) receives the cell each point was associated
// with in this iteration, nullptr where it had none; the system is the same either way.
CountedLinearSystem build_icp_linear_system(const Sophus::SE3d& current_pose,
                                     const cio_lio::core::Vector3dVector& frame,
                                     const cio_lio::core::BonxaiLocalMap<CovarianceInformedCell>& voxel_map,
                                     const double& max_correspondence_distance,
                                     std::vector<const CovarianceInformedCell*>* cells = nullptr) {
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
          // Follow-up investigation (2026-08-23, user-requested): `point` is already the LOCAL-frame
          // point -- pass it (and current_pose separately) instead of pre-transforming it to world
          // frame here, so CovarianceInformedCell::get_contribution() can build a RIGHT (body-frame)
          // perturbation Jacobian. get_closest_neighbor() still does the spatial lookup in world frame
          // internally (computing pose * point_local itself). See that method's doc comment.
          const CovarianceInformedCell* cell = nullptr;
          const bool found =
              voxel_map.get_closest_neighbor(accessor, point, current_pose, ls, closest_distance, cells ? &cell : nullptr);
          if (cells != nullptr) {
            // Written by index: no two ranges touch the same entry.
            (*cells)[static_cast<std::size_t>(&point - frame.data())] =
                found && closest_distance < max_correspondence_distance ? cell : nullptr;
          }
          if(found)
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
    return {Eigen::Matrix6d::Zero(), Eigen::Vector6d::Zero(), 0.0, 0};
  }

  return {H_icp / num_correspondences, b_icp / num_correspondences, 0.5 * chi_icp, num_correspondences};
}

constexpr double CYCLE_STEP_THRESHOLD = 1e-3;
constexpr double CYCLE_OPPOSITE_COSINE = -0.9;

// Task 73 (I3): a non-null `cells` ends up with the associations of the last iteration (see
// build_icp_linear_system), all nullptr if the map offered none.
Sophus::SE3d icp(const Vector3dVector& frame,
                 const BonxaiLocalMap<CovarianceInformedCell>& voxel_map,
                 const Sophus::SE3d& initial_guess,
                 const LIO::Config& config,
                 int& iterations,
                 std::vector<const CovarianceInformedCell*>* cells = nullptr) {
  if (cells != nullptr) {
    cells->assign(frame.size(), nullptr);
  }
  iterations = 0;
  // Scaled off the *effective* ICP resolution rather than a fixed value -- see
  // max_correspondence_distance_multiplier's doc comment for why a static distance starves ICP of
  // correspondences once icp_voxel_multiplier/preprocess_voxel_size coarsen the actual point spacing.
  const double max_correspondence_distance =
      effective_scan_voxel_size(config) * config.max_correspondence_distance_multiplier;

  Sophus::SE3d current_pose = initial_guess;
  Eigen::Vector6d previous_dx = Eigen::Vector6d::Zero();

  for (size_t i = 0; i < config.max_iterations; ++i) {
    ++iterations;
    const auto& [H, b, chi, num_correspondences] =
        build_icp_linear_system(current_pose, frame, voxel_map, max_correspondence_distance, cells);
    if (num_correspondences == 0) {
      // Cells stay inactive for their first map_min_scans scans, so right after start-up the map can
      // legitimately offer no correspondence -- keep the IMU prediction.
      break;
    }

    // Follow-up investigation (2026-08-23, user-requested): fixed LM damping on H's diagonal -- see
    // LIO::Config::levenberg_marquardt_damping's doc comment.
    const Eigen::Matrix6d H_damped = H + config.levenberg_marquardt_damping * Eigen::Matrix6d::Identity();
    const Eigen::Vector6d dx = H_damped.ldlt().solve(-b);
    // cio_lio_step.md §2.4: two consecutive, nearly opposite small steps are a 2-cycle -- stop half way.
    const bool is_cycle = config.icp_cycle_stop && i > 0 && dx.norm() < CYCLE_STEP_THRESHOLD &&
                          dx.dot(previous_dx) < CYCLE_OPPOSITE_COSINE * dx.norm() * previous_dx.norm();
    if (is_cycle) {
      current_pose = current_pose * Sophus::SE3d::exp(0.5 * dx);
      break;
    }
    previous_dx = dx;
    // Follow-up investigation (2026-08-23, user-requested): RIGHT (body-frame) perturbation update,
    // pairing build_icp_linear_system()'s new J = [R, -R*hat(point_local)] Jacobian (see
    // CovarianceInformedCell::get_contribution()'s doc comment) -- was `Sophus::SE3d::exp(dx) *
    // current_pose` (LEFT/world-frame), which is what the OLD `J = [I, -hat(point_world)]` Jacobian
    // paired with.
    current_pose = current_pose * Sophus::SE3d::exp(dx);

    if (dx.norm() < config.convergence_criterion || i == (config.max_iterations - 1)) {
      // TODO: proper debug logging
      // std::cout << "iter " << i << ", chi: " << chi << ", num_assoc: " << correspondences.size() << "\n";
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
        : config(config_), map(configure_map(config_)),
          m_drift_short{config_.pose_cov && config_.pose_cov_windows ? config_.pose_cov_window_short : 0,
                        drift_rates(config_)},
          m_drift_long{config_.pose_cov && config_.pose_cov_windows ? config_.pose_cov_window_long : 0,
                       drift_rates(config_)} {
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
    if (config.map_alignment_sector && !config.pose_cov) {
        std::cerr << "[WARNING] map_alignment_sector needs pose_cov: the cells receive no alignment sector.\n";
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
    // Task 80: the oracle map's pose for this scan, if any (consumed here: align_and_update() skips the bootstrap).
    const Sophus::SE3d map_pose = map_pose_override.value_or(lidar_state.pose);
    map_pose_override.reset();
    // Task 83: the viewpoint gate starts from the scan that seeds the map (here unless initialization_phase).
    last_scan_mapped = !config.initialization_phase;
    if (last_scan_mapped) {
        m_last_map_pose = map_pose;
        ++m_mapped_scans;
    }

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
            map.update(decoupled_result.fine_points, map_pose);
            std::cout << "[INFO] Odometry map frame initialized with first lidar scan.\n";
        }
        return filtered_frame;
    }

    auto preproc = preprocess_scan(scan, config);
    if (!config.initialization_phase) {
        map.update(config.map_all_points ? clip_scan(scan, config) : preproc.keypoints, map_pose);
        std::cout << "[INFO] Odometry map frame initialized with first lidar scan.\n";
    }
    return std::move(preproc.filtered_frame);
    }

    // ==========================
    //          public
    // ==========================

    // ============================ imu ===============================

    bool LIO::stateMutexFree() {
    std::unique_lock lock(_state_mutex, std::try_to_lock);
    return lock.owns_lock();
    }

    void LIO::setInitialState(const Sophus::SO3d& attitude, const Eigen::Vector3d& velocity_body) {
    std::lock_guard<std::mutex> lock(_state_mutex);
    if (lidar_state.time >= EPSILON_TIME) {
        return;
    }
    lidar_state.pose.so3() = attitude;
    lidar_state.velocity = velocity_body;
    imu_state = lidar_state;
    }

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

    // Task 45: raw (not yet bias-corrected -- integrate_step() subtracts imu_bias itself)
    // sample, replayed by integrate_dense() in preprocess(). Populated alongside, not
    // instead of, interval_stats above.
    imu_sample_buffer.push_back(base_imu);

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
    State scan_state;
    ScanImuStatistics imu_statistics;
    Eigen::Vector3d velocity_end_offset = Eigen::Vector3d::Zero();
    Eigen::Vector3d velocity_prediction = Eigen::Vector3d::Zero();
    bool has_velocity_prediction = false;
    {
        // Task 34: guards lidar_state/interval_stats -- the scan-to-scan state also written by
        // align_and_update() for a previous scan, possibly
        // concurrently on another thread. Held only for this snapshot-and-update, never for the point-cloud
        // work below. Task 45 also guards imu_sample_buffer/dense_traj_buffer here, same rationale.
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

        // Task 45: on-manifold IMU preintegration replaces the previous single
        // constant-average model (motion_priors_from_imu()/relative_motion()) -- replays
        // imu_sample_buffer (raw samples accumulated since the last scan, populated in
        // add_imu_measurement()) through integrate_dense(), producing both the ICP
        // initial guess (the trajectory's last pose) and the dense per-sample trajectory
        // preprocess_body's relative_pose_at_time functor interpolates for deskewing.
        if (config.initialization_phase && !_initialized) {
            // assume static and
            initialize(current_lidar_time);
            initial_guess = lidar_state.pose;
            dense_traj_buffer.reset();
            dense_traj_buffer.push_back(to_seconds(lidar_state.time), lidar_state.pose);
        } else {
            if (imu_sample_buffer.empty()) {
                std::cerr << "[WARNING] No Imu measurements in interval to integrate. Assuming zero motion.\n";
            }
            Eigen::Vector3d imu_end_velocity;
            integrate_dense(imu_sample_buffer, lidar_state.pose, lidar_state.velocity, lidar_state.time,
                            current_lidar_time, imu_bias, gravity(), dense_traj_buffer, &imu_end_velocity);
            initial_guess = dense_traj_buffer.poses().back();
            const double interval = to_seconds(current_lidar_time - lidar_state.time);
            if (interval > 0.0) {
                const Eigen::Vector3d imu_mean_velocity =
                    (lidar_state.pose.inverse() * initial_guess).log().head<3>() / interval;
                if (config.velocity_end_of_interval) {
                    // Task 83: same convention as the registered velocity in align_and_update(), applied to the IMU
                    // prediction, so that a prediction the ICP keeps unchanged ends at the IMU's own end velocity.
                    velocity_end_offset = imu_end_velocity - imu_mean_velocity;
                }
                // Task 87: the IMU prediction of the velocity the state will hold, in the same convention.
                velocity_prediction = config.velocity_end_of_interval ? imu_end_velocity : imu_mean_velocity;
                has_velocity_prediction = true;
            }
        }
        scan_state = lidar_state;
        if (config.pose_cov && config.pose_cov_imu) {
            imu_statistics = scanImuStatistics(imu_sample_buffer.samples(),
                                               *std::min_element(timestamps.cbegin(), timestamps.cend()),
                                               current_lidar_time, imu_bias.accelerometer);
        }

        // Consumed just above (integrate_dense); reset now rather than
        // after ICP/map-update like before Task 34, so a preprocess() call for the next scan -- which may
        // run concurrently with align_and_update() for this one on another thread -- never reads IMU stats
        // meant for this scan.
        interval_stats.reset();
        imu_sample_buffer.reset();
    }

    // Task 39/40: the point-cloud work below (downsampling in particular) can be genuinely CPU-parallel;
    // running it inside a dedicated tbb::task_arena (config.preprocess_num_threads slots) instead of
    // inline keeps it from competing with align_and_update()'s ICP parallel_reduce for the same
    // process-wide TBB pool during Task 34's preprocess/odometry thread overlap -- see
    // Config::preprocess_num_threads's doc comment. Falls back to running inline, unchanged, when no
    // arena is configured (the default).
    auto preprocess_body = [&]() -> PreprocessedFrame {
    // Task 34: everything from here on touches only by-value-captured locals (scan_state/config/scan/
    // timestamps) and this LIO's preprocessing scratch members (_decoupled_indexer, dense_traj_buffer --
    // both exclusively touched by whichever single thread calls preprocess() in sequence, and
    // dense_traj_buffer already fully computed by this point, read-only from here on) -- never
    // `lidar_state`/`interval_stats`/etc again, so it's safe to run unlocked, concurrently with
    // align_and_update() still finishing a previous scan on another thread.
    const Sophus::SE3d scan_state_pose = scan_state.pose;
    const auto relative_pose_at_time = [scan_state_pose, this](const Nsec time) -> Sophus::SE3d {
        return scan_state_pose.inverse() * interpolate(dense_traj_buffer, to_seconds(time));
    };

#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
    double clip_time_ms = 0.0;
    double deskew_time_ms = 0.0;
    double downsample_time_ms = 0.0;
    double decoupled_preprocess_time_ms = 0.0;
    double map_deskew_time_ms = 0.0;
    cio_lio::map::DecoupledPreprocessResult::Timing decoupled_timing;
#endif
    Vector3dVector filtered_frame;
    Vector3dVector keypoints;
    Vector3dVector map_points;
    std::vector<double> keypoint_times;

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
        if (config.pose_cov && config.pose_cov_imu) {
            keypoint_times.reserve(keypoints.size());
            for (const uint32_t index : decoupled_result.keypoint_source_indices) {
                keypoint_times.push_back(to_seconds(clipped_timestamps[index] - current_lidar_time));
            }
        }
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        decoupled_timing = decoupled_result.timing;
#endif
        if (config.map_all_points) {
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
            const auto map_deskew_start_time = std::chrono::steady_clock::now();
#endif
            map_points = config.deskew ? deskew_scan(clipped_points, clipped_timestamps, current_lidar_time,
                                                     relative_pose_at_time, config.deskew_time_bucket_eps)
                                       : clipped_points;
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
            map_deskew_time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                           map_deskew_start_time)
                                     .count();
#endif
        }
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
        if (config.map_all_points) {
            map_points = config.deskew ? deskew_scan(clipped_points, clipped_timestamps, current_lidar_time,
                                                     relative_pose_at_time, config.deskew_time_bucket_eps)
                                       : clipped_points;
        }
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        downsample_time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                       downsample_start_time)
                                 .count();
        const auto deskew_start_time = std::chrono::steady_clock::now();
#endif
        if (config.pose_cov && config.pose_cov_imu) {
            keypoint_times.reserve(downsampled_timestamps.size());
            for (const Nsec& time : downsampled_timestamps) {
                keypoint_times.push_back(to_seconds(time - current_lidar_time));
            }
        }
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
    pre.map_points = std::move(map_points);
    pre.keypoint_times = std::move(keypoint_times);
    pre.imu_statistics = imu_statistics;
    pre.velocity_end_offset = velocity_end_offset;
    pre.velocity_prediction = velocity_prediction;
    pre.has_velocity_prediction = has_velocity_prediction;
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
    pre.preprocess_time_ms = clip_time_ms + deskew_time_ms + downsample_time_ms;
    pre.clip_time_ms = clip_time_ms;
    pre.deskew_time_ms = deskew_time_ms;
    pre.downsample_time_ms = downsample_time_ms;
    pre.decoupled_preprocess_time_ms = decoupled_preprocess_time_ms;
    pre.map_deskew_time_ms = map_deskew_time_ms;
    pre.decoupled_timing = decoupled_timing;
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
    debug_info.map_deskew_time_ms = pre.map_deskew_time_ms;
    debug_info.decoupled_timing = pre.decoupled_timing;
    debug_info.keypoints_count = static_cast<double>(pre.keypoints.size());
    debug_info.filtered_frame_count = static_cast<double>(pre.filtered_frame.size());
#endif
    const bool map_is_empty = map.empty();
    if (!map_is_empty) {
        SCOPED_PROFILER("ICP");
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        const auto icp_start_time = std::chrono::steady_clock::now();
#endif
        int icp_iterations = 0;
        // Task 73 (I3): with pose_cov_icp_associations the ICP keeps its last associations for the pose covariance.
        const bool keep_cells = config.pose_cov && config.pose_cov_icp_associations;
        const Sophus::SE3d optimized_pose =
            icp(pre.keypoints, map, pre.initial_guess, config, icp_iterations, keep_cells ? &m_icp_cells : nullptr);
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        debug_info.icp_time_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - icp_start_time).count();
        debug_info.icp_iterations = icp_iterations;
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

    // Task 65: pose covariance at the accepted pose, against the map before it receives this scan.
    PoseCovarianceTerms pose_cov_terms;
    if (config.pose_cov && !map_is_empty && accept_icp_update) {
        const PoseCovarianceConfig pose_cov_config{
            .sigma = config.pose_cov_sigma,
            .variance_cap = config.pose_cov_cap,
            .max_correspondence_distance =
                effective_scan_voxel_size(config) * config.max_correspondence_distance_multiplier,
            .deskew_imu = config.pose_cov_imu,
            .deskew_noise = DeskewNoise{.gyro_noise_density = config.imu_gyro_noise_density,
                                        .acc_noise_density = config.imu_acc_noise_density,
                                        .gyro_bias_sigma = config.imu_gyro_bias_sigma,
                                        .velocity_sigma = config.pose_cov_vel_sigma,
                                        .time_offset_sigma = config.pose_cov_dt_sigma},
            .diagnostics = config.pose_cov_debug};
        pose_cov_terms = computePoseCovariance(pre.keypoints, pre.keypoint_times, pre.imu_statistics, map,
                                               candidate_pose, pose_cov_config,
                                               config.pose_cov_icp_associations ? &m_icp_cells : nullptr);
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
        if (config.velocity_end_of_interval && dt != 0.0) {
            // Task 83: end-of-interval velocity, and the acceleration between two end-of-interval velocities.
            local_velocity.head<3>() += pre.velocity_end_offset;
            local_linear_acceleration =
                (local_velocity.head<3>() - motion_from_prev.so3().inverse() * previous_velocity) / dt;
        }
        if (config.velocity_filter_gain < 1.0 && pre.has_velocity_prediction && dt != 0.0) {
            // Task 87: the registration carries K of the velocity, the IMU prediction 1 - K.
            const double gain = std::clamp(config.velocity_filter_gain, 0.0, 1.0);
            local_velocity.head<3>() =
                pre.velocity_prediction + gain * (local_velocity.head<3>() - pre.velocity_prediction);
            local_linear_acceleration =
                (local_velocity.head<3>() - motion_from_prev.so3().inverse() * previous_velocity) / dt;
        }
        lidar_state.pose = candidate_pose;
        lidar_state.velocity = local_velocity.head<3>();
        lidar_state.angular_velocity = local_velocity.tail<3>();
        lidar_state.linear_acceleration = local_linear_acceleration;
        if (config.pose_cov) {
            lidar_state.pose_covariance = pose_cov_terms.valid
                                              ? pose_cov_terms.total
                                              : Eigen::Matrix6d(config.pose_cov_cap * Eigen::Matrix6d::Identity());
            if (config.pose_cov_windows) {
                // Task 72 (L5): drift over the last D scans, from every scan's covariance.
                const auto window_start = std::chrono::steady_clock::now();
                m_drift_short.add(candidate_pose, lidar_state.pose_covariance);
                m_drift_long.add(candidate_pose, lidar_state.pose_covariance);
                pose_cov_terms.drift_short = m_drift_short.covariance();
                pose_cov_terms.drift_long = m_drift_long.covariance();
                pose_cov_terms.drift_short_scans = m_drift_short.size();
                pose_cov_terms.drift_long_scans = m_drift_long.size();
                if (config.pose_cov_debug) {
                    pose_cov_terms.window_time_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - window_start).count();
                }
            }
            last_pose_cov = pose_cov_terms;
        }

        // even if map is empty, time should still update
        lidar_state.time = pre.current_lidar_time;
        // reset imu to last know lidar state
        imu_state = lidar_state;

        poses_with_timestamps.emplace_back(lidar_state.time, lidar_state.pose);
    }

    // Task 80: the oracle map's pose for this scan, if any; cleared even when the map is not updated.
    const Sophus::SE3d map_pose = map_pose_override.value_or(lidar_state.pose);
    map_pose_override.reset();
    // Task 83: with the viewpoint gate a registered scan enters the map only from a new viewpoint.
    last_scan_mapped = map_is_empty || (accept_icp_update && newViewpoint(map_pose));
    if (last_scan_mapped) {
        m_last_map_pose = map_pose;
        ++m_mapped_scans;
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        const auto map_update_start_time = std::chrono::steady_clock::now();
#endif
        // Task 81: with map_alignment_sector the scan's alignment covariance enters the map with its points.
        const bool with_sector = config.map_alignment_sector && pose_cov_terms.valid;
        const auto update_map = [&](const Vector3dVector& points) {
            if (with_sector) {
                const double scale_sq = config.map_alignment_sector_scale * config.map_alignment_sector_scale;
                map.update(points, map_pose, Eigen::Matrix6d(scale_sq * pose_cov_terms.total));
            } else {
                map.update(points, map_pose);
            }
        };
        if (config.map_all_points) {
            update_map(pre.map_points);
        } else if (config.use_decoupled_downsampling) {
            // Task 44: dense fine_points (via pre.filtered_frame), plain per-point path.
            update_map(pre.filtered_frame);
        } else {
            update_map(map_input);
        }
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        debug_info.map_update_time_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - map_update_start_time).count();
        debug_info.map_timing = map.lastUpdateTiming();
        debug_info.map_cell_count = static_cast<double>(map.cellCount());
#endif
    }
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
    debug_info.accepted = accept_icp_update;
    debug_info.accepted_pose = lidar_state.pose;
    last_debug_info = debug_info;
#endif

    return pre.filtered_frame;
    }

    bool LIO::newViewpoint(const Sophus::SE3d& map_pose) const {
    const bool gated = config.map_update_min_translation > 0.0 || config.map_update_min_rotation > 0.0;
    // Task 87: no gate while the map is warming up.
    if (!gated || !m_last_map_pose.has_value() || m_mapped_scans < config.map_update_warmup_scans) {
        return true;
    }
    const Sophus::SE3d step = m_last_map_pose->inverse() * map_pose;
    const bool moved = config.map_update_min_translation > 0.0 &&
                       step.translation().norm() >= config.map_update_min_translation;
    const bool turned = config.map_update_min_rotation > 0.0 &&
                        step.so3().log().norm() >= config.map_update_min_rotation * M_PI / 180.0;
    return moved || turned;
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