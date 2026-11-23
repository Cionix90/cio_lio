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

#include "cio_lio_ros/base_node.hpp"
#include "cio_lio_map/bonxai_local_map.hpp"
#include "cio_lio_core/process_timestamps.hpp"
#include "cio_lio_ros/utils/utils.hpp"
#include <cio_lio_msgs/msg/voxel_covariance.hpp>
#include "cio_lio_msgs/msg/map.hpp"
// other
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {
using namespace std::literals;
} // namespace

namespace cio_lio::core {
// necessary for serializing the config, including the namespacing
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(LIO::Config,
                                   deskew,
                                   max_iterations,
                                   voxel_size,
                                   scan_voxel_size,
                                   max_points_per_voxel,
                                   max_range,
                                   min_range,
                                   convergence_criterion,
                                   max_correspondence_distance_multiplier,
                                   max_num_threads,
                                   initialization_phase,
                                   single_cell_search,
                                   max_pose_delta,
                                   deskew_time_bucket_eps,
                                   use_first_wins_reduce,
                                   preprocess_voxel_size,
                                   icp_voxel_multiplier,
                                   use_decoupled_downsampling,
                                   residual_sigma,
                                   quad_n_floor,
                                   quad_n_cls,
                                   quad_n_cls_second,
                                   quad_n_ratio,
                                   map_all_points,
                                   map_scan_weight,
                                   map_min_scans,
                                   icp_cycle_stop,
                                   map_clip_every,
                                   quad_n_robust,
                                   pose_cov,
                                   pose_cov_sigma,
                                   pose_cov_cap,
                                   pose_cov_imu,
                                   pose_cov_dt_sigma,
                                   pose_cov_vel_sigma,
                                   imu_gyro_noise_density,
                                   imu_acc_noise_density,
                                   imu_gyro_bias_sigma,
                                   pose_cov_windows,
                                   pose_cov_window_short,
                                   pose_cov_window_long,
                                   pose_cov_drift_trans,
                                   pose_cov_drift_roll,
                                   pose_cov_drift_pitch,
                                   pose_cov_drift_yaw,
                                   pose_cov_debug,
                                   pose_cov_icp_associations,
                                   map_alignment_sector,
                                   map_alignment_sector_scale,
                                   map_update_min_translation,
                                   map_update_min_rotation,
                                   velocity_end_of_interval,
                                   velocity_filter_gain,
                                   map_update_warmup_scans)
} // namespace cio_lio::core

namespace cio_lio::ros {

core::ImuControl imu_msg_to_imu_data(const sensor_msgs::msg::Imu& imu_msg) {
  core::ImuControl imu_data;
  imu_data.time = utils::to_ns(imu_msg.header.stamp);
  imu_data.angular_velocity = utils::ros_xyz_to_eigen_vector3d(imu_msg.angular_velocity);
  imu_data.acceleration = utils::ros_xyz_to_eigen_vector3d(imu_msg.linear_acceleration);
  return imu_data;
}

BaseNode::BaseNode(const std::string& node_name, const rclcpp::NodeOptions& options) {
  node = rclcpp::Node::make_shared(node_name, options);
  imu_topic = node->declare_parameter<std::string>("imu_topic");     // required
  lidar_topic = node->declare_parameter<std::string>("lidar_topic"); // required
  base_frame = node->declare_parameter<std::string>("base_frame");   // required
  imu_frame = node->declare_parameter<std::string>("imu_frame", imu_frame);
  lidar_frame = node->declare_parameter<std::string>("lidar_frame", lidar_frame);
  odom_frame = node->declare_parameter<std::string>("odom_frame", odom_frame);
  odom_topic = node->declare_parameter<std::string>("odom_topic", odom_topic);

  // tf
  invert_odom_tf = node->declare_parameter<bool>("invert_odom_tf", invert_odom_tf);
  tf_buffer = std::make_shared<tf2_ros::Buffer>(node->get_clock());
  tf_listener = std::make_shared<tf2_ros::TransformListener>(*tf_buffer);
  tf_broadcaster = std::make_unique<tf2_ros::TransformBroadcaster>(*node);

  // publishing
  const rclcpp::QoS publisher_qos((rclcpp::SystemDefaultsQoS().keep_last(1).durability_volatile()));
  odom_publisher = node->create_publisher<nav_msgs::msg::Odometry>(odom_topic, publisher_qos);
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
  debug_initial_guess_publisher = node->create_publisher<nav_msgs::msg::Odometry>("cio_lio/debug/initial_guess", publisher_qos);
  debug_optimized_pose_publisher = node->create_publisher<nav_msgs::msg::Odometry>("cio_lio/debug/optimized_pose", publisher_qos);
  debug_accepted_pose_publisher = node->create_publisher<nav_msgs::msg::Odometry>("cio_lio/debug/accepted_pose", publisher_qos);
  debug_preprocess_time_publisher = node->create_publisher<std_msgs::msg::Float64>("cio_lio/debug/preprocess_time_ms", publisher_qos);
  debug_icp_time_publisher = node->create_publisher<std_msgs::msg::Float64>("cio_lio/debug/icp_time_ms", publisher_qos);
  debug_clip_time_publisher = node->create_publisher<std_msgs::msg::Float64>("cio_lio/debug/clip_time_ms", publisher_qos);
  debug_deskew_time_publisher = node->create_publisher<std_msgs::msg::Float64>("cio_lio/debug/deskew_time_ms", publisher_qos);
  debug_downsample_time_publisher = node->create_publisher<std_msgs::msg::Float64>("cio_lio/debug/downsample_time_ms", publisher_qos);
  debug_map_update_time_publisher = node->create_publisher<std_msgs::msg::Float64>("cio_lio/debug/map_update_time_ms", publisher_qos);
  debug_decoupled_preprocess_time_publisher = node->create_publisher<std_msgs::msg::Float64>("cio_lio/debug/decoupled_preprocess_time_ms", publisher_qos);
  debug_keypoints_count_publisher = node->create_publisher<std_msgs::msg::Float64>("cio_lio/debug/keypoints_count", publisher_qos);
  debug_filtered_frame_count_publisher = node->create_publisher<std_msgs::msg::Float64>("cio_lio/debug/filtered_frame_count", publisher_qos);
#endif

  publish_lidar_acceleration = node->declare_parameter<bool>("publish_lidar_acceleration", publish_lidar_acceleration);
  if (publish_lidar_acceleration) {
    lidar_accel_publisher =
        node->create_publisher<geometry_msgs::msg::AccelStamped>("cio_lio/lidar_acceleration", publisher_qos);
  }

  publish_deskewed_scan = node->declare_parameter<bool>("publish_deskewed_scan", publish_deskewed_scan);
  if (publish_deskewed_scan) {
    deskewed_scan_topic = node->declare_parameter<std::string>("deskewed_scan_topic", deskewed_scan_topic);
    frame_publisher = node->create_publisher<sensor_msgs::msg::PointCloud2>(deskewed_scan_topic, publisher_qos);
  }

  publish_local_map = node->declare_parameter<bool>("publish_local_map", publish_local_map);
  if (publish_local_map) {
    map_topic = node->declare_parameter<std::string>("map_topic", map_topic);
    const double publish_map_after_seconds =
        node->declare_parameter<double>("publish_map_after", core::to_seconds(publish_map_after));
    publish_map_after = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(publish_map_after_seconds));
    map_publisher = node->create_publisher<sensor_msgs::msg::PointCloud2>(map_topic, publisher_qos);
    viz_pub = node->create_publisher<cio_lio_msgs::msg::Map>("cio_lio/markers", publisher_qos);
    map_publish_thead = std::jthread([this]() { publish_map_loop(); });
  }

  // lio params
  core::LIO::Config lio_config{};
  lio_config.deskew = node->declare_parameter<bool>("deskew", lio_config.deskew);
  lio_config.max_iterations =
      static_cast<size_t>(node->declare_parameter<int>("max_iterations", static_cast<int>(lio_config.max_iterations)));
  lio_config.voxel_size = node->declare_parameter<double>("voxel_size", lio_config.voxel_size);
  lio_config.scan_voxel_size = node->declare_parameter<double>("scan_voxel_size", lio_config.scan_voxel_size);
  lio_config.max_points_per_voxel =
      static_cast<int>(node->declare_parameter<int>("max_points_per_voxel", static_cast<int>(lio_config.max_points_per_voxel)));
  lio_config.max_range = node->declare_parameter<double>("max_range", lio_config.max_range);
  lio_config.min_range = node->declare_parameter<double>("min_range", lio_config.min_range);
  lio_config.convergence_criterion =
      node->declare_parameter<double>("convergence_criterion", lio_config.convergence_criterion);
  lio_config.max_correspondence_distance_multiplier = node->declare_parameter<double>(
      "max_correspondence_distance_multiplier", lio_config.max_correspondence_distance_multiplier);
  lio_config.max_num_threads =
      static_cast<int>(node->declare_parameter<int>("max_num_threads", lio_config.max_num_threads));
  lio_config.preprocess_num_threads =
      static_cast<int>(node->declare_parameter<int>("preprocess_num_threads", lio_config.preprocess_num_threads));
  lio_config.initialization_phase =
      node->declare_parameter<bool>("initialization_phase", lio_config.initialization_phase);
  lio_config.single_cell_search = node->declare_parameter<bool>("single_cell_search", lio_config.single_cell_search);
  lio_config.max_pose_delta = node->declare_parameter<double>("max_pose_delta", lio_config.max_pose_delta);
  lio_config.deskew_time_bucket_eps =
      node->declare_parameter<double>("deskew_time_bucket_eps", lio_config.deskew_time_bucket_eps);
  lio_config.use_first_wins_reduce =
      node->declare_parameter<bool>("use_first_wins_reduce", lio_config.use_first_wins_reduce);
  lio_config.preprocess_voxel_size =
      node->declare_parameter<double>("preprocess_voxel_size", lio_config.preprocess_voxel_size);
  lio_config.icp_voxel_multiplier =
      node->declare_parameter<int>("icp_voxel_multiplier", lio_config.icp_voxel_multiplier);
  lio_config.use_decoupled_downsampling =
      node->declare_parameter<bool>("use_decoupled_downsampling", lio_config.use_decoupled_downsampling);
  lio_config.residual_sigma =
      node->declare_parameter<double>("residual_sigma", lio_config.residual_sigma);
  lio_config.quad_n_floor =
      node->declare_parameter<bool>("quad_n_floor", lio_config.quad_n_floor);
  lio_config.quad_n_cls =
      node->declare_parameter<double>("quad_n_cls", lio_config.quad_n_cls);
  lio_config.quad_n_cls_second =
      node->declare_parameter<double>("quad_n_cls_second", lio_config.quad_n_cls_second);
  lio_config.quad_n_ratio = node->declare_parameter<double>("quad_n_ratio", lio_config.quad_n_ratio);
  lio_config.map_all_points =
      node->declare_parameter<bool>("map_all_points", lio_config.map_all_points);
  lio_config.map_scan_weight =
      node->declare_parameter<bool>("map_scan_weight", lio_config.map_scan_weight);
  lio_config.map_min_scans =
      node->declare_parameter<int>("map_min_scans", lio_config.map_min_scans);
  lio_config.icp_cycle_stop =
      node->declare_parameter<bool>("icp_cycle_stop", lio_config.icp_cycle_stop);
  lio_config.map_clip_every =
      node->declare_parameter<int>("map_clip_every", lio_config.map_clip_every);
  lio_config.quad_n_robust = node->declare_parameter<double>("quad_n_robust", lio_config.quad_n_robust);
  lio_config.pose_cov = node->declare_parameter<bool>("pose_cov", lio_config.pose_cov);
  lio_config.pose_cov_sigma = node->declare_parameter<double>("pose_cov_sigma", lio_config.pose_cov_sigma);
  lio_config.pose_cov_cap = node->declare_parameter<double>("pose_cov_cap", lio_config.pose_cov_cap);
  lio_config.pose_cov_imu = node->declare_parameter<bool>("pose_cov_imu", lio_config.pose_cov_imu);
  lio_config.pose_cov_dt_sigma = node->declare_parameter<double>("pose_cov_dt_sigma", lio_config.pose_cov_dt_sigma);
  lio_config.pose_cov_vel_sigma = node->declare_parameter<double>("pose_cov_vel_sigma", lio_config.pose_cov_vel_sigma);
  lio_config.imu_gyro_noise_density = node->declare_parameter<double>("imu_gyro_noise_density", lio_config.imu_gyro_noise_density);
  lio_config.imu_acc_noise_density = node->declare_parameter<double>("imu_acc_noise_density", lio_config.imu_acc_noise_density);
  lio_config.imu_gyro_bias_sigma = node->declare_parameter<double>("imu_gyro_bias_sigma", lio_config.imu_gyro_bias_sigma);
  lio_config.pose_cov_windows = node->declare_parameter<bool>("pose_cov_windows", lio_config.pose_cov_windows);
  lio_config.pose_cov_window_short =
      node->declare_parameter<int>("pose_cov_window_short", lio_config.pose_cov_window_short);
  lio_config.pose_cov_window_long =
      node->declare_parameter<int>("pose_cov_window_long", lio_config.pose_cov_window_long);
  lio_config.pose_cov_drift_trans =
      node->declare_parameter<double>("pose_cov_drift_trans", lio_config.pose_cov_drift_trans);
  lio_config.pose_cov_drift_roll = node->declare_parameter<double>("pose_cov_drift_roll", lio_config.pose_cov_drift_roll);
  lio_config.pose_cov_drift_pitch =
      node->declare_parameter<double>("pose_cov_drift_pitch", lio_config.pose_cov_drift_pitch);
  lio_config.pose_cov_drift_yaw = node->declare_parameter<double>("pose_cov_drift_yaw", lio_config.pose_cov_drift_yaw);
  lio_config.pose_cov_debug = node->declare_parameter<bool>("pose_cov_debug", lio_config.pose_cov_debug);
  lio_config.pose_cov_icp_associations =
      node->declare_parameter<bool>("pose_cov_icp_associations", lio_config.pose_cov_icp_associations);
  lio_config.map_alignment_sector =
      node->declare_parameter<bool>("map_alignment_sector", lio_config.map_alignment_sector);
  lio_config.map_alignment_sector_scale =
      node->declare_parameter<double>("map_alignment_sector_scale", lio_config.map_alignment_sector_scale);
  lio_config.map_update_min_translation =
      node->declare_parameter<double>("map_update_min_translation", lio_config.map_update_min_translation);
  lio_config.map_update_min_rotation =
      node->declare_parameter<double>("map_update_min_rotation", lio_config.map_update_min_rotation);
  lio_config.velocity_end_of_interval =
      node->declare_parameter<bool>("velocity_end_of_interval", lio_config.velocity_end_of_interval);
  lio_config.velocity_filter_gain =
      node->declare_parameter<double>("velocity_filter_gain", lio_config.velocity_filter_gain);
  lio_config.map_update_warmup_scans =
      node->declare_parameter<int>("map_update_warmup_scans", lio_config.map_update_warmup_scans);
  m_lidar_reliable_qos = node->declare_parameter<bool>("lidar_reliable_qos", m_lidar_reliable_qos);
  init_truth_topic = node->declare_parameter<std::string>("init_truth_topic", init_truth_topic);
  if (!init_truth_topic.empty()) {
    // Attitude and velocity come from ground truth + IMU instead of a static interval.
    lio_config.initialization_phase = false;
  }
  lio = std::make_unique<core::LIO>(lio_config);

  // Lidar per-point timestamp processing params, namespaced under lidar_timestamps.*
  timestamp_proc_config.multiplier_to_seconds = node->declare_parameter<double>(
      "lidar_timestamps.multiplier_to_seconds", timestamp_proc_config.multiplier_to_seconds);
  timestamp_proc_config.force_absolute =
      node->declare_parameter<bool>("lidar_timestamps.force_absolute", timestamp_proc_config.force_absolute);
  timestamp_proc_config.force_relative =
      node->declare_parameter<bool>("lidar_timestamps.force_relative", timestamp_proc_config.force_relative);

  // manually, if, define extrinsics
  parse_cli_extrinsics();

  RCLCPP_INFO_STREAM(node->get_logger(),
                     "Subscribed to IMU: "
                         << imu_topic << (!imu_frame.empty() ? " (frame " + imu_frame + ")" : "") << " and LiDAR: "
                         << lidar_topic << (!lidar_frame.empty() ? " (frame " + lidar_frame + ")" : "")
                         << ". Max number of threads: " << lio_config.max_num_threads << ". Publishing odometry to "
                         << odom_topic << " ( " << odom_frame
                         << " ) and acceleration "
                            "estimates to cio_lio/lidar_acceleration. Deskewing is "
                         << (lio->config.deskew ? "enabled" : "disabled") << "."
                         << (publish_deskewed_scan ? (" Publishing deskewed_cloud to " + deskewed_scan_topic + ".")
                                                   : ""));

  // disk logging
  dump_results = node->declare_parameter<bool>("dump_results", dump_results);
  results_dir = node->declare_parameter<std::string>("results_dir", results_dir);
  run_name = node->declare_parameter<std::string>("run_name", run_name);
  rclcpp::on_shutdown([this]() {
    // i'll need to look into rclcpp::Context a bit more, but for now i think this callback should be called before
    // anything gets destroyed.
    if (dump_results) {
      // it is probably still a veery good idea to make dump_results_to_disk noexcept
      dump_results_to_disk(results_dir, run_name);
    }
  });

  RCLCPP_INFO(node->get_logger(), "cio LIO Node is up!");
}

void BaseNode::parse_cli_extrinsics() {
  auto parse_extrinsic = [this](const std::string& name, Sophus::SE3d& extrinsic) {
    const std::string param_name = "extrinsic_" + name + "2base_quat_xyzw_xyz";
    const std::vector<double> vec = node->declare_parameter<std::vector<double>>(param_name, std::vector<double>{});

    if (vec.size() != 7) {
      if (!vec.empty()) {
        RCLCPP_WARN_STREAM(node->get_logger(),
                           "Parameter 'extrinsic_"
                               << name << "2base_quat_xyzw_xyz' is set but has wrong size: " << vec.size()
                               << ". Expected 7 (qx, qy, qz, qw, x, y, z). check the value: "
                               << Eigen::Map<const Eigen::VectorXd>(vec.data(), vec.size()).transpose());
      }
      return false;
    }
    Eigen::Quaterniond q(vec[3], vec[0], vec[1], vec[2]); // qw, qx, qy, qz
    if (q.norm() < 1e-6) {
      throw std::runtime_error(name + " extrinsic quaternion has zero norm");
    }
    extrinsic = Sophus::SE3d(q, Eigen::Vector3d(vec[4], vec[5], vec[6]));
    RCLCPP_INFO_STREAM(node->get_logger(), "Parsed " << name << " extrinsic as: " << extrinsic.log().transpose());
    return true;
  };
  const bool imu_ok = parse_extrinsic("imu", extrinsic_imu2base);
  const bool lidar_ok = parse_extrinsic("lidar", extrinsic_lidar2base);
  extrinsics_set = imu_ok && lidar_ok;
}

bool BaseNode::ensure_frame_and_extrinsics(std::string& target_frame,
                                           const std::string& msg_frame,
                                           std::string_view kind) {
  if (target_frame.empty()) {
    if (msg_frame.empty() && !extrinsics_set) {
      throw std::runtime_error(std::string(kind) +
                               " message header has no frame id and we need it to query TF for the extrinsics. "
                               "Either specify the frame id or the extrinsic manually.");
    }
    target_frame = msg_frame;
    RCLCPP_INFO_STREAM(node->get_logger(), "Parsed the " << kind << " frame id as: " << target_frame);
  }
  return check_and_set_extrinsics();
}

bool BaseNode::check_and_set_extrinsics() {
  if (extrinsics_set) {
    return true;
  }
  const std::optional<Sophus::SE3d> imu_transform = utils::get_transform(tf_buffer, imu_frame, base_frame, 0s);
  if (!imu_transform) {
    return false;
  }
  const std::optional<Sophus::SE3d> lidar_transform = utils::get_transform(tf_buffer, lidar_frame, base_frame, 0s);
  if (!lidar_transform) {
    return false;
  }
  extrinsic_imu2base = imu_transform.value();
  extrinsic_lidar2base = lidar_transform.value();
  extrinsics_set = true;
  return true;
}

std::tuple<core::Timestamps, core::Vector3dVector>
BaseNode::process_lidar_msg(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg) const {
  const core::Nsec header_stamp = utils::to_ns(lidar_msg->header.stamp);
  if (lio->config.deskew) {
    const auto& [scan, raw_timestamps] = utils::point_cloud2_to_eigen_with_timestamps(lidar_msg);
    const core::Timestamps& timestamps = core::process_timestamps(raw_timestamps, header_stamp, timestamp_proc_config);
    return {timestamps, scan};
  }
  RCLCPP_WARN_STREAM_ONCE(node->get_logger(), "Deskewing is disabled. Populating timestamps with static header time.");
  const core::Vector3dVector scan = utils::point_cloud2_to_eigen(lidar_msg);
  return {{.min = header_stamp, .max = header_stamp, .times = core::TimestampVector(scan.size(), header_stamp)}, scan};
}

core::Vector3dVector BaseNode::register_scan_locked(const core::Vector3dVector& scan,
                                                    const core::TimestampVector& time_vector) {
  if (publish_local_map) {
    std::lock_guard lock(local_map_mutex); // map publish thread may access map simultaneously
    return lio->register_scan(extrinsic_lidar2base, scan, time_vector);
  }
  return lio->register_scan(extrinsic_lidar2base, scan, time_vector);
}

rclcpp::QoS BaseNode::lidarQos() const {
  rclcpp::QoS qos = rclcpp::SensorDataQoS().keep_last(10);
  if (m_lidar_reliable_qos) {
    qos.reliable();
  }
  return qos;
}

core::Vector3dVector BaseNode::align_and_update_locked(const core::LIO::PreprocessedFrame& pre) {
  if (publish_local_map) {
    std::lock_guard lock(local_map_mutex); // map publish thread may access map simultaneously
    return lio->align_and_update(pre);
  }
  return lio->align_and_update(pre);
}

void BaseNode::publish_lidar_outputs(const core::Vector3dVector& deskewed_frame) const {
  if (publish_deskewed_scan) {
    std_msgs::msg::Header header;
    header.frame_id = lidar_frame;
    header.stamp = utils::to_ros_time(lio->lidar_state.time);
    frame_publisher->publish(utils::eigen_to_point_cloud2(deskewed_frame, header));
  }
  publish_odometry(lio->lidar_state, odom_publisher);
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
  if (lio->last_debug_info.has_value()) {
    const auto& debug_info = lio->last_debug_info.value();
    nav_msgs::msg::Odometry initial_guess_msg;
    initial_guess_msg.header.stamp = utils::to_ros_time(debug_info.lidar_time);
    initial_guess_msg.header.frame_id = odom_frame;
    initial_guess_msg.child_frame_id = base_frame;
    initial_guess_msg.pose.pose = utils::sophus_to_pose(debug_info.initial_guess);
    debug_initial_guess_publisher->publish(initial_guess_msg);

    nav_msgs::msg::Odometry optimized_pose_msg;
    optimized_pose_msg.header.stamp = utils::to_ros_time(debug_info.lidar_time);
    optimized_pose_msg.header.frame_id = odom_frame;
    optimized_pose_msg.child_frame_id = base_frame;
    optimized_pose_msg.pose.pose = utils::sophus_to_pose(debug_info.optimized_pose);
    debug_optimized_pose_publisher->publish(optimized_pose_msg);

    nav_msgs::msg::Odometry accepted_pose_msg;
    accepted_pose_msg.header.stamp = utils::to_ros_time(debug_info.lidar_time);
    accepted_pose_msg.header.frame_id = odom_frame;
    accepted_pose_msg.child_frame_id = base_frame;
    accepted_pose_msg.pose.pose = utils::sophus_to_pose(debug_info.accepted_pose);
    debug_accepted_pose_publisher->publish(accepted_pose_msg);

    std_msgs::msg::Float64 preprocess_time_msg;
    preprocess_time_msg.data = debug_info.preprocess_time_ms;
    debug_preprocess_time_publisher->publish(preprocess_time_msg);

    std_msgs::msg::Float64 icp_time_msg;
    icp_time_msg.data = debug_info.icp_time_ms;
    debug_icp_time_publisher->publish(icp_time_msg);

    std_msgs::msg::Float64 clip_time_msg;
    clip_time_msg.data = debug_info.clip_time_ms;
    debug_clip_time_publisher->publish(clip_time_msg);

    std_msgs::msg::Float64 deskew_time_msg;
    deskew_time_msg.data = debug_info.deskew_time_ms;
    debug_deskew_time_publisher->publish(deskew_time_msg);

    std_msgs::msg::Float64 downsample_time_msg;
    downsample_time_msg.data = debug_info.downsample_time_ms;
    debug_downsample_time_publisher->publish(downsample_time_msg);

    std_msgs::msg::Float64 map_update_time_msg;
    map_update_time_msg.data = debug_info.map_update_time_ms;
    debug_map_update_time_publisher->publish(map_update_time_msg);

    std_msgs::msg::Float64 decoupled_preprocess_time_msg;
    decoupled_preprocess_time_msg.data = debug_info.decoupled_preprocess_time_ms;
    debug_decoupled_preprocess_time_publisher->publish(decoupled_preprocess_time_msg);

    std_msgs::msg::Float64 keypoints_count_msg;
    keypoints_count_msg.data = debug_info.keypoints_count;
    debug_keypoints_count_publisher->publish(keypoints_count_msg);

    std_msgs::msg::Float64 filtered_frame_count_msg;
    filtered_frame_count_msg.data = debug_info.filtered_frame_count;
    debug_filtered_frame_count_publisher->publish(filtered_frame_count_msg);
  }
#endif
  if (publish_lidar_acceleration) {
    publish_lidar_accel(lio->lidar_state);
  }
}

void BaseNode::publish_odometry(const core::State& state,
                                const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr& publisher) const {
  nav_msgs::msg::Odometry odom_msg;
  odom_msg.header.stamp = utils::to_ros_time(state.time);
  odom_msg.header.frame_id = odom_frame;
  odom_msg.child_frame_id = base_frame;
  odom_msg.pose.pose = utils::sophus_to_pose(state.pose);
  utils::eigen_vector3d_to_ros_xyz(state.velocity, odom_msg.twist.twist.linear);
  utils::eigen_vector3d_to_ros_xyz(state.angular_velocity, odom_msg.twist.twist.angular);
  // Task 65: the pose covariance (zero unless pose_cov is on) is a body-frame right perturbation [rho; phi];
  // ROS expects x y z and rotations about the fixed axes of header.frame_id: rotate both blocks by R.
  Eigen::Matrix6d rotation = Eigen::Matrix6d::Zero();
  rotation.topLeftCorner<3, 3>() = state.pose.rotationMatrix();
  rotation.bottomRightCorner<3, 3>() = state.pose.rotationMatrix();
  Eigen::Map<Eigen::Matrix<double, 6, 6, Eigen::RowMajor>>(odom_msg.pose.covariance.data()) =
      rotation * state.pose_covariance * rotation.transpose();
  publisher->publish(odom_msg);
}

void BaseNode::publish_tf(const core::State& state) const {
  geometry_msgs::msg::TransformStamped transform_msg;
  transform_msg.header.stamp = utils::to_ros_time(state.time);
  if (invert_odom_tf) {
    transform_msg.header.frame_id = base_frame;
    transform_msg.child_frame_id = odom_frame;
    transform_msg.transform = utils::sophus_to_transform(state.pose.inverse());
  } else {
    transform_msg.header.frame_id = odom_frame;
    transform_msg.child_frame_id = base_frame;
    transform_msg.transform = utils::sophus_to_transform(state.pose);
  }
  tf_broadcaster->sendTransform(transform_msg);
}

void BaseNode::publish_lidar_accel(const core::State& state) const {
  auto accel_msg = geometry_msgs::msg::AccelStamped();
  accel_msg.header.stamp = utils::to_ros_time(state.time);
  accel_msg.header.frame_id = base_frame;
  utils::eigen_vector3d_to_ros_xyz(state.linear_acceleration, accel_msg.accel.linear);
  lidar_accel_publisher->publish(accel_msg);
}

void BaseNode::publish_map_loop() {
  while (atomic_node_running) {
    std::this_thread::sleep_for(publish_map_after);
    std::unique_lock lock(local_map_mutex);
    if (lio->map.empty()) {
      RCLCPP_WARN_ONCE(node->get_logger(), "Local map publish thread: Local map is empty.");
      continue;
    }
    
    core::Vector3dVector map_points; 
    std::vector<core::visualizeInformation> covs_info;
    lio->map.pointcloud(map_points);
    lio->map.covariance_information(covs_info);
    lock.unlock(); // we don't access the local map anymore
    std_msgs::msg::Header map_header;
    map_header.stamp = node->now();
    map_header.frame_id = odom_frame;
    map_publisher->publish(utils::eigen_to_point_cloud2(map_points, map_header));
    // publish covariance ellipsoids as visualization markers
    cio_lio_msgs::msg::Map rviz_msg;
    cio_lio_msgs::msg::VoxelCovariance voxel_cov;
    rviz_msg.set__header(map_header);
    rviz_msg.voxels.reserve(covs_info.size());

    for(auto &cov : covs_info) {
      auto mean = std::get<0>(cov);
      voxel_cov.position.set__x(mean[0]);
      voxel_cov.position.set__y(mean[1]);
      voxel_cov.position.set__z(mean[2]);
      Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(voxel_cov.covariance.data()) = std::get<1>(cov);
      voxel_cov.set__point_num(std::get<2>(cov));
      rviz_msg.voxels.push_back(voxel_cov);
    }
    
    viz_pub->publish(rviz_msg);
  }
}

BaseNode::~BaseNode() { atomic_node_running = false; }

void BaseNode::dump_results_to_disk(const std::filesystem::path& results_dir, const std::string& run_name) const {
  try {
    std::filesystem::create_directories(results_dir); // no error if exists
    int index = 0;
    std::filesystem::path output_dir = results_dir / (run_name + "_" + std::to_string(index));
    while (std::filesystem::exists(output_dir)) {
      ++index;
      output_dir = results_dir / (run_name + "_" + std::to_string(index));
    }
    std::filesystem::create_directory(output_dir);
    const std::filesystem::path output_file = output_dir / (run_name + "_tum_" + std::to_string(index) + ".txt");
    // dump poses
    if (std::ofstream file(output_file); file.is_open()) {
      for (const auto& [timestamp, pose] : lio->poses_with_timestamps) {
        const Eigen::Vector3d& translation = pose.translation();
        const Eigen::Quaterniond& quaternion = pose.so3().unit_quaternion();
        file << std::fixed << std::setprecision(6) << core::to_seconds(timestamp) << " " << translation.x() << " "
             << translation.y() << " " << translation.z() << " " << quaternion.x() << " " << quaternion.y() << " "
             << quaternion.z() << " " << quaternion.w() << "\n";
      }
      std::cout << "Poses written to " << std::filesystem::absolute(output_file) << "\n";
    }
    // dump config
    const nlohmann::json json_config = {{"config", lio->config}};
    const std::filesystem::path config_file = output_dir / "config.json";
    if (std::ofstream file(config_file); file.is_open()) {
      file << json_config.dump(4);
      std::cout << "Configuration written to " << config_file << "\n";
    }
  } catch (const std::filesystem::filesystem_error& ex) {
    std::cerr << "[WARNING] Cannot write files to disk, encountered filesystem error: " << ex.what() << "\n";
  }
}

} // namespace cio_lio::ros
