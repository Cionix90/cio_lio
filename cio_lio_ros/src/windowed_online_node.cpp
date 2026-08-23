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

// Task 47: a new, self-contained ROS2 node driving WindowedLIO, alongside (not replacing) the
// existing cio_lio_ros nodes built on BaseNode/ThreadedNode/core::LIO. Deliberately NOT derived
// from BaseNode/ThreadedNode: that hierarchy is hard-typed to core::LIO throughout
// (register_scan_locked/align_and_update_locked/publish_lidar_outputs all take core::LIO-specific
// types), and templating it to accept either algorithm would touch working, tested code several
// other tasks depend on -- out of scope for a task whose own text is "questo task copre
// esclusivamente l'architettura core". This node instead duplicates the small amount of ROS glue
// (IMU/LiDAR subscription, message conversion, odometry+TF publishing) needed to be launchable and
// benchmarkable via the exact same pipeline as the other algorithms in this workspace, reusing
// cio_lio_ros::utils' existing conversion helpers rather than reinventing them. Deliberately
// smaller in scope than BaseNode: no local-map/debug topics, no result-dumping, no TF-based
// extrinsic lookup (CLI-supplied extrinsics only, matching how every dataset bag in this workspace
// is actually launched) -- see the implementation plan's Phase 8 for the full list of cuts.

#include "cio_lio_core/preprocess_scan.hpp" // for cio_lio::core::Vector3dVector/TimestampVector aliases
#include "cio_lio_core/process_timestamps.hpp"
#include "cio_lio_core/profiler.hpp"
#include "cio_lio_core/windowed_lio.hpp"
#include "cio_lio_ros/utils/utils.hpp"
#include <chrono>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <thread>

namespace cio_lio::ros {

namespace {
core::ImuControl imu_msg_to_imu_data(const sensor_msgs::msg::Imu& imu_msg) {
  core::ImuControl imu_data;
  imu_data.time = utils::to_ns(imu_msg.header.stamp);
  imu_data.angular_velocity = utils::ros_xyz_to_eigen_vector3d(imu_msg.angular_velocity);
  imu_data.acceleration = utils::ros_xyz_to_eigen_vector3d(imu_msg.linear_acceleration);
  return imu_data;
}

Sophus::SE3d parse_extrinsic(rclcpp::Node& node, const std::string& name) {
  const std::string param_name = "extrinsic_" + name + "2base_quat_xyzw_xyz";
  const std::vector<double> vec = node.declare_parameter<std::vector<double>>(param_name, std::vector<double>{});
  if (vec.size() != 7) {
    if (!vec.empty()) {
      RCLCPP_WARN_STREAM(node.get_logger(), "Parameter '" << param_name << "' has wrong size " << vec.size()
                                                           << " (expected 7: qx,qy,qz,qw,x,y,z) -- using identity.");
    }
    return Sophus::SE3d();
  }
  const Eigen::Quaterniond q(vec[3], vec[0], vec[1], vec[2]); // qw, qx, qy, qz
  if (q.norm() < 1e-6) {
    throw std::runtime_error(name + " extrinsic quaternion has zero norm");
  }
  return Sophus::SE3d(q, Eigen::Vector3d(vec[4], vec[5], vec[6]));
}
} // namespace

// Task 47 threading note: the windowed solve (jointly optimizing up to window_size scans) is
// materially more expensive per scan than LIO's single-scan ICP, easily slower than the LiDAR
// period -- running it inline in the LiDAR subscription callback on a single-threaded executor
// starves the IMU callback behind it. That corrupts the IMU-integrated velocity/pose used as the
// *next* scan's initial guess (finite-difference velocity computed from an increasingly stale
// state), which cascades into runaway pose divergence -- observed and root-caused directly on real
// bag data (not a bug in the fusion/solver math itself, which converges correctly in isolation,
// see cio_lio_core's test_windowed_optimizer_convergence.cpp). Mirrors the reason
// cio_lio_ros::ThreadedNode exists for LIO (Task 34): LiDAR processing needs to happen off the
// thread IMU messages are serviced on. Kept intentionally simpler than ThreadedNode here (a single
// worker thread draining a FIFO queue, not ThreadedNode's two-thread preprocess/align pipeline --
// WindowedLIO::register_scan() isn't split into separate phases the way LIO::preprocess()/
// align_and_update() are) since this node's own scope is already reduced elsewhere (Phase 8).
class WindowedOnlineNode : public rclcpp::Node {
public:
  explicit WindowedOnlineNode(const rclcpp::NodeOptions& options) : rclcpp::Node("cio_lio_windowed_online_node", options) {
    imu_topic_ = declare_parameter<std::string>("imu_topic");     // required
    lidar_topic_ = declare_parameter<std::string>("lidar_topic"); // required
    base_frame_ = declare_parameter<std::string>("base_frame");   // required
    lidar_frame_ = declare_parameter<std::string>("lidar_frame", lidar_frame_);
    odom_frame_ = declare_parameter<std::string>("odom_frame", odom_frame_);
    odom_topic_ = declare_parameter<std::string>("odom_topic", odom_topic_);
    invert_odom_tf_ = declare_parameter<bool>("invert_odom_tf", invert_odom_tf_);
    publish_window_points_ = declare_parameter<bool>("publish_window_points", publish_window_points_);
    window_points_topic_ = declare_parameter<std::string>("window_points_topic", window_points_topic_);

    extrinsic_imu2base_ = parse_extrinsic(*this, "imu");
    extrinsic_lidar2base_ = parse_extrinsic(*this, "lidar");

    timestamp_proc_config_.multiplier_to_seconds =
        declare_parameter<double>("lidar_timestamps.multiplier_to_seconds", timestamp_proc_config_.multiplier_to_seconds);
    timestamp_proc_config_.force_absolute =
        declare_parameter<bool>("lidar_timestamps.force_absolute", timestamp_proc_config_.force_absolute);
    timestamp_proc_config_.force_relative =
        declare_parameter<bool>("lidar_timestamps.force_relative", timestamp_proc_config_.force_relative);

    core::WindowedLIO::Config config{};
    config.deskew = declare_parameter<bool>("deskew", config.deskew);
    config.voxel_size = declare_parameter<double>("voxel_size", config.voxel_size);
    config.scan_voxel_size = declare_parameter<double>("scan_voxel_size", config.scan_voxel_size);
    config.max_range = declare_parameter<double>("max_range", config.max_range);
    config.min_range = declare_parameter<double>("min_range", config.min_range);
    config.use_first_wins_reduce = declare_parameter<bool>("use_first_wins_reduce", config.use_first_wins_reduce);
    config.deskew_time_bucket_eps = declare_parameter<double>("deskew_time_bucket_eps", config.deskew_time_bucket_eps);
    config.single_cell_search = declare_parameter<bool>("single_cell_search", config.single_cell_search);
    config.window_size =
        static_cast<size_t>(declare_parameter<int>("window_size", static_cast<int>(config.window_size)));
    config.max_outer_iterations = static_cast<size_t>(
        declare_parameter<int>("max_outer_iterations", static_cast<int>(config.max_outer_iterations)));
    config.max_inner_iterations_per_scan = static_cast<size_t>(
        declare_parameter<int>("max_inner_iterations_per_scan", static_cast<int>(config.max_inner_iterations_per_scan)));
    config.convergence_criterion = declare_parameter<double>("convergence_criterion", config.convergence_criterion);
    config.min_points_per_voxel =
        declare_parameter<int>("min_points_per_voxel", config.min_points_per_voxel);
    config.levenberg_marquardt_damping =
        declare_parameter<double>("levenberg_marquardt_damping", config.levenberg_marquardt_damping);
    config.max_step_norm = declare_parameter<double>("max_step_norm", config.max_step_norm);
    config.max_total_pose_delta =
        declare_parameter<double>("max_total_pose_delta", config.max_total_pose_delta);
    config.imu_translation_weight =
        declare_parameter<double>("imu_translation_weight", config.imu_translation_weight);
    config.imu_rotation_weight = declare_parameter<double>("imu_rotation_weight", config.imu_rotation_weight);
    config.estimate_initial_bias =
        declare_parameter<bool>("estimate_initial_bias", config.estimate_initial_bias);
    config.dilute_point_residual_by_count =
        declare_parameter<bool>("dilute_point_residual_by_count", config.dilute_point_residual_by_count);
    config.filter_dynamic_voxels =
        declare_parameter<bool>("filter_dynamic_voxels", config.filter_dynamic_voxels);
    config.search_map_neighbors_if_empty =
        declare_parameter<bool>("search_map_neighbors_if_empty", config.search_map_neighbors_if_empty);
    config.cost_verified_line_search =
        declare_parameter<bool>("cost_verified_line_search", config.cost_verified_line_search);
    config.use_alternating_optimizer =
        declare_parameter<bool>("use_alternating_optimizer", config.use_alternating_optimizer);
    config.alternating_min_contributors =
        declare_parameter<int>("alternating_min_contributors", config.alternating_min_contributors);
    config.alternating_min_map_points =
        declare_parameter<int>("alternating_min_map_points", config.alternating_min_map_points);
    config.alternating_damping_multiplier_step = declare_parameter<double>(
        "alternating_damping_multiplier_step", config.alternating_damping_multiplier_step);
    config.alternating_max_damping_multiplier = declare_parameter<double>(
        "alternating_max_damping_multiplier", config.alternating_max_damping_multiplier);
    lio_ = std::make_unique<core::WindowedLIO>(config);

    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    const rclcpp::QoS publisher_qos((rclcpp::SystemDefaultsQoS().keep_last(1).durability_volatile()));
    odom_publisher_ = create_publisher<nav_msgs::msg::Odometry>(odom_topic_, publisher_qos);
    // Task 52 follow-up: only created/published when actually requested (declare_parameter above),
    // same "opt-in, no cost when unused" precedent as WindowedOptimizerConfig::filter_dynamic_voxels
    // itself -- gathering every in-window scan's points every register_scan() call is not free.
    if (publish_window_points_) {
      window_points_publisher_ = create_publisher<sensor_msgs::msg::PointCloud2>(window_points_topic_, publisher_qos);
    }

    const auto qos_imu = rclcpp::SensorDataQoS().keep_last(100);
    const auto qos_lidar = rclcpp::SensorDataQoS().keep_last(10);
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        imu_topic_, qos_imu, [this](const sensor_msgs::msg::Imu::ConstSharedPtr& msg) { imu_callback(msg); });
    lidar_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        lidar_topic_, qos_lidar,
        [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg) { lidar_callback(msg); });

    RCLCPP_INFO_STREAM(get_logger(), "Subscribed to IMU: " << imu_topic_ << " and LiDAR: " << lidar_topic_
                                                            << ". Window size: " << config.window_size
                                                            << ". Publishing odometry to " << odom_topic_ << " ( "
                                                            << odom_frame_ << " ).");
    RCLCPP_INFO(get_logger(), "cio_lio windowed (multi-scan) online node is up!");

    worker_thread_ = std::jthread([this](const std::stop_token& stop_token) { lidar_worker_loop(stop_token); });
  }

  ~WindowedOnlineNode() override {
    {
      std::lock_guard<std::mutex> lock(lidar_queue_mutex_);
      worker_thread_.request_stop();
    }
    lidar_queue_cv_.notify_one();
  }

private:
  void imu_callback(const sensor_msgs::msg::Imu::ConstSharedPtr& imu_msg) {
    // Thread-safe and cheap (see WindowedLIO::add_imu_measurement()'s doc comment) -- always safe
    // to call directly from this callback, never blocked behind the worker thread's slow solve.
    lio_->add_imu_measurement(extrinsic_imu2base_, imu_msg_to_imu_data(*imu_msg));
  }

  // Fast: just enqueues the raw message and returns, keeping this executor's callback queue (and
  // therefore imu_callback's latency) unaffected by how long the worker thread's processing of
  // earlier scans is taking.
  void lidar_callback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg) {
    {
      std::lock_guard<std::mutex> lock(lidar_queue_mutex_);
      lidar_queue_.push_back(lidar_msg);
    }
    lidar_queue_cv_.notify_one();
  }

  // Drains lidar_queue_ in FIFO (arrival) order, one at a time -- WindowedLIO::register_scan() is
  // documented as unsafe to call concurrently with itself, so a single worker thread (not a pool)
  // is required here regardless of how many CPU cores are available.
  void lidar_worker_loop(const std::stop_token& stop_token) {
    while (!stop_token.stop_requested()) {
      sensor_msgs::msg::PointCloud2::ConstSharedPtr lidar_msg;
      {
        std::unique_lock<std::mutex> lock(lidar_queue_mutex_);
        lidar_queue_cv_.wait(lock, [this, &stop_token] { return !lidar_queue_.empty() || stop_token.stop_requested(); });
        if (stop_token.stop_requested() && lidar_queue_.empty()) {
          return;
        }
        lidar_msg = lidar_queue_.front();
        lidar_queue_.pop_front();
      }
      process_lidar_scan(lidar_msg);
    }
  }

  void process_lidar_scan(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg) {
    const core::Nsec header_stamp = utils::to_ns(lidar_msg->header.stamp);
    core::Vector3dVector scan;
    core::TimestampVector timestamps;
    if (lio_->config.deskew) {
      const auto& [points, raw_timestamps] = utils::point_cloud2_to_eigen_with_timestamps(lidar_msg);
      const core::Timestamps& processed = core::process_timestamps(raw_timestamps, header_stamp, timestamp_proc_config_);
      scan = points;
      timestamps = processed.times;
    } else {
      scan = utils::point_cloud2_to_eigen(lidar_msg);
      timestamps = core::TimestampVector(scan.size(), header_stamp);
    }

    // extrinsic_lidar2base_-transform the raw scan up front (WindowedLIO::register_scan(), unlike
    // LIO's, doesn't take a separate extrinsic argument -- see windowed_lio.hpp's reduced scope).
    core::Vector3dVector base_frame_scan(scan.size());
    std::transform(scan.cbegin(), scan.cend(), base_frame_scan.begin(),
                   [this](const Eigen::Vector3d& p) { return extrinsic_lidar2base_ * p; });

    // TEMP DEBUG (Task 48, Phase 4): per-scan wall-clock cost tagged with the scan's own DATA
    // timestamp (not wall-clock arrival time), so it can be aligned against evo_rpe's
    // --plot_x_dimension seconds time axis for the same bag -- remove once root-caused.
    const auto wall_start = std::chrono::steady_clock::now();
    try {
      SCOPED_PROFILER("WindowedLIO::register_scan");
      lio_->register_scan(base_frame_scan, timestamps);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_STREAM(get_logger(), "register_scan failed: " << e.what());
      return;
    }
    const double wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_start).count();
    const size_t rebins_this_scan = lio_->window.debug_cumulative_rebins;
    lio_->window.debug_cumulative_rebins = 0;
    std::cerr << "[DBG-WALL] header_stamp_s=" << (header_stamp.count() / 1e9) << " wall_ms=" << wall_ms
              << " rebins=" << rebins_this_scan << "\n";

    // TEMP DEBUG (Task 50 follow-up investigation): every in-window scan's pose, tagged with its
    // stable debug_scan_id (constant for that scan's residency) and its current age (0 == most
    // recently pushed) -- lets an offline pass reconstruct how a SPECIFIC scan's pose estimate
    // evolves from entry to eviction, to distinguish "the optimizer's own estimate is unstable"
    // from "execution/real-time pressure is corrupting an otherwise-stable estimate". Remove once
    // root-caused.
    {
      const auto& scans = lio_->window.scans();
      const size_t n = scans.size();
      for (size_t i = 0; i < n; ++i) {
        const size_t age = n - 1 - i;
        const auto& t = scans[i].pose.translation();
        const double rot_angle = scans[i].pose.so3().log().norm();
        std::cerr << "[DBG-POSE] header_stamp_s=" << (header_stamp.count() / 1e9)
                  << " scan_id=" << scans[i].debug_scan_id << " age=" << age << " x=" << t.x() << " y=" << t.y()
                  << " z=" << t.z() << " rot_angle=" << rot_angle << "\n";
      }
    }

    publish_odometry(lio_->lidar_state);
    publish_tf(lio_->lidar_state);
    if (publish_window_points_) {
      publish_window_points(lio_->lidar_state);
    }
  }

  void publish_odometry(const cio_lio::map::State& state) const {
    nav_msgs::msg::Odometry odom_msg;
    odom_msg.header.stamp = utils::to_ros_time(state.time);
    odom_msg.header.frame_id = odom_frame_;
    odom_msg.child_frame_id = base_frame_;
    odom_msg.pose.pose = utils::sophus_to_pose(state.pose);
    utils::eigen_vector3d_to_ros_xyz(state.velocity, odom_msg.twist.twist.linear);
    utils::eigen_vector3d_to_ros_xyz(state.angular_velocity, odom_msg.twist.twist.angular);
    odom_publisher_->publish(odom_msg);
  }

  // Task 52 follow-up (user-requested, 2026-08-22; TEMPORARILY repurposed 2026-08-23 -- see below):
  // publishes every point currently held by every in-window scan, in world/odom frame, as one
  // PointCloud2 -- lets an external viewer (e.g. rviz2, color-transformed by "Intensity") directly
  // see per-voxel state at each register_scan() call. Points are rendered at each scan's CURRENT
  // best pose (scan.pose), not the possibly-stale binned_pose the intensity lookup itself is keyed
  // against (scan.points[i].world_coord) -- same minor, accepted mismatch window that already
  // exists between a point's world_coord and its true current position between rebins (see
  // solve_window()'s own per-iteration re-transform).
  //
  // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): intensity currently encodes
  // MultiScanWindow::voxel_cost_intensity() (the [DBG-COSTDELTA] cost-trend snapshot from the last
  // solve_window() call) INSTEAD of is_voxel_dynamic() -- 1.0 = that voxel's total residual cost
  // DECREASED (the optimizer improved its fit) last call, 0.0 = INCREASED, 0.5 (neutral) = unchanged
  // or not touched. This temporarily overrides the Task 52 dynamic/static visualization -- revert to
  // `is_voxel_dynamic(pt.world_coord) ? 1.0F : 0.0F` once this investigation is done.
  void publish_window_points(const cio_lio::map::State& state) const {
    std::vector<Eigen::Vector3d> points;
    std::vector<float> intensities;
    const auto& scans = lio_->window.scans();
    for (const auto& scan : scans) {
      points.reserve(points.size() + scan.points.size());
      intensities.reserve(intensities.size() + scan.points.size());
      for (const auto& pt : scan.points) {
        points.push_back(scan.pose * pt.local);
        intensities.push_back(lio_->window.voxel_cost_intensity(pt.world_coord));
      }
    }
    std_msgs::msg::Header header;
    header.stamp = utils::to_ros_time(state.time);
    header.frame_id = odom_frame_;
    const auto msg = utils::eigen_to_point_cloud2_with_intensity(points, intensities, header);
    window_points_publisher_->publish(*msg);
  }

  void publish_tf(const cio_lio::map::State& state) const {
    geometry_msgs::msg::TransformStamped transform_msg;
    transform_msg.header.stamp = utils::to_ros_time(state.time);
    if (invert_odom_tf_) {
      transform_msg.header.frame_id = base_frame_;
      transform_msg.child_frame_id = odom_frame_;
      transform_msg.transform = utils::sophus_to_transform(state.pose.inverse());
    } else {
      transform_msg.header.frame_id = odom_frame_;
      transform_msg.child_frame_id = base_frame_;
      transform_msg.transform = utils::sophus_to_transform(state.pose);
    }
    tf_broadcaster_->sendTransform(transform_msg);
  }

  std::string imu_topic_;
  std::string lidar_topic_;
  std::string base_frame_;
  std::string lidar_frame_;
  std::string odom_frame_ = "odom";
  std::string odom_topic_ = "cio_lio_windowed/odom";
  bool invert_odom_tf_ = false;
  bool publish_window_points_ = false;
  std::string window_points_topic_ = "cio_lio_windowed/window_points";

  Sophus::SE3d extrinsic_imu2base_;
  Sophus::SE3d extrinsic_lidar2base_;
  core::TimestampProcessingConfig timestamp_proc_config_;

  std::unique_ptr<core::WindowedLIO> lio_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr window_points_publisher_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;

  std::mutex lidar_queue_mutex_;
  std::condition_variable lidar_queue_cv_;
  std::deque<sensor_msgs::msg::PointCloud2::ConstSharedPtr> lidar_queue_;
  std::jthread worker_thread_;
};

} // namespace cio_lio::ros

#include <rclcpp_components/register_node_macro.hpp>
RCLCPP_COMPONENTS_REGISTER_NODE(cio_lio::ros::WindowedOnlineNode)
