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

#pragma once
#include "cio_lio_ros/utils/truth_init.hpp"
#include <geometry_msgs/msg/pose_stamped.hpp>
#include "cio_lio_ros/base_node.hpp"
// stl
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <queue>
#include <thread>
// ros
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

namespace cio_lio::ros {

struct LidarFrame {
  core::Timestamps timestamps;
  core::Vector3dVector points;
};

class ThreadedNode : public BaseNode {
public:
  // Task 34: preprocessing (buffer drain + IMU injection + LIO::preprocess()) runs on its own persistent
  // worker thread, decoupled from odometry (ICP align + map update, LIO::align_and_update()) on a second
  // persistent worker thread -- glim-inspired cross-scan pipelining, replacing the single combined
  // registration_thread this class used to have. See cio_lio_core/lio.hpp's preprocess()/align_and_update()
  // doc comments for the concurrency contract this relies on.
  std::jthread preprocess_thread;
  std::mutex buffer_mutex;
  std::condition_variable sync_condition_variable;
  std::atomic<bool> atomic_can_process = false;
  std::atomic<bool> preprocess_busy{false};
  std::queue<core::ImuControl> imu_buffer;
  std::queue<LidarFrame> lidar_buffer;
  size_t max_lidar_buffer_size = 50;

  // Bounded (depth 1) handoff from preprocess_thread to odometry_thread: a blocking-backpressure
  // double-buffer, not a drop-on-full buffer like lidar_buffer above -- every preprocessed frame must
  // still reach align_and_update(), just possibly with odometry lagging preprocessing by up to one scan.
  std::jthread odometry_thread;
  std::mutex odometry_mutex;
  std::condition_variable odometry_condition_variable;
  std::queue<core::LIO::PreprocessedFrame> odometry_queue;
  std::atomic<bool> odometry_busy{false};
  static constexpr size_t max_odometry_queue_size = 1;

  ThreadedNode() = delete;
  ThreadedNode(const std::string& node_name, const rclcpp::NodeOptions& options);

  void imu_callback(const sensor_msgs::msg::Imu::ConstSharedPtr& imu_msg);
  void lidar_callback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg);
  void truth_callback(const geometry_msgs::msg::PoseStamped::ConstSharedPtr& pose_msg);
  // init_truth_topic start-up: scans are dropped until ground truth brackets one of them.
  bool truth_init_pending = false;
  std::vector<utils::TruthSample> truth_samples;
  std::vector<core::ImuControl> startup_imu;
  void preprocess_loop();
  void odometry_loop();

  ~ThreadedNode();
  ThreadedNode(const ThreadedNode&) = delete;
  ThreadedNode(ThreadedNode&&) = delete;
  ThreadedNode& operator=(const ThreadedNode&) = delete;
  ThreadedNode& operator=(ThreadedNode&&) = delete;
};

} // namespace cio_lio::ros
