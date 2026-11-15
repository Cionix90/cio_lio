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

#include "cio_lio_ros/threaded_node.hpp"
#include "cio_lio_core/process_timestamps.hpp"
#include "cio_lio_core/profiler.hpp"
#include "cio_lio_ros/utils/utils.hpp"
// other
#include <stdexcept>

namespace {
using namespace std::literals;
} // namespace

namespace cio_lio::ros {

ThreadedNode::ThreadedNode(const std::string& node_name, const rclcpp::NodeOptions& options) : BaseNode(node_name, options) {
  max_lidar_buffer_size = static_cast<size_t>(node->declare_parameter<int>(
      "async.max_lidar_buffer_size", static_cast<int>(max_lidar_buffer_size)));
  truth_init_pending = !init_truth_topic.empty();
  preprocess_thread = std::jthread([this]() { preprocess_loop(); });
  odometry_thread = std::jthread([this]() { odometry_loop(); });
}

void ThreadedNode::imu_callback(const sensor_msgs::msg::Imu::ConstSharedPtr& imu_msg) {
  if (!ensure_frame_and_extrinsics(imu_frame, imu_msg->header.frame_id, "IMU")) {
    return;
  }
  if (truth_init_pending) {
    startup_imu.push_back(imu_msg_to_imu_data(*imu_msg));
  }
  {
    std::lock_guard lock(buffer_mutex);
    imu_buffer.emplace(imu_msg_to_imu_data(*imu_msg));
    atomic_can_process = !lidar_buffer.empty() && imu_buffer.back().time > lidar_buffer.front().timestamps.max;
  }
  if (atomic_can_process) {
    sync_condition_variable.notify_one();
  }
}

void ThreadedNode::lidar_callback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg) {
  if (!ensure_frame_and_extrinsics(lidar_frame, lidar_msg->header.frame_id, "LiDAR")) {
    return;
  }
  {
    std::lock_guard lock(buffer_mutex);
    if (lidar_buffer.size() >= max_lidar_buffer_size) {
      RCLCPP_WARN_STREAM(node->get_logger(), "Registration lidar buffer limit reached. Dropping frame.");
      sync_condition_variable.notify_one();
      return;
    }
  }
  try {
    const auto [timestamps, scan] = process_lidar_msg(lidar_msg);
    if (truth_init_pending) {
      const auto init = utils::truthInitAt(truth_samples, startup_imu, core::to_seconds(timestamps.max));
      if (!init) {
        return;
      }
      lio->setInitialState(init->attitude, init->velocity_body);
      truth_init_pending = false;
      startup_imu.clear();
      RCLCPP_INFO_STREAM(node->get_logger(), "Start-up from ground truth, body velocity "
                                                 << init->velocity_body.transpose());
    }
    {
      std::lock_guard lock(buffer_mutex);
      lidar_buffer.emplace(timestamps, scan);
      atomic_can_process = !imu_buffer.empty() && imu_buffer.back().time > lidar_buffer.front().timestamps.max;
    }
    if (atomic_can_process) {
      sync_condition_variable.notify_one();
    }
  } catch (const std::invalid_argument& ex) {
    RCLCPP_ERROR_STREAM(node->get_logger(), "Encountered error, dropping frame: Error. " << ex.what());
  }
}

void ThreadedNode::preprocess_loop() {
  while (rclcpp::ok() && atomic_node_running) {
    SCOPED_PROFILER("ROS Preprocess Loop");
    std::unique_lock buffer_lock(buffer_mutex);
    sync_condition_variable.wait(buffer_lock, [this]() { return !atomic_node_running || atomic_can_process; });
    if (!atomic_node_running) {
      // node could have been killed after waiting on the cv
      break;
    }
    LidarFrame frame = std::move(lidar_buffer.front());
    lidar_buffer.pop();
    preprocess_busy = true;
    const auto& [timestamps, scan] = frame;
    const auto& [start_stamp, end_stamp, time_vector] = timestamps;
    for (; !imu_buffer.empty() && imu_buffer.front().time < end_stamp; imu_buffer.pop()) {
      const core::ImuControl& imu_data = imu_buffer.front();
      lio->add_imu_measurement(extrinsic_imu2base, imu_data);
    }
    // check if there are more messages buffered already
    atomic_can_process =
        !imu_buffer.empty() && !lidar_buffer.empty() && imu_buffer.back().time > lidar_buffer.front().timestamps.max;
    buffer_lock.unlock(); // we dont touch the buffers anymore

    try {
      // Task 34: only the (relatively cheap) clip/downsample/deskew work happens here -- ICP align and map
      // update now run on odometry_thread, decoupled via odometry_queue, so this thread can already start
      // preprocessing the next scan while odometry_thread is still finishing this one.
      core::LIO::PreprocessedFrame pre = lio->preprocess(scan, time_vector);

      std::unique_lock odometry_lock(odometry_mutex);
      odometry_condition_variable.wait(
          odometry_lock, [this]() { return !atomic_node_running || odometry_queue.size() < max_odometry_queue_size; });
      if (!atomic_node_running) {
        preprocess_busy = false;
        break;
      }
      odometry_queue.push(std::move(pre));
      odometry_lock.unlock();
      odometry_condition_variable.notify_one();
    } catch (const std::invalid_argument& ex) {
      RCLCPP_ERROR_STREAM(node->get_logger(), "Encountered error, dropping frame. Error: " << ex.what());
    }
    preprocess_busy = false;
  }
  atomic_node_running = false;
  odometry_condition_variable.notify_all();
}

void ThreadedNode::odometry_loop() {
  while (rclcpp::ok() && atomic_node_running) {
    SCOPED_PROFILER("ROS Odometry Loop");
    std::unique_lock odometry_lock(odometry_mutex);
    odometry_condition_variable.wait(odometry_lock, [this]() { return !atomic_node_running || !odometry_queue.empty(); });
    if (!atomic_node_running) {
      // node could have been killed after waiting on the cv
      break;
    }
    core::LIO::PreprocessedFrame pre = std::move(odometry_queue.front());
    odometry_queue.pop();
    odometry_busy = true;
    odometry_lock.unlock(); // we dont touch the queue anymore
    odometry_condition_variable.notify_one(); // wake a preprocess_thread blocked on queue space

    try {
      const core::Vector3dVector deskewed_frame = align_and_update_locked(pre);
      if (!deskewed_frame.empty()) {
        // TODO: first frame is skipped and an empty frame is returned. improve how we handle this
        publish_lidar_outputs(deskewed_frame);
        publish_tf(lio->lidar_state);
      }
    } catch (const std::invalid_argument& ex) {
      RCLCPP_ERROR_STREAM(node->get_logger(), "Encountered error in align_and_update, dropping frame. Error: " << ex.what());
    }
    odometry_busy = false;
  }
  atomic_node_running = false;
}

ThreadedNode::~ThreadedNode() {
  atomic_node_running = false;
  sync_condition_variable.notify_all();
  odometry_condition_variable.notify_all();
}

} // namespace cio_lio::ros
namespace cio_lio::ros {
void ThreadedNode::truth_callback(const geometry_msgs::msg::PoseStamped::ConstSharedPtr& pose_msg) {
  if (!truth_init_pending) {
    return;
  }
  const auto& p = pose_msg->pose.position;
  const auto& q = pose_msg->pose.orientation;
  truth_samples.push_back({pose_msg->header.stamp.sec + pose_msg->header.stamp.nanosec * 1e-9,
                           Sophus::SE3d(Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized(),
                                        Eigen::Vector3d(p.x, p.y, p.z))});
}
} // namespace cio_lio::ros
