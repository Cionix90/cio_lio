// Copyright (c) 2026 Jacopo Cioni.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
// on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
// the specific language governing permissions and limitations under the License.
//
// This file is derived from RKO-LIO (https://github.com/PRBonn/rko_lio), distributed under the following
// license:
//
// MIT License
//
// Copyright (c) 2025 Meher V.R. Malladi.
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

#include "cio_lio_ros/threaded_node.hpp"
#include "cio_lio_core/profiler.hpp"

namespace cio_lio::ros {
class OnlineNode : public ThreadedNode {
public:
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr truth_sub;
  cio_lio::core::Timer timer;

  OnlineNode(const OnlineNode&) = delete;
  OnlineNode(OnlineNode&&) = delete;
  OnlineNode& operator=(const OnlineNode&) = delete;
  OnlineNode& operator=(OnlineNode&&) = delete;

  explicit OnlineNode(const rclcpp::NodeOptions& options)
      : ThreadedNode("cio_lio_online_node", options), timer("CIO LIO Online Node") {
    checkParameterOverrides();
    const auto qos_imu = rclcpp::SensorDataQoS().keep_last(100);
    const auto qos_lidar = lidarQos();

    imu_sub = node->create_subscription<sensor_msgs::msg::Imu>(
        imu_topic, qos_imu, [this](const sensor_msgs::msg::Imu::ConstSharedPtr& imu_msg) { imu_callback(imu_msg); });

    lidar_sub = node->create_subscription<sensor_msgs::msg::PointCloud2>(
        lidar_topic, qos_lidar,
        [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg) { lidar_callback(lidar_msg); });
    if (!init_truth_topic.empty()) {
      truth_sub = node->create_subscription<geometry_msgs::msg::PoseStamped>(
          init_truth_topic, rclcpp::QoS(100),
          [this](const geometry_msgs::msg::PoseStamped::ConstSharedPtr& msg) { truth_callback(msg); });
    }
  }

  rclcpp::node_interfaces::NodeBaseInterface::SharedPtr get_node_base_interface() {
    return node->get_node_base_interface();
  }
};
} // namespace cio_lio::ros

#include <rclcpp_components/register_node_macro.hpp>
RCLCPP_COMPONENTS_REGISTER_NODE(cio_lio::ros::OnlineNode)
