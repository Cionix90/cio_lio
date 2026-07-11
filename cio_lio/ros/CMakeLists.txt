# MIT License
#
# Copyright (c) 2025 Meher V.R. Malladi.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# library: cio_lio::ros::utils
add_subdirectory(utils)

# library: cio_lio::ros
add_library(cio_lio.ros STATIC)
add_library(cio_lio::ros ALIAS cio_lio.ros)

compat_target_sources(
  cio_lio.ros
  PRIVATE base_node.cpp threaded_node.cpp
  PUBLIC
  FILE_SET
  HEADERS
  FILES ../../cio_lio/ros/base_node.hpp ../../cio_lio/ros/threaded_node.hpp
  BASE_DIRS ../..)

if(CIO_LIO_ENABLE_DEBUG_TOPICS)
  target_compile_definitions(cio_lio.ros PUBLIC CIO_LIO_ENABLE_DEBUG_TOPICS=1)
endif()

target_link_libraries(
  cio_lio.ros
  PRIVATE nlohmann_json::nlohmann_json
  PUBLIC cio_lio::ros::utils
         # ros deps
         ${geometry_msgs_TARGETS}
         ${nav_msgs_TARGETS}
         ${sensor_msgs_TARGETS}
         ${std_msgs_TARGETS}
         ${visualization_msgs_TARGETS}
         ${cio_lio_msgs_TARGETS}
         rclcpp::rclcpp
         sensor_msgs::sensor_msgs_library
         tf2::tf2
         tf2_ros::static_transform_broadcaster_node
         tf2_ros::tf2_ros
         # ros deps end
         cio_lio::core
         Sophus::Sophus
         Eigen3::Eigen
         )

set_target_properties(cio_lio.ros PROPERTIES POSITION_INDEPENDENT_CODE ON
                                              EXPORT_NAME ros)

# executable: offline_node
add_executable(cio_lio_offline_node offline_node.cpp)
target_link_libraries(cio_lio_offline_node PRIVATE cio_lio::ros)
set_target_properties(cio_lio_offline_node PROPERTIES POSITION_INDEPENDENT_CODE ON)

# component: online_node_component
add_library(cio_lio_online_node_component SHARED online_node.cpp)
target_link_libraries(
  cio_lio_online_node_component
  PRIVATE cio_lio::ros
          # ros deps
          rclcpp_components::component rclcpp_components::component_manager)

# component: online_imu_rate_node_component
add_library(cio_lio_online_imu_rate_node_component SHARED online_imu_rate_node.cpp)
target_link_libraries(
  cio_lio_online_imu_rate_node_component
  PRIVATE cio_lio::ros
          # ros deps
          rclcpp_components::component rclcpp_components::component_manager)
