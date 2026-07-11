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

cmake_minimum_required(VERSION 3.22.0)
project(cio_lio LANGUAGES CXX)

if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

option(CIO_LIO_BUILD_ROS "Build the ROS wrapper for CIO LIO" ON)
option(CIO_LIO_BUILD_TESTS "Build core C++ tests" ON)
option(CIO_LIO_FETCH_CONTENT_DEPS
       "Fetch dependencies via FetchContent instead of using find_package" OFF)
option(CIO_LIO_ENABLE_DEBUG_TOPICS
       "Enable ROS debug topics for ICP state inspection" ON)

include(cmake/dependencies.cmake)
include(cmake/compat_target_sources.cmake)

find_package(Eigen3 3.4 REQUIRED CONFIG)
find_package(Sophus REQUIRED CONFIG)
find_package(TBB REQUIRED CONFIG)

add_subdirectory(Bonxai/bonxai_core)
add_subdirectory(cio_lio/core)

if(NOT CIO_LIO_BUILD_ROS)
  message(STATUS "CIO_LIO_BUILD_ROS is OFF. Skipping ROS Build.")
else()
  message(STATUS "Building CIO_LIO ROS wrapper.")

  find_package(nlohmann_json REQUIRED CONFIG)

  find_package(ament_cmake REQUIRED)
  find_package(rclcpp REQUIRED CONFIG)
  find_package(std_msgs REQUIRED CONFIG)
  find_package(tf2 REQUIRED CONFIG)
  find_package(tf2_ros REQUIRED CONFIG)
  find_package(sensor_msgs REQUIRED CONFIG)
  find_package(nav_msgs REQUIRED CONFIG)
  find_package(geometry_msgs REQUIRED CONFIG)
  find_package(rosbag2_cpp REQUIRED CONFIG)
  find_package(rosbag2_storage REQUIRED CONFIG)
  find_package(rclcpp_components REQUIRED CONFIG)
  find_package(visualization_msgs REQUIRED CONFIG)
  find_package(cio_lio_msgs REQUIRED CONFIG)
 

  add_subdirectory(cio_lio/ros)

  # ament macros cannot be in a CMake subdirectory, even rclcpp
  rclcpp_components_register_node(
    cio_lio_online_node_component
    PLUGIN
    "cio_lio::ros::OnlineNode"
    EXECUTABLE
    online_node)

  rclcpp_components_register_node(
    cio_lio_online_imu_rate_node_component
    PLUGIN
    "cio_lio::ros::OnlineImuRateNode"
    EXECUTABLE
    online_imu_rate_node)

  if(NOT CIO_LIO_FETCH_CONTENT_DEPS AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.23")
    install(
      TARGETS cio_lio.core cio_lio.ros cio_lio.ros.utils bonxai_core
      EXPORT cio_lioTargets
      FILE_SET HEADERS)

    ament_export_targets(cio_lioTargets HAS_LIBRARY_TARGET)
    ament_export_dependencies(
      Eigen3
      Sophus
      tsl-robin-map
      rclcpp
      std_msgs
      tf2
      tf2_ros
      sensor_msgs
      nav_msgs
      geometry_msgs
      rosbag2_cpp
      rosbag2_storage
      visualization_msgs
      cio_lio_msgs)
  endif()

  install(TARGETS cio_lio_online_node_component cio_lio_online_imu_rate_node_component cio_lio_offline_node
          LIBRARY DESTINATION lib
          RUNTIME DESTINATION lib/${PROJECT_NAME})

  install(DIRECTORY config launch DESTINATION share/cio_lio)

  ament_package()
endif()

if(CIO_LIO_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/core)
endif()
