# MIT License
#
# Copyright (c) 2025 Jacopo Cioni.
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
project(cio_lio_ros LANGUAGES CXX)

if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

option(CIO_LIO_ROS_FETCH_CONTENT_DEPS
       "Fetch dependencies via FetchContent instead of using find_package" OFF)

include(cmake/dependencies.cmake)
include(cmake/compat_target_sources.cmake)

find_package(nlohmann_json REQUIRED CONFIG)
find_package(Eigen3 3.4 REQUIRED CONFIG)
find_package(Sophus REQUIRED CONFIG)

find_package(ament_cmake REQUIRED)

set(CIO_LIO_ROS_CORE_IS_IMPORTED FALSE)
if(TARGET cio_lio_core::core)
  set(CIO_LIO_ROS_CORE_IS_IMPORTED TRUE)
else()
  # QUIET: ament_package() always emits a minimally-valid Config.cmake even when
  # cio_lio_core skipped exporting its targets (see the FetchContent gate in
  # cio_lio_core/CMakeLists.txt) -- so finding the package is not a reliable signal.
  # Check for the actual imported target after the call instead.
  find_package(cio_lio_core QUIET CONFIG)
  if(TARGET cio_lio_core::core)
    set(CIO_LIO_ROS_CORE_IS_IMPORTED TRUE)
  else()
    # cio_lio_core was built with CIO_LIO_CORE_FETCH_CONTENT_DEPS=ON (or its own
    # cio_lio_map dependency wasn't importable) and therefore didn't export itself.
    # Fall back to pulling it in from the sibling source dir. Force its (and its own
    # cio_lio_map fallback's) ament packaging off: nested here, they must behave as
    # plain CMake subprojects rather than register a second/third package.
    set(CIO_LIO_CORE_BUILD_AMENT_PACKAGE OFF)
    set(CIO_LIO_MAP_BUILD_AMENT_PACKAGE OFF)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../cio_lio_core
                     ${CMAKE_CURRENT_BINARY_DIR}/cio_lio_core_subbuild)
  endif()
endif()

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

add_subdirectory(cio_lio_ros)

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

if(NOT CIO_LIO_ROS_FETCH_CONTENT_DEPS AND CIO_LIO_ROS_CORE_IS_IMPORTED
   AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.23")
  install(
    TARGETS cio_lio_ros cio_lio_ros_utils
    EXPORT cio_lio_rosTargets
    FILE_SET HEADERS)

  ament_export_targets(cio_lio_rosTargets HAS_LIBRARY_TARGET)
  ament_export_dependencies(
    cio_lio_core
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

install(DIRECTORY config launch DESTINATION share/cio_lio_ros)

ament_package()
