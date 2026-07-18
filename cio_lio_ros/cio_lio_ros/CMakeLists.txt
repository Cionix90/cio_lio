# library: cio_lio_ros::utils
add_subdirectory(utils)

# library: cio_lio_ros::ros
add_library(cio_lio_ros STATIC)
add_library(cio_lio_ros::ros ALIAS cio_lio_ros)

compat_target_sources(
  cio_lio_ros
  PRIVATE base_node.cpp threaded_node.cpp
  PUBLIC
  FILE_SET
  HEADERS
  FILES base_node.hpp threaded_node.hpp
  BASE_DIRS ..)

# CIO_LIO_ENABLE_DEBUG_TOPICS is inherited transitively as a PUBLIC compile
# definition from cio_lio_core::core, which owns that option.

target_link_libraries(
  cio_lio_ros
  PRIVATE nlohmann_json::nlohmann_json
  PUBLIC cio_lio_ros::utils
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
         cio_lio_core::core
         Sophus::Sophus
         Eigen3::Eigen
         )

set_target_properties(cio_lio_ros PROPERTIES POSITION_INDEPENDENT_CODE ON
                                             EXPORT_NAME ros)

# executable: offline_node
add_executable(cio_lio_offline_node offline_node.cpp)
target_link_libraries(cio_lio_offline_node PRIVATE cio_lio_ros::ros)
set_target_properties(cio_lio_offline_node PROPERTIES POSITION_INDEPENDENT_CODE ON)

# component: online_node_component
add_library(cio_lio_online_node_component SHARED online_node.cpp)
target_link_libraries(
  cio_lio_online_node_component
  PRIVATE cio_lio_ros::ros
          # ros deps
          rclcpp_components::component rclcpp_components::component_manager)

# component: online_imu_rate_node_component
add_library(cio_lio_online_imu_rate_node_component SHARED online_imu_rate_node.cpp)
target_link_libraries(
  cio_lio_online_imu_rate_node_component
  PRIVATE cio_lio_ros::ros
          # ros deps
          rclcpp_components::component rclcpp_components::component_manager)
