add_library(cio_lio_map STATIC)

add_library(cio_lio_map::map ALIAS cio_lio_map)

compat_target_sources(
  cio_lio_map
  PRIVATE bonxai_local_map.cpp
    covariance_informed_cell.cpp
    voxel_down_sample.cpp
  PUBLIC
  FILE_SET
  HEADERS
  FILES bonxai_local_map.hpp
    covariance_informed_cell.hpp
    util.hpp
    voxel_cell.hpp
    voxel_down_sample.hpp
  BASE_DIRS ..)

target_link_libraries(
  cio_lio_map
  PUBLIC bonxai_core Sophus::Sophus Eigen3::Eigen)

target_compile_features(cio_lio_map PUBLIC cxx_std_20)

set_target_properties(cio_lio_map PROPERTIES POSITION_INDEPENDENT_CODE ON
                                             EXPORT_NAME map)
