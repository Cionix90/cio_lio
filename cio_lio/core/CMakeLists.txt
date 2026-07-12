add_library(cio_lio.core STATIC)

add_library(cio_lio::core ALIAS cio_lio.core)

compat_target_sources(
  cio_lio.core
  PRIVATE bonxai_local_map.cpp
    process_timestamps.cpp
    preprocess_scan.cpp
    voxel_down_sample.cpp
    lio.cpp
    covariance_informed_cell.cpp
  PUBLIC
  FILE_SET
  HEADERS
  FILES ../../cio_lio/core/bonxai_local_map.hpp
    ../../cio_lio/core/lio.hpp
    ../../cio_lio/core/preprocess_scan.hpp
    ../../cio_lio/core/process_timestamps.hpp
    ../../cio_lio/core/profiler.hpp
    ../../cio_lio/core/util.hpp
    ../../cio_lio/core/voxel_cell.hpp
    ../../cio_lio/core/covariance_informed_cell.hpp
  BASE_DIRS ../..)


target_link_libraries(
  cio_lio.core
  PRIVATE TBB::tbb
  PUBLIC bonxai_core Sophus::Sophus Eigen3::Eigen)

if(CIO_LIO_ENABLE_DEBUG_TOPICS)
  target_compile_definitions(cio_lio.core PUBLIC CIO_LIO_ENABLE_DEBUG_TOPICS=1)
endif()

target_compile_features(cio_lio.core PUBLIC cxx_std_20)

set_target_properties(cio_lio.core PROPERTIES POSITION_INDEPENDENT_CODE ON
                                              EXPORT_NAME core)