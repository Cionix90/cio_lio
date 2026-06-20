add_library(cio_lio.core STATIC)

add_library(cio_lio::core ALIAS cio_lio.core)

compat_target_sources(
  cio_lio.core
  PRIVATE bonxai_local_map.cpp
    process_timestamps.cpp
    preprocess_scan.cpp
    voxel_down_sample.cpp
  PUBLIC
  FILE_SET
  HEADERS
  FILES ../../cio_lio/core/bonxai_local_map.hpp
    ../../rko_lio/core/preprocess_scan.hpp
    ../../rko_lio/core/process_timestamps.hpp
    ../../rko_lio/core/profiler.hpp
    ../../rko_lio/core/util.hpp
  BASE_DIRS ../..)

target_include_directories(cio_lio.core PUBLIC
    ${CMAKE_SOURCE_DIR}/Bonxai/bonxai_core/include
)

target_link_libraries(
  cio_lio.core
  PRIVATE TBB::tbb
  PUBLIC tsl::robin_map Sophus::Sophus Eigen3::Eigen)

target_compile_features(cio_lio.core PUBLIC cxx_std_20)

set_target_properties(cio_lio.core PROPERTIES POSITION_INDEPENDENT_CODE ON
                                              EXPORT_NAME core)