add_library(cio_lio_core STATIC)

add_library(cio_lio_core::core ALIAS cio_lio_core)

compat_target_sources(
  cio_lio_core
  PRIVATE lio.cpp
    preprocess_scan.cpp
    process_timestamps.cpp
  PUBLIC
  FILE_SET
  HEADERS
  FILES lio.hpp
    preprocess_scan.hpp
    process_timestamps.hpp
    profiler.hpp
  BASE_DIRS ..)

target_link_libraries(
  cio_lio_core
  PRIVATE TBB::tbb
  PUBLIC cio_lio_map::map)

if(CIO_LIO_CORE_ENABLE_DEBUG_TOPICS)
  target_compile_definitions(cio_lio_core PUBLIC CIO_LIO_ENABLE_DEBUG_TOPICS=1)
endif()

target_compile_features(cio_lio_core PUBLIC cxx_std_20)

set_target_properties(cio_lio_core PROPERTIES POSITION_INDEPENDENT_CODE ON
                                              EXPORT_NAME core)
