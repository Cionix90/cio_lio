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

add_executable(cio_lio_core_tests)

compat_target_sources(
  cio_lio_core_tests
  PRIVATE test_process_timestamps.cpp
          test_preprocess_scan.cpp
          test_imu_integration.cpp
          test_imu_preintegration.cpp
          test_register_scan.cpp
          test_voxel_fusion.cpp
          test_voxel_map_stats.cpp
          test_rebinning_frequency.cpp
          test_multi_scan_window.cpp
          test_window_aggregate.cpp
          test_windowed_optimizer_convergence.cpp
          test_windowed_optimizer_cost.cpp
          test_windowed_optimizer_min_points.cpp
          test_windowed_optimizer_dynamic_filter.cpp
          test_windowed_lio.cpp
          test_windowed_lio_debug.cpp
          test_trace_jacobian.cpp
          test_stage_equivalence.cpp
          test_alternating_optimizer.cpp
  PUBLIC
  FILE_SET
  HEADERS
  FILES eigen_approx.hpp synthetic_clouds.hpp
  BASE_DIRS .)

target_link_libraries(cio_lio_core_tests PRIVATE cio_lio_core::core
                                                 Catch2::Catch2WithMain)

target_compile_features(cio_lio_core_tests PRIVATE cxx_std_20)

# Task 45: opt-in cross-validation of imu_preintegration.hpp against
# gtsam::PreintegratedImuMeasurements -- GTSAM is heavy to link against just for a test,
# so this defaults OFF (unlike CIO_LIO_CORE_BUILD_TESTS itself, which is ON by default).
# Never linked into the shipped cio_lio_core library, only this test executable.
option(CIO_LIO_CORE_BUILD_GTSAM_VALIDATION_TEST
       "Build the GTSAM cross-validation test cases in test_imu_preintegration.cpp (test-only GTSAM dependency)"
       OFF)
if(CIO_LIO_CORE_BUILD_GTSAM_VALIDATION_TEST)
  find_package(GTSAM 4.2 REQUIRED)
  target_compile_definitions(cio_lio_core_tests PRIVATE CIO_LIO_CORE_GTSAM_VALIDATION)
  target_link_libraries(cio_lio_core_tests PRIVATE gtsam)
endif()

catch_discover_tests(cio_lio_core_tests)
