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
project(cio_lio_core LANGUAGES CXX)

if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

option(CIO_LIO_CORE_BUILD_TESTS "Build cio_lio_core C++ tests" ON)
option(CIO_LIO_CORE_FETCH_CONTENT_DEPS
       "Fetch dependencies via FetchContent instead of using find_package" OFF)
option(CIO_LIO_CORE_BUILD_AMENT_PACKAGE
       "Register this build as an ament/colcon package (OFF for plain CMake consumers, e.g. the Python build)"
       ON)
option(CIO_LIO_CORE_ENABLE_DEBUG_TOPICS
       "Expose LIO::ICPDebugInfo for ICP state inspection (consumed by cio_lio_ros' debug topics)" ON)

include(cmake/dependencies.cmake)
include(cmake/compat_target_sources.cmake)

find_package(TBB REQUIRED CONFIG)

set(CIO_LIO_CORE_MAP_IS_IMPORTED FALSE)
if(TARGET cio_lio_map::map)
  set(CIO_LIO_CORE_MAP_IS_IMPORTED TRUE)
else()
  # QUIET: ament_package() always emits a minimally-valid Config.cmake even when
  # cio_lio_map skipped exporting its targets (see the FetchContent gate in
  # cio_lio_map/CMakeLists.txt) -- so cio_lio_map_FOUND alone is not a reliable signal.
  # Check for the actual imported target after the call instead.
  find_package(cio_lio_map QUIET CONFIG)
  if(TARGET cio_lio_map::map)
    set(CIO_LIO_CORE_MAP_IS_IMPORTED TRUE)
  else()
    # Either cio_lio_map isn't installed as a sibling colcon package yet, or it was built
    # with CIO_LIO_MAP_FETCH_CONTENT_DEPS=ON and therefore didn't export itself (its own
    # Eigen3/Sophus FetchContent targets aren't re-exportable). Either way, fall back to
    # pulling it in from the sibling source dir. This produces a plain (non-imported)
    # build-tree cio_lio_map target, which cannot itself be re-exported below.
    # Force its own ament packaging off: nested inside our configure, it must
    # behave as a plain CMake subproject rather than register a second package.
    set(CIO_LIO_MAP_BUILD_AMENT_PACKAGE OFF)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../cio_lio_map
                     ${CMAKE_CURRENT_BINARY_DIR}/cio_lio_map_subbuild)
  endif()
endif()

add_subdirectory(cio_lio_core)

if(CIO_LIO_CORE_BUILD_AMENT_PACKAGE)
  find_package(ament_cmake REQUIRED)

  # Only export cio_lio_core as a find_package-able CMake package when every one of
  # its PUBLIC-linked dependencies (TBB, cio_lio_map) is itself an imported target from
  # a real system install -- a raw FetchContent/sibling-subdirectory build-tree target
  # cannot be included in install(EXPORT). Mirrors the equivalent gate in
  # cio_lio_map/CMakeLists.txt.
  if(NOT CIO_LIO_CORE_FETCH_CONTENT_DEPS AND CIO_LIO_CORE_MAP_IS_IMPORTED
     AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.23")
    install(
      TARGETS cio_lio_core
      EXPORT cio_lio_coreTargets
      FILE_SET HEADERS)

    ament_export_targets(cio_lio_coreTargets HAS_LIBRARY_TARGET)
    ament_export_dependencies(cio_lio_map TBB)
  endif()

  ament_package()
endif()

if(CIO_LIO_CORE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
