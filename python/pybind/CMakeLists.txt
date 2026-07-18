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

cmake_minimum_required(VERSION 3.28)
project(cio_lio_python LANGUAGES CXX)

# Pulls in cio_lio_core, which in turn pulls in cio_lio_map through its own
# sibling-directory fallback (see cio_lio_core/CMakeLists.txt). Do NOT also
# add_subdirectory cio_lio_map here directly: that would configure it twice
# and fail with duplicate target names.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../cio_lio_core
                 ${CMAKE_CURRENT_BINARY_DIR}/cio_lio_core_build)

set(PYBIND11_NEWPYTHON ON)
find_package(pybind11 REQUIRED CONFIG)

# cio_lio_map's structures (voxel/cell containers, IMU interval statistics) must be
# imported by cio_lio_core_pybind before any of its own bindings are used, since
# LIO's methods return/accept these opaque container types.
pybind11_add_module(cio_lio_map_pybind MODULE cio_lio_map_pybind.cpp)
target_link_libraries(cio_lio_map_pybind PRIVATE cio_lio_map::map)
target_compile_features(cio_lio_map_pybind PUBLIC cxx_std_20)
set_target_properties(cio_lio_map_pybind PROPERTIES POSITION_INDEPENDENT_CODE ON)
install(TARGETS cio_lio_map_pybind DESTINATION cio_lio)

pybind11_add_module(cio_lio_core_pybind MODULE cio_lio_core_pybind.cpp)
target_link_libraries(cio_lio_core_pybind PRIVATE cio_lio_core::core)
target_compile_features(cio_lio_core_pybind PUBLIC cxx_std_20)
set_target_properties(cio_lio_core_pybind PROPERTIES POSITION_INDEPENDENT_CODE ON)
install(TARGETS cio_lio_core_pybind DESTINATION cio_lio)

# NOTE: helipr support will be removed in the next major version release
pybind11_add_module(helipr_file_reader_pybind MODULE
                    helipr_file_reader_pybind.cpp)
target_compile_features(helipr_file_reader_pybind PUBLIC cxx_std_20)
install(TARGETS helipr_file_reader_pybind DESTINATION cio_lio/dataloaders)
