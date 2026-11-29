// Copyright (c) 2026 Jacopo Cioni.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
// on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
// the specific language governing permissions and limitations under the License.
//
// This file is derived from RKO-LIO (https://github.com/PRBonn/rko_lio), distributed under the following
// license:
//
// MIT License
//
// Copyright (c) 2025 Meher V.R. Malladi.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "cio_lio_map/util.hpp"
#include "stl_vector_eigen.hpp"
#include <cstdint>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

namespace py = pybind11;
using namespace pybind11::literals;
using namespace cio_lio::map;

PYBIND11_MAKE_OPAQUE(std::vector<Eigen::Vector3d>);
PYBIND11_MAKE_OPAQUE(std::vector<double>);
PYBIND11_MAKE_OPAQUE(std::vector<int64_t>);

PYBIND11_MODULE(cio_lio_map_pybind, m) {
  pybind_eigen_vector_of_vector<Eigen::Vector3d>(
      m, "_Vector3dVector", "std::vector<Eigen::Vector3d>", py::py_array_to_vectors_double<Eigen::Vector3d>);
  // Global, not module_local, so that cio_lio_core_pybind can return them too (_process_timestamps returns a
  // std::vector<int64_t>). bind_vector makes a vector of a builtin type module_local unless told otherwise (Task 100).
  py::bind_vector<std::vector<double>>(m, "_VectorDouble", py::module_local(false));
  py::bind_vector<std::vector<int64_t>>(m, "_VectorInt64", py::module_local(false));

  // for introspecting IMU data
  py::class_<IntervalStats>(m, "_IntervalStats")
      .def(py::init<>())
      .def_readonly("imu_count", &IntervalStats::imu_count)
      .def_readonly("angular_velocity_sum", &IntervalStats::angular_velocity_sum)
      .def_readonly("body_acceleration_sum", &IntervalStats::body_acceleration_sum)
      .def_readonly("imu_acceleration_sum", &IntervalStats::imu_acceleration_sum)
      .def_readonly("imu_accel_mag_mean", &IntervalStats::imu_accel_mag_mean)
      .def_readonly("welford_sum_of_squares", &IntervalStats::welford_sum_of_squares);

  py::class_<ImuBias>(m, "_ImuBias")
      .def(py::init<>())
      .def_readonly("accelerometer", &ImuBias::accelerometer)
      .def_readonly("gyroscope", &ImuBias::gyroscope);
}
