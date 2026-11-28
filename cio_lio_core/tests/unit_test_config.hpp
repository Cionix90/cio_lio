// MIT License
//
// Copyright (c) 2025 Jacopo Cioni.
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
#pragma once

#include "cio_lio_core/lio.hpp"

namespace cio_lio::tests {

/** Task 92: the LIO::Config defaults became the standard configuration (T86). The unit tests were written against the
 *  earlier defaults - one 1 m resolution, no viewpoint gate, no initialization phase, no pose covariance - and set
 *  only what each of them is about on top: this is that configuration, so that each test keeps checking what it was
 *  written for. */
inline cio_lio::core::LIO::Config unitTestConfig() {
  cio_lio::core::LIO::Config config;
  config.initialization_phase = false;
  config.max_num_threads = 0;
  config.voxel_size = 1.0;
  config.preprocess_voxel_size = 1.0;
  config.icp_voxel_multiplier = 1;
  config.convergence_criterion = 1e-5;
  config.pose_cov = false;
  config.quad_n_ratio = 0.0;
  config.map_update_min_translation = 0.0;
  config.map_update_min_rotation = 0.0;
  config.pose_cov_drift_trans = 0.0;
  config.pose_cov_drift_pitch = 0.0;
  return config;
}

} // namespace cio_lio::tests
