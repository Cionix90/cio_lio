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

#include "cio_lio_core/cloud_deskewing.hpp"

#include <algorithm>

namespace cio_lio::core {

Sophus::SE3d interpolate(const DenseTrajectoryBuffer& traj, double t) {
  const auto& times = traj.times();
  const auto& poses = traj.poses();

  const auto it = std::upper_bound(times.begin(), times.end(), t);
  if (it == times.begin()) {
    return poses.front();
  }
  if (it == times.end()) {
    return poses.back();
  }

  const size_t idx1 = static_cast<size_t>(it - times.begin());
  const size_t idx0 = idx1 - 1;

  const double t0 = times[idx0];
  const double t1 = times[idx1];
  const double alpha = std::clamp((t - t0) / (t1 - t0), 0.0, 1.0);

  const Eigen::Vector3d p = (1.0 - alpha) * poses[idx0].translation() + alpha * poses[idx1].translation();
  const Eigen::Quaterniond q = Eigen::Quaterniond(poses[idx0].so3().unit_quaternion())
                                    .slerp(alpha, Eigen::Quaterniond(poses[idx1].so3().unit_quaternion()));
  return Sophus::SE3d(Sophus::SO3d(q), p);
}

} // namespace cio_lio::core
