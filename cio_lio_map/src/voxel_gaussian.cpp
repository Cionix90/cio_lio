// Copyright (c) 2026 Jacopo Cioni.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
// on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
// the specific language governing permissions and limitations under the License.

#include "cio_lio_map/voxel_gaussian.hpp"

namespace cio_lio::map {

VoxelGaussian merge_gaussians(const VoxelGaussian& a, const VoxelGaussian& b) {
  if (b.count <= 0) {
    return a;
  }
  if (a.count <= 0) {
    return b;
  }

  const double n_a = static_cast<double>(a.count);
  const double n_b = static_cast<double>(b.count);
  const double n_combined = n_a + n_b;
  const Eigen::Vector3d delta = b.mean - a.mean;

  VoxelGaussian combined;
  combined.mean = a.mean + delta * (n_b / n_combined);
  combined.covariance_sum = a.covariance_sum + b.covariance_sum + (delta * delta.transpose()) * (n_a * n_b / n_combined);
  combined.count = a.count + b.count;
  return combined;
}

} // namespace cio_lio::map
