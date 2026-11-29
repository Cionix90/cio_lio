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

#pragma once
#include <Eigen/Core>

namespace cio_lio::map {

/**
 * A per-voxel Gaussian: mean and sum of squared deviations from that mean (i.e.
 * (count - 1) * sample_covariance, same accumulator convention as CovarianceInformedCell), plus the
 * point count that produced it. Not itself normalized into a covariance matrix -- callers that need
 * one divide covariance_sum by (count - 1), same as CovarianceInformedCell::compute_covariance().
 */
struct VoxelGaussian {
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  Eigen::Matrix3d covariance_sum = Eigen::Matrix3d::Zero();
  int count = 0;
};

/** Combines two Gaussian aggregates (mean, sum of squared deviations, count) into the one that
 *  would result from accumulating every point of both through a single Welford pass, via the
 *  parallel/batched combination formula (matrix generalization of Chan et al. 1979). Associative
 *  and commutative regardless of grouping order -- combining (a,b) then c gives the same result as
 *  a then (b,c), so repeated pairwise/hierarchical merging of many aggregates is always exact, not
 *  an approximation. A no-op returning the non-empty side when the other has count <= 0. */
VoxelGaussian merge_gaussians(const VoxelGaussian& a, const VoxelGaussian& b);

} // namespace cio_lio::map
