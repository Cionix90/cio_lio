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
#include "cio_lio_map/voxel_gaussian.hpp"
#include <Eigen/Core>

namespace cio_lio::core {

/** Task 50: the algebraic inverse of cio_lio::map::merge_gaussians() -- given the fusion of all
 *  sources (fused_all) and one particular source (excluded), recovers the fusion of every *other*
 *  source, without re-fusing from scratch. Returns an empty (count == 0) aggregate if excluded was
 *  the only contributor to fused_all (n_a <= 0 -- no correction possible, caller must skip this
 *  voxel). */
cio_lio::map::VoxelGaussian leave_one_out(const cio_lio::map::VoxelGaussian& fused_all,
                                          const cio_lio::map::VoxelGaussian& excluded);

/** Normalizes a Gaussian's raw covariance_sum into an information (inverse-covariance) matrix, for
 *  weighting a residual against it -- same convention (variance floor, minimum-points fallback to
 *  identity) as CovarianceInformedCell::compute_covariance()/update_information(), so a residual
 *  built from this is weighted consistently with how the existing point-to-cell ICP weights its own
 *  residuals. */
Eigen::Matrix3d information_from_gaussian(const cio_lio::map::VoxelGaussian& gaussian);

} // namespace cio_lio::core
