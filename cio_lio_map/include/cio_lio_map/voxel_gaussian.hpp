/*
 * MIT License
 *
 * Copyright (c) 2025 Jacopo Cioni.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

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
 *  an approximation. A no-op returning the non-empty side when the other has count <= 0.
 *  CovarianceInformedCell::merge_aggregate() delegates to this rather than duplicating the formula. */
VoxelGaussian merge_gaussians(const VoxelGaussian& a, const VoxelGaussian& b);

} // namespace cio_lio::map
