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
#include "cio_lio_map/voxel_gaussian.hpp"
#include <Eigen/Core>

namespace cio_lio::core {

/** Task 50: the algebraic inverse of cio_lio::map::merge_gaussians() -- given the fusion of all
 *  sources (fused_all) and one particular source (excluded), recovers the fusion of every *other*
 *  source, without re-fusing from scratch. Since Task 50, this is used ONLY for maintenance
 *  (correctly relocating one point's degenerate-Gaussian contribution in
 *  MultiScanWindow::window_aggregate_ when it's re-binned to a new voxel or its scan is evicted --
 *  see MultiScanWindow::remove_scan_points_from_aggregate()), never to build an optimization-level
 *  residual target: the windowed optimizer's residual is self-inclusive (Option A, see
 *  windowed_optimizer.hpp's ResidualTerm doc comment), matching the DMSA-SLAM reference design.
 *  Returns an empty (count == 0) aggregate if excluded was the only contributor to fused_all
 *  (n_a <= 0 -- no correction possible, caller must skip this voxel). */
cio_lio::map::VoxelGaussian leave_one_out(const cio_lio::map::VoxelGaussian& fused_all,
                                          const cio_lio::map::VoxelGaussian& excluded);

/** Normalizes a Gaussian's raw covariance_sum into an information (inverse-covariance) matrix, for
 *  weighting a residual against it -- same convention (variance floor, minimum-points fallback to
 *  identity) as CovarianceInformedCell::compute_covariance()/update_information(), so a windowed-
 *  optimizer residual is weighted consistently with how the existing point-to-cell ICP weights its
 *  own residuals. */
Eigen::Matrix3d information_from_gaussian(const cio_lio::map::VoxelGaussian& gaussian);

/** Task 53 (two-stage alternating window/map optimizer): the FORWARD (source-side), un-floored,
 *  un-inverted sample covariance -- covariance_sum / (count - 1), or Zero() below 2 points (a
 *  single-point "Gaussian" has no meaningful spread, and the trace-term residual that consumes
 *  this should degrade gracefully to zero there, not to some artificial floor). Deliberately
 *  DISTINCT from information_from_gaussian(): that function's kMinVariance floor and
 *  identity-fallback exist only to keep a matrix INVERSION well-posed for a residual's weighting
 *  term -- applying the same floor/fallback here, where the result is used as a forward covariance
 *  (never inverted), would be semantically wrong (e.g. it would make a single-point voxel's local
 *  spread look identity-shaped instead of zero). Used by the Stage A/B trace-term residual
 *  (stage_a_alignment.hpp/stage_b_alignment.hpp) for each contributing scan's/the window's own
 *  local covariance, transformed into world frame. */
Eigen::Matrix3d normalized_covariance(const cio_lio::map::VoxelGaussian& gaussian);

} // namespace cio_lio::core
