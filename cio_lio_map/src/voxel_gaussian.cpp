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
