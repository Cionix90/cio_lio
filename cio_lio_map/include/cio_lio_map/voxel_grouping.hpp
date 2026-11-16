/*
 * MIT License
 *
 * Copyright (c) 2026 Jacopo Cioni.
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
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cio_lio::map {

/** Indices of items grouped by integer voxel coordinate (Task 58): groups in lexicographic (x, y, z) order,
 *  items of a group in their original order. Group g spans order[group_starts[g]] .. order[group_starts[g + 1] - 1]. */
struct VoxelGroups {
  std::vector<std::uint32_t> order;
  std::vector<std::size_t> group_starts;  // one per group, plus a final end marker

  [[nodiscard]] std::size_t groupCount() const { return group_starts.empty() ? 0 : group_starts.size() - 1; }
};

/** Groups coords by value with a stable LSD radix sort. Keys are the coordinates relative to their per-axis
 *  minimum, x most significant: when the extent fits in 32 bits (about 9 bits per axis for a 100 m scan at
 *  0.5 m) the sort takes 2 passes; wider extents use a 63-bit key with 21 bits per axis (4 passes) and throw
 *  std::out_of_range beyond +-2^20 voxels. Linear in the number of items. */
VoxelGroups groupByVoxel(const std::vector<Eigen::Vector3i>& coords);

} // namespace cio_lio::map
