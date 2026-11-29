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
