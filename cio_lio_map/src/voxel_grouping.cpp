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

#include "cio_lio_map/voxel_grouping.hpp"
#include <algorithm>
#include <stdexcept>

namespace cio_lio::map {

namespace {
constexpr int RADIX_BITS = 16;
constexpr std::int64_t COORD_OFFSET = std::int64_t{1} << 20;
constexpr std::uint64_t COORD_MASK = (std::uint64_t{1} << 21) - 1;

std::uint64_t packComponent(std::int32_t value) {
  const std::int64_t shifted = static_cast<std::int64_t>(value) + COORD_OFFSET;
  if (shifted < 0 || shifted > static_cast<std::int64_t>(COORD_MASK)) {
    throw std::out_of_range("groupByVoxel: voxel coordinate out of the 21-bit grouping key range.");
  }
  return static_cast<std::uint64_t>(shifted);
}

int bitsFor(std::int64_t extent) {
  int bits = 0;
  while (bits < 63 && (std::int64_t{1} << bits) <= extent) {
    ++bits;
  }
  return bits;
}

// Stable LSD radix sort of (key, index) pairs over the low key_bits bits, in passes of at most RADIX_BITS bits.
// Moving the key with its index keeps every pass sequential (no indirect key reads).
template <typename Key>
void radixSortPairs(std::vector<Key>& keys, std::vector<std::uint32_t>& order, int key_bits) {
  if (key_bits <= 0) {
    return;
  }
  const int passes = (key_bits + RADIX_BITS - 1) / RADIX_BITS;
  const int digit_bits = (key_bits + passes - 1) / passes;
  const Key digit_mask = (Key{1} << digit_bits) - 1;
  const std::size_t count = keys.size();
  std::vector<Key> keys_scratch(count);
  std::vector<std::uint32_t> order_scratch(count);
  std::vector<std::uint32_t> histogram(std::size_t{1} << digit_bits);
  for (int pass = 0; pass < passes; ++pass) {
    const int shift = pass * digit_bits;
    std::fill(histogram.begin(), histogram.end(), 0U);
    for (const Key key : keys) {
      ++histogram[(key >> shift) & digit_mask];
    }
    std::uint32_t running = 0;
    for (std::uint32_t& bucket : histogram) {
      const std::uint32_t bucket_count = bucket;
      bucket = running;
      running += bucket_count;
    }
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint32_t slot = histogram[(keys[i] >> shift) & digit_mask]++;
      keys_scratch[slot] = keys[i];
      order_scratch[slot] = order[i];
    }
    keys.swap(keys_scratch);
    order.swap(order_scratch);
  }
}

template <typename Key>
VoxelGroups groupSortedKeys(std::vector<Key>& keys, int key_bits) {
  VoxelGroups groups;
  groups.order.resize(keys.size());
  for (std::size_t i = 0; i < keys.size(); ++i) {
    groups.order[i] = static_cast<std::uint32_t>(i);
  }
  radixSortPairs(keys, groups.order, key_bits);
  for (std::size_t k = 0; k < keys.size(); ++k) {
    if (k == 0 || keys[k] != keys[k - 1]) {
      groups.group_starts.push_back(k);
    }
  }
  groups.group_starts.push_back(keys.size());
  return groups;
}
} // namespace

VoxelGroups groupByVoxel(const std::vector<Eigen::Vector3i>& coords) {
  if (coords.empty()) {
    return VoxelGroups{{}, {0}};
  }
  Eigen::Vector3i low = coords.front();
  Eigen::Vector3i high = coords.front();
  for (const Eigen::Vector3i& coord : coords) {
    low = low.cwiseMin(coord);
    high = high.cwiseMax(coord);
  }
  const int bits_x = bitsFor(static_cast<std::int64_t>(high.x()) - low.x());
  const int bits_y = bitsFor(static_cast<std::int64_t>(high.y()) - low.y());
  const int bits_z = bitsFor(static_cast<std::int64_t>(high.z()) - low.z());
  const int key_bits = bits_x + bits_y + bits_z;
  if (key_bits <= 32) {
    std::vector<std::uint32_t> keys(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i) {
      const Eigen::Vector3i& coord = coords[i];
      // 64-bit arithmetic: a shift by 32 would be undefined on a 32-bit value when x has zero extent.
      keys[i] = static_cast<std::uint32_t>((static_cast<std::uint64_t>(coord.x() - low.x()) << (bits_y + bits_z)) |
                                           (static_cast<std::uint64_t>(coord.y() - low.y()) << bits_z) |
                                           static_cast<std::uint64_t>(coord.z() - low.z()));
    }
    return groupSortedKeys(keys, key_bits);
  }
  std::vector<std::uint64_t> keys(coords.size());
  for (std::size_t i = 0; i < coords.size(); ++i) {
    keys[i] = (packComponent(coords[i].x()) << 42) | (packComponent(coords[i].y()) << 21) | packComponent(coords[i].z());
  }
  return groupSortedKeys(keys, 63);
}

} // namespace cio_lio::map
