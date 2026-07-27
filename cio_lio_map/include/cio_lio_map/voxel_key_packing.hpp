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
#include "bonxai/grid_coord.hpp"
#include <cstdint>

namespace cio_lio::map {

// 3 * 21 = 63 bits, same packing scheme as sort_based_voxel_downsampler.cpp, but operating
// directly on an already-quantized Bonxai::CoordT (the map's own voxel_size resolution) instead of
// re-deriving a voxel index from a raw point at a possibly-different (scan_voxel_size) resolution.
// Kept as a separate utility rather than shared with SortBasedVoxelDownsampler: that class packs a
// key from an Eigen::Vector3i freshly computed from a float point at config.scan_voxel_size, which
// commonly differs from the map's own config.voxel_size (the two are independent LIO::Config
// fields, see Task 24) -- reusing it here would silently key on the wrong resolution.
inline constexpr int kVoxelKeyBitsPerAxis = 21;
inline constexpr int64_t kVoxelKeyAxisBias = int64_t(1) << (kVoxelKeyBitsPerAxis - 1);
inline constexpr uint64_t kVoxelKeyAxisMask = (uint64_t(1) << kVoxelKeyBitsPerAxis) - 1;

/** Packs a Bonxai::CoordT (already quantized to the map's voxel grid) into a 63-bit sortable key.
 *  Never recompute this from a raw float point -- always derive it from the same CoordT that
 *  VoxelGrid::posToCoord() produced, so two points assigned to the same cell always pack to the
 *  same key. */
inline uint64_t pack_voxel_key(const Bonxai::CoordT& coord) noexcept {
  const uint64_t x = static_cast<uint64_t>(static_cast<int64_t>(coord.x) + kVoxelKeyAxisBias) & kVoxelKeyAxisMask;
  const uint64_t y = static_cast<uint64_t>(static_cast<int64_t>(coord.y) + kVoxelKeyAxisBias) & kVoxelKeyAxisMask;
  const uint64_t z = static_cast<uint64_t>(static_cast<int64_t>(coord.z) + kVoxelKeyAxisBias) & kVoxelKeyAxisMask;
  return (x << (2 * kVoxelKeyBitsPerAxis)) | (y << kVoxelKeyBitsPerAxis) | z;
}

/** Exact inverse of pack_voxel_key(), so a sorted (key, index) array can reconstruct the CoordT
 *  without re-calling posToCoord() on the original point. */
inline Bonxai::CoordT unpack_voxel_key(uint64_t key) noexcept {
  const int64_t z = static_cast<int64_t>(key & kVoxelKeyAxisMask) - kVoxelKeyAxisBias;
  const int64_t y = static_cast<int64_t>((key >> kVoxelKeyBitsPerAxis) & kVoxelKeyAxisMask) - kVoxelKeyAxisBias;
  const int64_t x = static_cast<int64_t>((key >> (2 * kVoxelKeyBitsPerAxis)) & kVoxelKeyAxisMask) - kVoxelKeyAxisBias;
  return Bonxai::CoordT(static_cast<int32_t>(x), static_cast<int32_t>(y), static_cast<int32_t>(z));
}

} // namespace cio_lio::map
