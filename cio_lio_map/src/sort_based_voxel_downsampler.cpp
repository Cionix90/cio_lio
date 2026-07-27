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

#include "cio_lio_map/sort_based_voxel_downsampler.hpp"
#include <algorithm>
#include <atomic>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_sort.h>

namespace cio_lio::map {

namespace {
// 3 * 21 = 63 bits, matches the "pack a 63-bit voxel key" design (gtsam_points::voxelgrid_sampling).
constexpr int BITS_PER_AXIS = 21;
constexpr int64_t AXIS_BIAS = int64_t(1) << (BITS_PER_AXIS - 1); // maps signed voxel coords to unsigned
constexpr uint64_t AXIS_MASK = (uint64_t(1) << BITS_PER_AXIS) - 1;

inline uint64_t pack_voxel_key(const Eigen::Vector3i& voxel) {
  const uint64_t x = static_cast<uint64_t>(static_cast<int64_t>(voxel.x()) + AXIS_BIAS) & AXIS_MASK;
  const uint64_t y = static_cast<uint64_t>(static_cast<int64_t>(voxel.y()) + AXIS_BIAS) & AXIS_MASK;
  const uint64_t z = static_cast<uint64_t>(static_cast<int64_t>(voxel.z()) + AXIS_BIAS) & AXIS_MASK;
  return (x << (2 * BITS_PER_AXIS)) | (y << BITS_PER_AXIS) | z;
}
} // namespace

SortBasedVoxelDownsampler::SortBasedVoxelDownsampler(const int num_threads) : _num_threads(num_threads) {
  (void)_num_threads; // only used to size the initial scratch reservation, see header comment
}

Vector3dVector SortBasedVoxelDownsampler::downsample(const Vector3dVector& frame, const double voxel_size,
                                                      const ReduceStrategy strategy) {
  if (frame.empty()) {
    return {};
  }
  const double inv_voxel_size = 1.0 / voxel_size;
  const size_t n = frame.size();
  const bool run_parallel = n >= SERIAL_FALLBACK_THRESHOLD;

  if (_key_index_scratch.capacity() < n) {
    _key_index_scratch.reserve(n);
  }
  _key_index_scratch.resize(n);

  auto compute_key = [&](size_t i) {
    _key_index_scratch[i] = {pack_voxel_key(point_to_voxel(frame[i], inv_voxel_size)), static_cast<uint32_t>(i)};
  };
  if (run_parallel) {
    tbb::parallel_for(tbb::blocked_range<size_t>(0, n, 32),
                      [&](const tbb::blocked_range<size_t>& r) {
                        for (size_t i = r.begin(); i < r.end(); ++i) {
                          compute_key(i);
                        }
                      });
    tbb::parallel_sort(_key_index_scratch.begin(), _key_index_scratch.end());
  } else {
    for (size_t i = 0; i < n; ++i) {
      compute_key(i);
    }
    std::sort(_key_index_scratch.begin(), _key_index_scratch.end());
  }

  Vector3dVector output(n); // worst case: every point is its own voxel, no reduction happens
  std::atomic<size_t> output_offset{0};

  auto sq_dist_to_center = [&](size_t point_index) {
    const auto voxel = point_to_voxel(frame[point_index], inv_voxel_size);
    return (frame[point_index] - voxel_center(voxel, voxel_size)).squaredNorm();
  };

  // Reduces every voxel-run that *starts* within [block_begin, block_end): a run may extend past
  // block_end (it keeps scanning until the key changes), but a run that started in an earlier block
  // is skipped here -- it was already claimed and fully processed by that earlier block.
  auto process_block = [&](size_t block_begin, size_t block_end) {
    size_t i = block_begin;
    if (i > 0 && _key_index_scratch[i - 1].first == _key_index_scratch[i].first) {
      const uint64_t key = _key_index_scratch[i].first;
      while (i < n && _key_index_scratch[i].first == key) {
        ++i;
      }
    }
    while (i < block_end) {
      const uint64_t key = _key_index_scratch[i].first;
      size_t j = i + 1;
      while (j < n && _key_index_scratch[j].first == key) {
        ++j;
      }
      size_t representative_index = _key_index_scratch[i].second;
      if (strategy == ReduceStrategy::ClosestToCenter) {
        double closest_sq_dist = sq_dist_to_center(representative_index);
        for (size_t k = i + 1; k < j; ++k) {
          const size_t point_index = _key_index_scratch[k].second;
          const double sq_dist = sq_dist_to_center(point_index);
          if (sq_dist < closest_sq_dist) {
            closest_sq_dist = sq_dist;
            representative_index = point_index;
          }
        }
      }
      // ReduceStrategy::FirstWins: representative_index is already the run's first element
      // (_key_index_scratch[i].second) -- nothing further to do, no distance computation needed.
      output[output_offset.fetch_add(1)] = frame[representative_index];
      i = j;
    }
  };

  if (run_parallel) {
    const size_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    tbb::parallel_for(size_t(0), num_blocks, [&](size_t block) {
      const size_t block_begin = block * BLOCK_SIZE;
      const size_t block_end = std::min(block_begin + BLOCK_SIZE, n);
      process_block(block_begin, block_end);
    });
  } else {
    process_block(0, n);
  }

  output.resize(output_offset.load());
  return output;
}

} // namespace cio_lio::map
