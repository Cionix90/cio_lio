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
#include "cio_lio_map/scan_voxel_key_packing.hpp"
#include <atomic>

namespace cio_lio::map {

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

  _index.build(n, [&](size_t i) { return pack_scan_voxel_key(point_to_voxel(frame[i], inv_voxel_size)); });

  Vector3dVector output(n); // worst case: every point is its own voxel, no reduction happens
  std::atomic<size_t> output_offset{0};

  auto sq_dist_to_center = [&](size_t point_index) {
    const auto voxel = point_to_voxel(frame[point_index], inv_voxel_size);
    return (frame[point_index] - voxel_center(voxel, voxel_size)).squaredNorm();
  };

  _index.for_each_run([&](uint64_t /*key*/, const uint32_t* indices, size_t count) {
    size_t representative_index = indices[0];
    if (strategy == ReduceStrategy::ClosestToCenter) {
      double closest_sq_dist = sq_dist_to_center(representative_index);
      for (size_t k = 1; k < count; ++k) {
        const size_t point_index = indices[k];
        const double sq_dist = sq_dist_to_center(point_index);
        if (sq_dist < closest_sq_dist) {
          closest_sq_dist = sq_dist;
          representative_index = point_index;
        }
      }
    }
    // ReduceStrategy::FirstWins: representative_index is already the run's first element
    // (indices[0]) -- nothing further to do, no distance computation needed.
    output[output_offset.fetch_add(1)] = frame[representative_index];
  });

  output.resize(output_offset.load());
  return output;
}

Vector3dVector SortBasedVoxelDownsampler::downsample(const Vector3dVector& frame, const TimestampVector& timestamps,
                                                      const double voxel_size,
                                                      const std::function<Sophus::SE3d(Nsec)>& relative_pose,
                                                      const ReduceStrategy strategy) {
  if (frame.empty()) {
    return {};
  }
  const double inv_voxel_size = 1.0 / voxel_size;
  const size_t n = frame.size();

  _index.build(n, [&](size_t i) { return pack_scan_voxel_key(point_to_voxel(frame[i], inv_voxel_size)); });

  Vector3dVector output(n); // worst case: every point is its own voxel, no reduction happens
  std::atomic<size_t> output_offset{0};

  auto sq_dist_to_center = [&](size_t point_index) {
    const auto voxel = point_to_voxel(frame[point_index], inv_voxel_size);
    return (frame[point_index] - voxel_center(voxel, voxel_size)).squaredNorm();
  };

  _index.for_each_run([&](uint64_t /*key*/, const uint32_t* indices, size_t count) {
    size_t representative_index = indices[0];
    if (strategy == ReduceStrategy::ClosestToCenter) {
      double closest_sq_dist = sq_dist_to_center(representative_index);
      for (size_t k = 1; k < count; ++k) {
        const size_t point_index = indices[k];
        const double sq_dist = sq_dist_to_center(point_index);
        if (sq_dist < closest_sq_dist) {
          closest_sq_dist = sq_dist;
          representative_index = point_index;
        }
      }
    }
    // ReduceStrategy::FirstWins: representative_index is already the run's first element
    // (indices[0]) -- nothing further to do, no distance computation needed.
    //
    // Task 33: deskew the representative point right here, using its own original timestamp,
    // inside the same parallel visitor -- fused with selection instead of a separate pass.
    const Sophus::SE3d pose = relative_pose(timestamps[representative_index]);
    output[output_offset.fetch_add(1)] = pose * frame[representative_index];
  });

  output.resize(output_offset.load());
  return output;
}

} // namespace cio_lio::map
