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

#include "cio_lio_map/hierarchical_voxel_index.hpp"
#include "cio_lio_map/scan_voxel_key_packing.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
#include "cio_lio_map/voxel_multiplier_math.hpp"
#include <atomic>

namespace cio_lio::map {

HierarchicalScanIndexer::HierarchicalScanIndexer(const int num_threads) : _num_threads(num_threads) {
  (void)_num_threads; // only used to size initial scratch reservations, see header comment
}

HierarchicalPreprocessResult HierarchicalScanIndexer::compute(const Vector3dVector& frame,
                                                               const double preprocess_voxel_size,
                                                               const int map_voxel_multiplier,
                                                               const int icp_voxel_multiplier,
                                                               const ReduceStrategy strategy) {
  return compute_impl(frame, preprocess_voxel_size, map_voxel_multiplier, icp_voxel_multiplier, strategy,
                      /*timestamps=*/nullptr, /*relative_pose=*/nullptr);
}

HierarchicalPreprocessResult HierarchicalScanIndexer::compute(const Vector3dVector& frame,
                                                               const TimestampVector& timestamps,
                                                               const double preprocess_voxel_size,
                                                               const int map_voxel_multiplier,
                                                               const int icp_voxel_multiplier,
                                                               const std::function<Sophus::SE3d(Nsec)>& relative_pose,
                                                               const ReduceStrategy strategy) {
  return compute_impl(frame, preprocess_voxel_size, map_voxel_multiplier, icp_voxel_multiplier, strategy,
                      &timestamps, &relative_pose);
}

HierarchicalPreprocessResult HierarchicalScanIndexer::compute_impl(
    const Vector3dVector& frame, const double preprocess_voxel_size, const int map_voxel_multiplier,
    const int icp_voxel_multiplier, const ReduceStrategy strategy, const TimestampVector* timestamps,
    const std::function<Sophus::SE3d(Nsec)>* relative_pose) {
  HierarchicalPreprocessResult result;
  if (frame.empty()) {
    return result;
  }
  const double inv_preprocess_voxel_size = 1.0 / preprocess_voxel_size;
  const size_t n = frame.size();

  // Level 1: base pass over the raw frame, at preprocess resolution -- the only O(n) pass.
  _base_index.build(n, [&](size_t i) {
    return pack_scan_voxel_key(point_to_voxel(frame[i], inv_preprocess_voxel_size));
  });

  _preprocess_entries.resize(n); // worst case: every point is its own preprocess-voxel
  std::atomic<size_t> entry_offset{0};

  _base_index.for_each_run([&](uint64_t /*key*/, const uint32_t* indices, size_t count) {
    PreprocessVoxelEntry entry;
    entry.fine_voxel = point_to_voxel(frame[indices[0]], inv_preprocess_voxel_size);

    for (size_t k = 0; k < count; ++k) {
      const Eigen::Vector3d& point = frame[indices[k]];
      ++entry.gaussian.count;
      const Eigen::Vector3d delta = point - entry.gaussian.mean;
      entry.gaussian.mean += delta / static_cast<double>(entry.gaussian.count);
      const Eigen::Vector3d delta2 = point - entry.gaussian.mean;
      entry.gaussian.covariance_sum += delta * delta2.transpose();
    }

    size_t representative = 0; // position within `indices`
    if (strategy == ReduceStrategy::ClosestToCenter) {
      const Eigen::Vector3d center = voxel_center(entry.fine_voxel, preprocess_voxel_size);
      double closest_sq_dist = (frame[indices[0]] - center).squaredNorm();
      for (size_t k = 1; k < count; ++k) {
        const double sq_dist = (frame[indices[k]] - center).squaredNorm();
        if (sq_dist < closest_sq_dist) {
          closest_sq_dist = sq_dist;
          representative = k;
        }
      }
    }
    // FirstWins: indices[0] is already the smallest original index in the run (SortedVoxelIndex
    // sorts (key, original_index) pairs lexicographically), so representative == 0 is correct as-is.

    entry.representative_point = frame[indices[representative]];
    entry.representative_original_index = indices[representative];

    // Task 32: deskew-before-downsample variant -- voxel membership and representative-point
    // selection above both happened in the raw (undeskewed) frame, same as everywhere else in this
    // codebase; only the *output* of this cell (the point that survives as a keypoint, and the
    // Gaussian that survives as map input) gets deskewed, using the representative point's own
    // original timestamp.
    if (timestamps != nullptr) {
      const Sophus::SE3d pose = (*relative_pose)((*timestamps)[entry.representative_original_index]);
      entry.representative_point = pose * entry.representative_point;
      entry.gaussian = transform_gaussian(pose, entry.gaussian);
    }

    _preprocess_entries[entry_offset.fetch_add(1)] = entry;
  });

  const size_t p = entry_offset.load();
  _preprocess_entries.resize(p);

  // Level 2: ICP-side regroup, over the P-sized intermediate array -- cheap.
  result.keypoints.resize(p);
  std::atomic<size_t> keypoint_offset{0};

  _icp_regroup_index.build(p, [&](size_t i) {
    return pack_scan_voxel_key(floor_div(_preprocess_entries[i].fine_voxel, icp_voxel_multiplier));
  });

  const double icp_voxel_size = preprocess_voxel_size * static_cast<double>(icp_voxel_multiplier);

  _icp_regroup_index.for_each_run([&](uint64_t /*key*/, const uint32_t* indices, size_t count) {
    size_t best = 0; // position within `indices`
    if (strategy == ReduceStrategy::ClosestToCenter) {
      const Eigen::Vector3i coarse_voxel = floor_div(_preprocess_entries[indices[0]].fine_voxel, icp_voxel_multiplier);
      const Eigen::Vector3d center = voxel_center(coarse_voxel, icp_voxel_size);
      double closest_sq_dist = (_preprocess_entries[indices[0]].representative_point - center).squaredNorm();
      for (size_t k = 1; k < count; ++k) {
        const double sq_dist = (_preprocess_entries[indices[k]].representative_point - center).squaredNorm();
        if (sq_dist < closest_sq_dist) {
          closest_sq_dist = sq_dist;
          best = k;
        }
      }
    } else {
      // FirstWins: smallest *original* point index among constituents -- NOT indices[0], since
      // `indices` here are positions in _preprocess_entries (arbitrary order, see header comment),
      // not original point indices. Must compare representative_original_index explicitly.
      uint32_t smallest_original_index = _preprocess_entries[indices[0]].representative_original_index;
      for (size_t k = 1; k < count; ++k) {
        const uint32_t candidate_index = _preprocess_entries[indices[k]].representative_original_index;
        if (candidate_index < smallest_original_index) {
          smallest_original_index = candidate_index;
          best = k;
        }
      }
    }
    result.keypoints[keypoint_offset.fetch_add(1)] = _preprocess_entries[indices[best]].representative_point;
  });
  result.keypoints.resize(keypoint_offset.load());

  // Level 3: map-side regroup, over the same P-sized intermediate array -- cheap, independent of
  // level 2 (run sequentially, not via explicit task parallelism -- see header comment).
  result.map_input_gaussians.resize(p);
  std::atomic<size_t> gaussian_offset{0};

  _map_regroup_index.build(p, [&](size_t i) {
    return pack_scan_voxel_key(floor_div(_preprocess_entries[i].fine_voxel, map_voxel_multiplier));
  });

  _map_regroup_index.for_each_run([&](uint64_t /*key*/, const uint32_t* indices, size_t count) {
    VoxelGaussian merged = _preprocess_entries[indices[0]].gaussian;
    for (size_t k = 1; k < count; ++k) {
      merged = merge_gaussians(merged, _preprocess_entries[indices[k]].gaussian);
    }
    result.map_input_gaussians[gaussian_offset.fetch_add(1)] = std::move(merged);
  });
  result.map_input_gaussians.resize(gaussian_offset.load());

  return result;
}

} // namespace cio_lio::map
