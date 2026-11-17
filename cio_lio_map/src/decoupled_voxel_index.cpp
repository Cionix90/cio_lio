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

#include "cio_lio_map/decoupled_voxel_index.hpp"
#include "cio_lio_map/voxel_grouping.hpp"
#include "cio_lio_map/voxel_multiplier_math.hpp"
#include <chrono>

namespace cio_lio::map {

DecoupledScanIndexer::DecoupledScanIndexer() = default;

DecoupledPreprocessResult DecoupledScanIndexer::compute(const Vector3dVector& frame,
                                                         const double preprocess_voxel_size,
                                                         const int icp_voxel_multiplier,
                                                         const ReduceStrategy strategy) {
  return compute_impl(frame, preprocess_voxel_size, icp_voxel_multiplier, strategy,
                      /*timestamps=*/nullptr, /*relative_pose=*/nullptr);
}

DecoupledPreprocessResult DecoupledScanIndexer::compute(const Vector3dVector& frame,
                                                         const TimestampVector& timestamps,
                                                         const double preprocess_voxel_size,
                                                         const int icp_voxel_multiplier,
                                                         const std::function<Sophus::SE3d(Nsec)>& relative_pose,
                                                         const ReduceStrategy strategy) {
  return compute_impl(frame, preprocess_voxel_size, icp_voxel_multiplier, strategy, &timestamps, &relative_pose);
}

DecoupledPreprocessResult DecoupledScanIndexer::compute_impl(
    const Vector3dVector& frame, const double preprocess_voxel_size, const int icp_voxel_multiplier,
    const ReduceStrategy strategy, const TimestampVector* timestamps,
    const std::function<Sophus::SE3d(Nsec)>* relative_pose) {
  DecoupledPreprocessResult result;
  if (frame.empty()) {
    return result;
  }
  const double inv_preprocess_voxel_size = 1.0 / preprocess_voxel_size;
  const size_t n = frame.size();
  using Clock = std::chrono::steady_clock;
  const auto elapsed_ms = [](const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  auto step_start = Clock::now();

  // Level 1 (base pass, O(n)): fine voxel of every point, grouped with a stable radix sort (Task 58; the hash-map
  // insertion it replaces cost 23-37 ns per point). One representative per group: the first point in scan order
  // (FirstWins), or the one closest to the voxel center with ties to the earlier point (ClosestToCenter) -- the
  // same choice as inserting the points one by one in scan order.
  m_fine_coords.resize(n);
  for (size_t i = 0; i < n; ++i) {
    m_fine_coords[i] = point_to_voxel(frame[i], inv_preprocess_voxel_size);
  }
  const VoxelGroups fine_groups = groupByVoxel(m_fine_coords);
  const size_t fine_count = fine_groups.groupCount();
  m_fine_entries.resize(fine_count);
  m_fine_voxels.resize(fine_count);
  for (size_t g = 0; g < fine_count; ++g) {
    const size_t begin = fine_groups.group_starts[g];
    const size_t end = fine_groups.group_starts[g + 1];
    uint32_t best = fine_groups.order[begin];
    const Eigen::Vector3i voxel = m_fine_coords[best];
    double best_sq_dist = 0.0;
    if (strategy == ReduceStrategy::ClosestToCenter) {
      const Eigen::Vector3d center = voxel_center(voxel, preprocess_voxel_size);
      best_sq_dist = (frame[best] - center).squaredNorm();
      for (size_t k = begin + 1; k < end; ++k) {
        const uint32_t index = fine_groups.order[k];
        const double sq_dist = (frame[index] - center).squaredNorm();
        if (sq_dist < best_sq_dist) {
          best = index;
          best_sq_dist = sq_dist;
        }
      }
    }
    m_fine_entries[g] = RepresentativeEntry{frame[best], best, best_sq_dist};
    m_fine_voxels[g] = voxel;
  }

  result.timing.base_ms = elapsed_ms(step_start);
  result.timing.fine_voxels = fine_count;
  step_start = Clock::now();

  // Deskew each fine voxel's now-final representative point. Must happen *after* the full pass
  // above: under ClosestToCenter, a later point can still displace the current winner right up
  // until the last point of the frame is processed, so deskewing during insertion could deskew a
  // point that a subsequent, closer point then discards.
  if (timestamps != nullptr) {
    // Task 58: the pose is a function of the timestamp alone and a spinning LiDAR stamps whole columns alike
    // (about 2048 distinct times per Ouster scan against tens of thousands of representatives), so each distinct
    // timestamp is interpolated once. Same pose, same deskewed point as calling relative_pose for every entry.
    m_pose_cache.clear();
    for (RepresentativeEntry& entry : m_fine_entries) {
      const Nsec stamp = (*timestamps)[entry.representative_original_index];
      auto [cached, inserted] = m_pose_cache.try_emplace(stamp.count());
      if (inserted) {
        cached->second = (*relative_pose)(stamp);
      }
      entry.representative_point = cached->second * entry.representative_point;
    }
  }

  result.timing.deskew_ms = elapsed_ms(step_start);
  step_start = Clock::now();

  // Level 2 (ICP regroup, O(p)): the fine representatives grouped by ICP voxel the same way. FirstWins keeps the
  // earliest point in scan order (explicit index comparison). ClosestToCenter keeps the representative closest to
  // the ICP voxel's center, ties to the earlier fine voxel in key order; the hash-map version compared later
  // candidates against the first one's distance to its *fine* center, so its pick depended on iteration order.
  const double icp_voxel_size = preprocess_voxel_size * static_cast<double>(icp_voxel_multiplier);
  m_icp_coords.resize(fine_count);
  for (size_t g = 0; g < fine_count; ++g) {
    m_icp_coords[g] = floor_div(m_fine_voxels[g], icp_voxel_multiplier);
  }
  const VoxelGroups icp_groups = groupByVoxel(m_icp_coords);
  const size_t icp_count = icp_groups.groupCount();
  result.keypoints.reserve(icp_count);
  result.keypoint_source_indices.reserve(icp_count);
  for (size_t g = 0; g < icp_count; ++g) {
    const size_t begin = icp_groups.group_starts[g];
    const size_t end = icp_groups.group_starts[g + 1];
    uint32_t best = icp_groups.order[begin];
    if (strategy == ReduceStrategy::ClosestToCenter) {
      const Eigen::Vector3d center = voxel_center(m_icp_coords[best], icp_voxel_size);
      double best_sq_dist = (m_fine_entries[best].representative_point - center).squaredNorm();
      for (size_t k = begin + 1; k < end; ++k) {
        const uint32_t candidate = icp_groups.order[k];
        const double sq_dist = (m_fine_entries[candidate].representative_point - center).squaredNorm();
        if (sq_dist < best_sq_dist) {
          best = candidate;
          best_sq_dist = sq_dist;
        }
      }
    } else {
      for (size_t k = begin + 1; k < end; ++k) {
        const uint32_t candidate = icp_groups.order[k];
        if (m_fine_entries[candidate].representative_original_index <
            m_fine_entries[best].representative_original_index) {
          best = candidate;
        }
      }
    }
    result.keypoints.push_back(m_fine_entries[best].representative_point);
    result.keypoint_source_indices.push_back(m_fine_entries[best].representative_original_index);
  }
  result.timing.regroup_ms = elapsed_ms(step_start);
  result.timing.icp_voxels = icp_count;
  step_start = Clock::now();

  // Level 1's own output is the map input directly -- LIO::Config::use_decoupled_downsampling
  // feeds this into BonxaiLocalMap's existing per-point path, no further regroup needed.
  result.fine_points.reserve(fine_count);
  for (const RepresentativeEntry& entry : m_fine_entries) {
    result.fine_points.push_back(entry.representative_point);
  }
  result.timing.output_ms = elapsed_ms(step_start);

  return result;
}

} // namespace cio_lio::map
