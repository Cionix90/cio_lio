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

  // Level 1 (base pass, O(n)): single serial pass, hash-map insertion -- same pattern as the plain
  // hash-map downsampler (voxel_down_sample()) and BonxaiLocalMap's own point insertion. No sort.
  _fine_map.clear();
  _fine_map.reserve(n); // worst case: every point is its own preprocess-voxel
  for (size_t i = 0; i < n; ++i) {
    const Eigen::Vector3i fine_voxel = point_to_voxel(frame[i], inv_preprocess_voxel_size);
    if (strategy == ReduceStrategy::FirstWins) {
      // try_emplace only constructs/inserts on a genuinely new key -- an existing entry (an
      // earlier, hence lower-original-index point) is left untouched, giving FirstWins semantics
      // for free from processing points in their original order.
      _fine_map.try_emplace(fine_voxel, RepresentativeEntry{frame[i], static_cast<uint32_t>(i), 0.0});
    } else {
      const Eigen::Vector3d center = voxel_center(fine_voxel, preprocess_voxel_size);
      const double sq_dist = (frame[i] - center).squaredNorm();
      auto [it, inserted] = _fine_map.try_emplace(fine_voxel, RepresentativeEntry{frame[i], static_cast<uint32_t>(i), sq_dist});
      if (!inserted && sq_dist < it->second.sq_dist_to_center) {
        it->second = RepresentativeEntry{frame[i], static_cast<uint32_t>(i), sq_dist};
      }
    }
  }

  result.timing.base_ms = elapsed_ms(step_start);
  result.timing.fine_voxels = _fine_map.size();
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
    for (auto& [fine_voxel, entry] : _fine_map) {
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

  // Level 2 (ICP regroup, O(p)): same hash-map pattern, over _fine_map's values instead of raw
  // points. FirstWins ties broken by comparing representative_original_index explicitly -- never
  // by hash-map iteration order, which is unspecified and unrelated to scan order.
  _icp_map.clear();
  _icp_map.reserve(_fine_map.size());
  const double icp_voxel_size = preprocess_voxel_size * static_cast<double>(icp_voxel_multiplier);
  for (const auto& [fine_voxel, fine_entry] : _fine_map) {
    const Eigen::Vector3i icp_voxel = floor_div(fine_voxel, icp_voxel_multiplier);
    auto [it, inserted] = _icp_map.try_emplace(icp_voxel, fine_entry);
    if (inserted) {
      continue;
    }
    if (strategy == ReduceStrategy::ClosestToCenter) {
      const Eigen::Vector3d center = voxel_center(icp_voxel, icp_voxel_size);
      const double sq_dist = (fine_entry.representative_point - center).squaredNorm();
      if (sq_dist < it->second.sq_dist_to_center) {
        it->second = RepresentativeEntry{fine_entry.representative_point, fine_entry.representative_original_index, sq_dist};
      }
    } else if (fine_entry.representative_original_index < it->second.representative_original_index) {
      it->second = fine_entry;
    }
  }
  result.timing.regroup_ms = elapsed_ms(step_start);
  result.timing.icp_voxels = _icp_map.size();
  step_start = Clock::now();
  result.keypoints.reserve(_icp_map.size());
  for (const auto& [icp_voxel, icp_entry] : _icp_map) {
    result.keypoints.push_back(icp_entry.representative_point);
  }

  // Level 1's own output is the map input directly -- LIO::Config::use_decoupled_downsampling
  // feeds this into BonxaiLocalMap's existing per-point path, no further regroup needed.
  result.fine_points.reserve(_fine_map.size());
  for (const auto& [fine_voxel, fine_entry] : _fine_map) {
    result.fine_points.push_back(fine_entry.representative_point);
  }
  result.timing.output_ms = elapsed_ms(step_start);

  return result;
}

} // namespace cio_lio::map
