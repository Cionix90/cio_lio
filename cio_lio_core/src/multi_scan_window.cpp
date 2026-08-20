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

#include "cio_lio_core/multi_scan_window.hpp"

namespace cio_lio::core {

MultiScanWindow::MultiScanWindow(cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& persistent_map,
                                 size_t window_size, double voxel_size)
    : persistent_map_(persistent_map), window_size_(window_size), voxel_size_(voxel_size) {}

void MultiScanWindow::push_scan(cio_lio::map::Vector3dVector raw_points, const Sophus::SE3d& predicted_pose) {
  raw_points_ring_.push_back(std::move(raw_points));
  scans_.emplace_back();
  WindowScan& scan = scans_.back();
  scan.pose = predicted_pose;
  bin_scan(scan, raw_points_ring_.back(), voxel_size_);
  refresh_rebin_thresholds();
}

void MultiScanWindow::pop_oldest_if_full() {
  if (scans_.size() <= window_size_) {
    return;
  }
  const WindowScan& departing = scans_.front();
  for (const auto& [coord, local_stats] : departing.local_stats) {
    (void)coord;
    const cio_lio::map::VoxelGaussian world = transform_to_world(local_stats, departing.pose);
    persistent_map_.merge_voxel_aggregate(world.mean, world.mean, world.covariance_sum, world.count);
  }
  // Bound the persistent map's memory growth the same way BonxaiLocalMap::update() does for the
  // raw-point path -- see the class doc comment on evictions_since_last_release_.
  persistent_map_.remove_points_far_from_location(departing.pose.translation());
  if (++evictions_since_last_release_ >= kReleaseMemoryEveryNEvictions) {
    persistent_map_.release_unused_memory();
    evictions_since_last_release_ = 0;
  }

  scans_.pop_front();
  raw_points_ring_.pop_front();
  refresh_rebin_thresholds();
}

void MultiScanWindow::rebin_stale_scans() {
  for (auto& scan : scans_) {
    if (needs_rebin(scan)) {
      bin_scan(scan, *scan.raw_points, voxel_size_);
    }
  }
}

void MultiScanWindow::refresh_rebin_thresholds() {
  const size_t n = scans_.size();
  for (size_t i = 0; i < n; ++i) {
    const size_t age_in_window = n - 1 - i; // scans_[n-1] (most recently pushed) has age 0
    set_rebin_threshold(scans_[i], voxel_size_, age_in_window);
  }
}

} // namespace cio_lio::core
