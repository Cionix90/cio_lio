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
#include "cio_lio_core/profiler.hpp"
#include <iostream>

namespace cio_lio::core {

namespace {
// Same threshold WindowedLIO::register_scan() uses for its own IMU-prediction circuit breaker --
// reused here as "no single scan-to-scan gap, anywhere, is ever legitimately this large" rather
// than inventing a second tunable. See pop_oldest_if_full()'s doc comment for why this guard
// exists on the eviction path specifically.
constexpr double kMaxPlausibleNeighborGapMeters = 50.0;
} // namespace

MultiScanWindow::MultiScanWindow(cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& persistent_map,
                                 size_t window_size)
    : persistent_map_(persistent_map), window_size_(window_size) {}

void MultiScanWindow::add_to_aggregate(const WindowScan& scan) {
  for (const auto& [world_coord, cached] : scan.world_cache) {
    auto& entry = window_aggregate_[world_coord]; // default-constructed (count=0) if absent
    entry = cio_lio::map::merge_gaussians(entry, cached.world);
  }
}

void MultiScanWindow::subtract_from_aggregate(const WindowScan& scan) {
  for (const auto& [world_coord, cached] : scan.world_cache) {
    const auto it = window_aggregate_.find(world_coord);
    // Invariant: every voxel referenced by a scan's world_cache was added via add_to_aggregate()
    // when that world_cache entry was created, so it must already be present here.
    const cio_lio::map::VoxelGaussian remaining = leave_one_out(it->second, cached.world);
    if (remaining.count <= 0) {
      window_aggregate_.erase(it); // this scan was the sole contributor -- don't leave a dead entry
    } else {
      it->second = remaining;
    }
  }
}

void MultiScanWindow::resync_window_aggregate() {
  window_aggregate_.clear();
  for (const auto& scan : scans_) {
    add_to_aggregate(scan);
  }
}

void MultiScanWindow::push_scan(cio_lio::map::Vector3dVector raw_points, const Sophus::SE3d& predicted_pose) {
  SCOPED_PROFILER("MultiScanWindow::push_scan");
  raw_points_ring_.push_back(std::move(raw_points));
  scans_.emplace_back();
  WindowScan& scan = scans_.back();
  scan.pose = predicted_pose;
  const double vs = voxel_size();
  {
    SCOPED_PROFILER("MultiScanWindow::push_scan_bin_scan");
    bin_scan(scan, raw_points_ring_.back(), vs);
  }
  {
    SCOPED_PROFILER("MultiScanWindow::push_scan_refresh_world_cache");
    refresh_world_cache(scan, vs);
  }
  add_to_aggregate(scan);
  refresh_rebin_thresholds();

  if (++scans_since_last_resync_ >= kResyncEveryNScans) {
    resync_window_aggregate();
    scans_since_last_resync_ = 0;
  }
}

void MultiScanWindow::pop_oldest_if_full() {
  if (scans_.size() <= window_size_) {
    return;
  }
  const WindowScan& departing = scans_.front();
  // Remove exactly what was previously added: window_aggregate_'s subtraction must use the
  // CACHED world_cache (what add_to_aggregate() actually folded in), never a fresh transform_to_world()
  // at the scan's final pose -- a fresher recomputation here would silently violate leave_one_out()'s
  // algebraic-inverse precondition and corrupt window_aggregate_ for every voxel any OTHER
  // still-in-window scan shares with this departing one. This is independent of the plausibility
  // gate below, which only concerns the separate, one-time permanent persistent-map fusion.
  subtract_from_aggregate(departing);
  // Sanity-guard against fusing a corrupted pose into the persistent map: WindowedLIO's own
  // max_pose_delta gate only re-checks the *newest* scan in the window after solve_window()
  // returns, since that's the only pose it has an independent (IMU-predicted) reference for. Any
  // OLDER scan solve_window() also moved that call is never re-validated before it eventually
  // reaches this eviction point -- if its pose diverged (e.g. a bad Gauss-Newton step on a
  // degenerate/sparse voxel set), merge_voxel_aggregate() below would permanently bake that
  // garbage into the map, which then pulls every future scan's correspondences toward it too, a
  // self-reinforcing failure that no downstream gate can undo. scans_[1] (the next-oldest, still
  // in the window after this eviction) is the cheapest available independent reference: compare
  // against it and skip the fusion (not the eviction itself, which must still happen) if it's
  // implausible.
  const double neighbor_gap =
      scans_.size() < 2 ? 0.0 : (departing.pose.inverse() * scans_[1].pose).translation().norm();
  const bool pose_plausible = scans_.size() < 2 || neighbor_gap < kMaxPlausibleNeighborGapMeters;
  // TEMP DEBUG (Task 49): log every eviction's neighbor gap (not just implausible ones) to let an
  // offline pass correlate gap distance against ground truth around a divergence onset -- a
  // smoothly-diverging drift could keep every individual gap comfortably under
  // kMaxPlausibleNeighborGapMeters even as cumulative error grows large, which this guard alone
  // cannot detect.
  std::cerr << "[DBG-EVICT] departing_x=" << departing.pose.translation().x()
            << " departing_y=" << departing.pose.translation().y() << " neighbor_gap=" << neighbor_gap
            << " plausible=" << (pose_plausible ? 1 : 0) << "\n";
  if (!pose_plausible) {
    ++debug_implausible_evictions;
  }
  if (pose_plausible) {
    for (const auto& [coord, local_stats] : departing.local_stats) {
      (void)coord;
      const cio_lio::map::VoxelGaussian world = transform_to_world(local_stats, departing.pose);
      persistent_map_.merge_voxel_aggregate(world.mean, world.mean, world.covariance_sum, world.count);
    }
  } else {
    std::cerr << "[WARNING] MultiScanWindow::pop_oldest_if_full: departing scan's pose is "
                 "implausibly far from its still-in-window neighbor -- dropping its contribution "
                 "instead of fusing it into the persistent map.\n";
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

bool MultiScanWindow::rebin_stale_scans() {
  SCOPED_PROFILER("MultiScanWindow::rebin_stale_scans");
  const double vs = voxel_size();
  size_t rebinned_count = 0;
  for (auto& scan : scans_) {
    if (needs_rebin(scan)) {
      ++rebinned_count;
      // Subtract this scan's OLD (still-cached) world contribution before world_cache is
      // refreshed, then add back its NEW one -- the same leave_one_out()/merge_gaussians()
      // primitives used everywhere else, not a special case.
      {
        SCOPED_PROFILER("MultiScanWindow::rebin_subtract_add_aggregate");
        subtract_from_aggregate(scan);
      }
      // Task 48 perf investigation: local_stats/r_avg never actually change on a rebin (they're
      // computed purely from raw_points, which are immutable for the scan's lifetime in the
      // window, in a FIXED local frame at a FIXED voxel_size -- see bin_scan()'s doc comment) --
      // calling bin_scan() again here used to redundantly redo that entire O(raw points) pass for
      // byte-for-byte the same result. Only the staleness counter needs resetting, and only
      // world_cache (which genuinely depends on the scan's current, evolving pose) needs
      // recomputing.
      scan.cumulative_delta = 0.0;
      {
        SCOPED_PROFILER("MultiScanWindow::rebin_refresh_world_cache");
        refresh_world_cache(scan, vs);
      }
      {
        SCOPED_PROFILER("MultiScanWindow::rebin_subtract_add_aggregate");
        add_to_aggregate(scan);
      }
    }
  }
  debug_cumulative_rebins += rebinned_count; // TEMP DEBUG (Task 48, Phase 4)
  return rebinned_count > 0;
}

void MultiScanWindow::refresh_rebin_thresholds() {
  const size_t n = scans_.size();
  const double vs = voxel_size();
  for (size_t i = 0; i < n; ++i) {
    const size_t age_in_window = n - 1 - i; // scans_[n-1] (most recently pushed) has age 0
    set_rebin_threshold(scans_[i], vs, age_in_window);
  }
}

} // namespace cio_lio::core
