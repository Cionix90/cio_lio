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
#include "cio_lio_map/covariance_informed_cell.hpp"
#include <iostream>

namespace cio_lio::core {

namespace {
// Same threshold WindowedLIO::register_scan() uses for its own IMU-prediction circuit breaker --
// reused here as "no single scan-to-scan gap, anywhere, is ever legitimately this large" rather
// than inventing a second tunable. See pop_oldest_if_full()'s doc comment for why this guard
// exists on the eviction path specifically.
constexpr double kMaxPlausibleNeighborGapMeters = 50.0;

/** Task 52: minimum point count before a voxel's spread estimate is trusted for dynamic/static
 *  classification -- reuses the same threshold CovarianceInformedCell::update_information() already
 *  uses for "enough points for a meaningful covariance" (voxel_map_stats.hpp's
 *  information_from_gaussian() reuses it too), rather than inventing a second one. */
constexpr int kMinPointsForDynamicCheck = cio_lio::map::kMinPointsForCovariance;

/** Task 52: a voxel's "spread" -- the per-axis-averaged sample variance of its aggregate Gaussian,
 *  i.e. covariance_sum normalized by (count-1) (same raw-accumulator convention VoxelGaussian
 *  already uses elsewhere, e.g. information_from_gaussian()), reduced to one scalar via the trace.
 *  Deliberately normalized by count, NOT the raw (unnormalized) covariance_sum directly -- a purely
 *  static voxel's raw covariance_sum grows roughly proportionally to how many (consistent) points
 *  have accumulated in it, which would otherwise look identical to a genuine dynamic-object spread
 *  increase; normalizing isolates the actual per-point scatter, which should stay roughly flat for a
 *  static structure and specifically jump when a moving object's differently-positioned points get
 *  folded in. Returns 0.0 (never classified as grown) below kMinPointsForDynamicCheck -- too few
 *  points for a trustworthy estimate. */
double voxel_spread(const cio_lio::map::VoxelGaussian& gaussian) {
  if (gaussian.count < kMinPointsForDynamicCheck) {
    return 0.0;
  }
  return gaussian.covariance_sum.trace() / static_cast<double>(gaussian.count - 1);
}

/** Task 50: a single point, treated as a degenerate Gaussian (count=1, covariance=0) -- the atomic
 *  unit window_aggregate_ is built from. */
cio_lio::map::VoxelGaussian point_gaussian(const Eigen::Vector3d& world_point) {
  return cio_lio::map::VoxelGaussian{world_point, Eigen::Matrix3d::Zero(), 1};
}
} // namespace

MultiScanWindow::MultiScanWindow(cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& persistent_map,
                                 size_t window_size)
    : persistent_map_(persistent_map), window_size_(window_size) {}

void MultiScanWindow::add_scan_points_to_aggregate(WindowScan& scan) {
  const double inv_voxel_size = 1.0 / voxel_size();
  for (auto& pt : scan.points) {
    const Eigen::Vector3d world_point = scan.pose * pt.local;
    pt.world_coord = cio_lio::map::point_to_voxel(world_point, inv_voxel_size);
    auto& entry = window_aggregate_[pt.world_coord]; // default-constructed (count=0) if absent
    entry = cio_lio::map::merge_gaussians(entry, point_gaussian(world_point));
  }
  scan.binned_pose = scan.pose;
}

void MultiScanWindow::remove_scan_points_from_aggregate(const WindowScan& scan) {
  for (const auto& pt : scan.points) {
    const auto it = window_aggregate_.find(pt.world_coord);
    // Invariant: every voxel referenced by a point's world_coord was added via
    // add_scan_points_to_aggregate() when that contribution was created, so it must already be
    // present here.
    const Eigen::Vector3d world_point_at_binning = scan.binned_pose * pt.local;
    const cio_lio::map::VoxelGaussian remaining = leave_one_out(it->second, point_gaussian(world_point_at_binning));
    if (remaining.count <= 0) {
      window_aggregate_.erase(it); // this point was the sole contributor -- don't leave a dead entry
    } else {
      it->second = remaining;
    }
  }
}

void MultiScanWindow::resync_window_aggregate() {
  window_aggregate_.clear();
  for (const auto& scan : scans_) {
    for (const auto& pt : scan.points) {
      const Eigen::Vector3d world_point = scan.binned_pose * pt.local;
      auto& entry = window_aggregate_[pt.world_coord];
      entry = cio_lio::map::merge_gaussians(entry, point_gaussian(world_point));
    }
  }
}

void MultiScanWindow::push_scan(cio_lio::map::Vector3dVector raw_points, const Sophus::SE3d& predicted_pose,
                                std::optional<Sophus::SE3d> imu_relative_to_predecessor) {
  SCOPED_PROFILER("MultiScanWindow::push_scan");
  scans_.emplace_back();
  WindowScan& scan = scans_.back();
  scan.pose = predicted_pose;
  scan.debug_scan_id = debug_next_scan_id++; // TEMP DEBUG (Task 50 follow-up investigation)
  if (imu_relative_to_predecessor.has_value()) {
    scan.imu_relative_to_predecessor = *imu_relative_to_predecessor;
    scan.has_imu_factor = true;
  }
  {
    SCOPED_PROFILER("MultiScanWindow::push_scan_bin_scan");
    bin_scan_points(scan, raw_points);
  }
  {
    SCOPED_PROFILER("MultiScanWindow::push_scan_add_to_aggregate");
    add_scan_points_to_aggregate(scan);
  }
  refresh_rebin_thresholds();

  if (++scans_since_last_resync_ >= kResyncEveryNScans) {
    resync_window_aggregate();
    scans_since_last_resync_ = 0;
  }
}

void MultiScanWindow::pop_oldest_if_full(bool filter_dynamic_voxels) {
  if (scans_.size() <= window_size_) {
    return;
  }
  const WindowScan& departing = scans_.front();
  // Remove exactly what was previously added: window_aggregate_'s subtraction must use each point's
  // CACHED world_coord/binned_pose (what add_scan_points_to_aggregate() actually folded in), never a
  // fresh recomputation at the scan's final pose -- a fresher recomputation here would silently
  // violate leave_one_out()'s algebraic-inverse precondition and corrupt window_aggregate_ for every
  // voxel any OTHER still-in-window scan shares with this departing one. This is independent of the
  // plausibility gate below, which only concerns the separate, one-time permanent persistent-map
  // fusion.
  remove_scan_points_from_aggregate(departing);
  const double neighbor_gap =
      scans_.size() < 2 ? 0.0 : (departing.pose.inverse() * scans_[1].pose).translation().norm();
  // Sanity-guard against fusing a corrupted pose into the persistent map: WindowedLIO's own
  // max_pose_delta gate only re-checks the *newest* scan in the window after solve_window()
  // returns, since that's the only pose it has an independent (IMU-predicted) reference for. Any
  // OLDER scan solve_window() also moved that call is never re-validated before it eventually
  // reaches this eviction point -- if its pose diverged (e.g. a bad Gauss-Newton step on a
  // degenerate/sparse voxel set), fusing its points below would permanently bake that garbage into
  // the map, which then pulls every future scan's correspondences toward it too, a self-reinforcing
  // failure that no downstream gate can undo. scans_[1] (the next-oldest, still in the window after
  // this eviction) is the cheapest available independent reference: compare against it and skip the
  // fusion (not the eviction itself, which must still happen) if it's implausible.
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
    // Group the departing scan's points by their (already-computed) world voxel coordinate, at the
    // pose they were binned under -- same grouping window_aggregate_ itself uses, just fused into
    // the persistent map's own aggregate instead.
    std::unordered_map<Eigen::Vector3i, cio_lio::map::VoxelGaussian, cio_lio::map::VoxelHash> by_voxel;
    for (const auto& pt : departing.points) {
      // Task 52 follow-up: a point is "labeled" dynamic/static by its voxel's classification AT
      // EXIT TIME (right here) -- see pop_oldest_if_full()'s doc comment. Excluded points never
      // reach the persistent map at all, permanently.
      if (filter_dynamic_voxels && is_voxel_dynamic(pt.world_coord)) {
        ++debug_dynamic_points_excluded_at_eviction;
        continue;
      }
      const Eigen::Vector3d world_point = departing.binned_pose * pt.local;
      auto& entry = by_voxel[pt.world_coord];
      entry = cio_lio::map::merge_gaussians(entry, point_gaussian(world_point));
    }
    for (const auto& [coord, gaussian] : by_voxel) {
      (void)coord;
      persistent_map_.merge_voxel_aggregate(gaussian.mean, gaussian.mean, gaussian.covariance_sum, gaussian.count);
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
  refresh_rebin_thresholds();
}

bool MultiScanWindow::rebin_stale_scans() {
  SCOPED_PROFILER("MultiScanWindow::rebin_stale_scans");
  size_t rebinned_count = 0;
  for (auto& scan : scans_) {
    if (needs_rebin(scan)) {
      ++rebinned_count;
      // Subtract this scan's OLD (still-cached) per-point contribution before world_coord is
      // recomputed, then add back its NEW one -- the same leave_one_out()/merge_gaussians()
      // primitives used everywhere else, not a special case. Task 50: points[].local never changes
      // (immutable for the scan's lifetime in the window, same invariant Task 47/48 established for
      // the old per-scan local_stats) -- only each point's world_coord/binned_pose needs refreshing.
      {
        SCOPED_PROFILER("MultiScanWindow::rebin_subtract_add_aggregate");
        remove_scan_points_from_aggregate(scan);
      }
      scan.cumulative_delta = 0.0;
      {
        SCOPED_PROFILER("MultiScanWindow::rebin_subtract_add_aggregate");
        add_scan_points_to_aggregate(scan);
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

void MultiScanWindow::update_dynamic_voxel_state() {
  SCOPED_PROFILER("MultiScanWindow::update_dynamic_voxel_state");
  for (const auto& [coord, gaussian] : window_aggregate_) {
    if (gaussian.count < kMinPointsForDynamicCheck) {
      continue; // not enough evidence yet -- leave any existing classification untouched
    }
    const double spread = voxel_spread(gaussian);
    VoxelDynamicState& state = voxel_dynamic_state_[coord]; // default-constructed (static, no history) if new
    if (state.has_previous_spread) {
      // Strict growth only -- no margin, per the user's explicit choice ("basta che sia cresciuto"):
      // any increase, however small, reclassifies as dynamic; anything else (shrunk or unchanged)
      // reclassifies as static, so an object that has moved away is detected again automatically.
      state.is_dynamic = spread > state.last_spread;
    }
    // First-ever observation (no previous spread to compare against): leave is_dynamic at its
    // default-constructed false -- a voxel is never flagged dynamic on the strength of one sample.
    state.last_spread = spread;
    state.has_previous_spread = true;
  }
  // Prune entries for voxels no longer present in window_aggregate_ at all (evicted from the window
  // entirely) -- otherwise this map would grow without bound as the platform moves through the
  // environment, same maintenance philosophy as evictions_since_last_release_ above.
  for (auto it = voxel_dynamic_state_.begin(); it != voxel_dynamic_state_.end();) {
    if (window_aggregate_.find(it->first) == window_aggregate_.end()) {
      it = voxel_dynamic_state_.erase(it);
    } else {
      ++it;
    }
  }
}

bool MultiScanWindow::is_voxel_dynamic(const Eigen::Vector3i& coord) const {
  const auto it = voxel_dynamic_state_.find(coord);
  return it != voxel_dynamic_state_.end() && it->second.is_dynamic;
}

void MultiScanWindow::set_voxel_cost_intensity_map(
    std::unordered_map<Eigen::Vector3i, float, cio_lio::map::VoxelHash> new_map) {
  voxel_cost_intensity_ = std::move(new_map);
}

float MultiScanWindow::voxel_cost_intensity(const Eigen::Vector3i& coord) const {
  const auto it = voxel_cost_intensity_.find(coord);
  return it != voxel_cost_intensity_.end() ? it->second : 0.5F;
}

} // namespace cio_lio::core
