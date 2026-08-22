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
#include "cio_lio_core/window_scan.hpp"
#include "cio_lio_map/bonxai_local_map.hpp"
#include "cio_lio_map/covariance_informed_cell.hpp"
#include <deque>
#include <unordered_map>

namespace cio_lio::core {

/** Task 47, Subtask 5: owns the sliding window of WindowScans and drives their entry/exit against
 *  the shared persistent map. Deliberately IMU-agnostic -- push_scan() takes an already-predicted
 *  initial pose from the caller (WindowedLIO, via imu_preintegration.hpp's predict_absolute()),
 *  keeping IMU integration and window/map bookkeeping decoupled, same separation of concerns as the
 *  existing LIO class keeps between imu_preintegration.hpp and lio.cpp. */
class MultiScanWindow {
public:
  /** Task 47 perf refactor: voxel_size is no longer an independent constructor parameter -- this
   *  window derives it directly from persistent_map.voxel_size() (see BonxaiLocalMap::voxel_size()'s
   *  doc comment), so there is a single source of truth instead of two independently-stored doubles
   *  that previously happened to match only because WindowedLIO's constructor fed both from the same
   *  config field. */
  MultiScanWindow(cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& persistent_map,
                  size_t window_size);

  /** Subtask 5's entry path: bins raw_points (Subtask 1) and appends a new WindowScan at
   *  predicted_pose. raw_points is moved into this window's own backing ring buffer -- the
   *  resulting WindowScan::raw_points pointer stays valid for as long as this scan remains in the
   *  window (std::deque guarantees element-address stability across push_back()/pop_front()). Also
   *  re-derives every scan's rebin_threshold for its new age (Subtask 3e). */
  void push_scan(cio_lio::map::Vector3dVector raw_points, const Sophus::SE3d& predicted_pose);

  /** Subtask 5's exit path: if the window now holds more than window_size scans, permanently fuses
   *  the oldest one's local_stats into the persistent map (transform_to_world() +
   *  BonxaiLocalMap::merge_voxel_aggregate() per voxel -- no leave-one-out, this is a permanent
   *  commit, not a residual target), then drops it from the window. Formal Schur-complement
   *  marginalization of the departing pose is explicitly NOT performed here (Decision 3 in the
   *  implementation plan: the block-diagonal solver never builds cross-scan Hessian information in
   *  the first place, so there is nothing to marginalize away -- a plain drop is exact under that
   *  simplification, not an approximation on top of it). No-op if the window isn't over capacity. */
  void pop_oldest_if_full();

  /** Subtask 3: re-bins every scan whose cumulative_delta has exceeded its rebin_threshold.
   *  Returns true if at least one scan was actually re-binned (i.e. world_cache/window_aggregate()
   *  changed) -- Task 48 perf investigation found that solve_window()'s per-outer-iteration
   *  fuse/leave-one-out step (previously always re-run) produces byte-for-byte the same result as
   *  the prior outer iteration whenever nothing here changed (the common case, ~79% of outer
   *  iterations on real data), so the caller uses this to skip that otherwise-redundant ~58% of
   *  solve_window()'s total cost. */
  bool rebin_stale_scans();

  // TEMP DEBUG (Task 48, Phase 4): cumulative count of individual scan re-bin events, summed
  // across every rebin_stale_scans() call -- never reset internally, the caller (e.g.
  // windowed_online_node.cpp) reads-and-resets it once per register_scan() call to correlate
  // per-scan rebin activity against wall-clock cost / RPE. Remove once root-caused.
  size_t debug_cumulative_rebins = 0;

  // TEMP DEBUG (Task 49): cumulative count of pop_oldest_if_full() evictions where
  // kMaxPlausibleNeighborGapMeters rejected the departing scan's fusion into the persistent map.
  // Never reset internally. Used to test whether the guard fires at all near a full-bag divergence
  // onset, or whether a bad pose evades it entirely (a smoothly-diverging drift can keep every
  // single scan-to-scan gap under the threshold even as cumulative error grows large). Remove once
  // root-caused.
  size_t debug_implausible_evictions = 0;

  std::deque<WindowScan>& scans() { return scans_; }
  const std::deque<WindowScan>& scans() const { return scans_; }
  size_t size() const { return scans_.size(); }
  size_t window_size() const { return window_size_; }
  double voxel_size() const { return persistent_map_.voxel_size(); }
  /** Read access to the persistent map, so the windowed optimizer can fold its existing knowledge
   *  of a voxel into a fresh fuse() alongside the window's own scan contributions (Subtask 4). */
  const cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& persistent_map() const {
    return persistent_map_;
  }

  /** Task 47 perf refactor: read access to the window's own (map-EXCLUDED) per-voxel Gaussian sum,
   *  in the same WORLD-frame coordinate space as the persistent map and every scan's world_cache --
   *  the incrementally-maintained replacement for solve_window()'s old per-call scratch voxel_table.
   *  Invariant: at all times, equals fuse() of every currently-in-window scan's world_cache (modulo
   *  periodic-resync floating-point drift, see kResyncEveryNScans) -- NEVER rebuilt from raw points
   *  on the hot path, only updated by merge_gaussians()/leave_one_out() folds. */
  const std::unordered_map<Eigen::Vector3i, cio_lio::map::VoxelGaussian, cio_lio::map::VoxelHash>&
  window_aggregate() const {
    return window_aggregate_;
  }

private:
  /** Subtask 3e: re-derives rebin_threshold for every scan currently in the window, from its
   *  current age (0 == most recently pushed). Called after every push/pop, since every scan's age
   *  shifts by one. */
  void refresh_rebin_thresholds();

  /** Task 47 perf refactor: folds scan's world_cache into window_aggregate_ (merge_gaussians per
   *  voxel). Called when a scan enters the window and after a rebin refreshes its world_cache. */
  void add_to_aggregate(const WindowScan& scan);
  /** Task 47 perf refactor: the algebraic inverse of add_to_aggregate() (leave_one_out per voxel).
   *  Called before a scan's world_cache is refreshed at a rebin, and when a scan is evicted --
   *  always against the scan's CURRENT (still-cached) world_cache, never a freshly-recomputed one,
   *  or the subtraction would not exactly undo what was previously added (see pop_oldest_if_full()'s
   *  and rebin_stale_scans()' own comments on this invariant). Erases a voxel's entry entirely
   *  (rather than leaving a dead zero-count one) if this scan was its sole contributor. */
  void subtract_from_aggregate(const WindowScan& scan);
  /** Task 47 perf refactor: discards window_aggregate_ and rebuilds it from scratch by re-fusing
   *  every currently-in-window scan's (already-cached, already-exact) world_cache -- cheap
   *  (O(window_size x voxels/scan), not O(raw points)) insurance against the floating-point drift
   *  repeated incremental leave_one_out() subtraction can accumulate over a long add/remove chain
   *  (worst case: catastrophic cancellation when a removed contribution dominates the total). Called
   *  every kResyncEveryNScans pushes -- same maintenance philosophy as
   *  kReleaseMemoryEveryNEvictions below, not a new one. */
  void resync_window_aggregate();

  cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& persistent_map_;
  std::deque<WindowScan> scans_;
  std::deque<cio_lio::map::Vector3dVector> raw_points_ring_;
  size_t window_size_;
  std::unordered_map<Eigen::Vector3i, cio_lio::map::VoxelGaussian, cio_lio::map::VoxelHash> window_aggregate_;
  unsigned int scans_since_last_resync_ = 0;
  static constexpr unsigned int kResyncEveryNScans = 50;
  /** Task 47 bugfix: BonxaiLocalMap::update() (the existing scan-to-map LIO's path) always follows
   *  add_points() with remove_points_far_from_location() and a periodic release_unused_memory() --
   *  merge_voxel_aggregate() (this window's own path into the same map) does neither on its own, so
   *  pop_oldest_if_full() must do it explicitly, or the persistent map grows without bound (observed
   *  directly: 10+ GB RSS within a few minutes of real bag playback before this fix). Same
   *  kReleaseMemoryEveryNUpdates=50 cadence as BonxaiLocalMap's own internal counter. */
  unsigned int evictions_since_last_release_ = 0;
  static constexpr unsigned int kReleaseMemoryEveryNEvictions = 50;
};

} // namespace cio_lio::core
