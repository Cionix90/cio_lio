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
#include <optional>
#include <unordered_map>

namespace cio_lio::core {

/** Task 47, Subtask 5 (Task 50: shared per-point accumulator, not a per-scan-merge one -- see this
 *  class's window_aggregate_ doc comment): owns the sliding window of WindowScans and drives their
 *  entry/exit against the shared persistent map. Deliberately IMU-agnostic -- push_scan() takes an
 *  already-predicted initial pose from the caller (WindowedLIO, via imu_preintegration.hpp's
 *  predict_absolute()), keeping IMU integration and window/map bookkeeping decoupled, same
 *  separation of concerns as the existing LIO class keeps between imu_preintegration.hpp and
 *  lio.cpp. */
class MultiScanWindow {
public:
  /** Task 47 perf refactor: voxel_size is no longer an independent constructor parameter -- this
   *  window derives it directly from persistent_map.voxel_size() (see BonxaiLocalMap::voxel_size()'s
   *  doc comment), so there is a single source of truth instead of two independently-stored doubles
   *  that previously happened to match only because WindowedLIO's constructor fed both from the same
   *  config field. */
  MultiScanWindow(cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& persistent_map,
                  size_t window_size);

  /** Subtask 5's entry path: bins raw_points into scan.points (Task 50: per-point, see
   *  bin_scan_points()) and appends a new WindowScan at predicted_pose, then folds every point
   *  directly into window_aggregate_ at that pose. Also re-derives every scan's rebin_threshold for
   *  its new age (Subtask 3e). `imu_relative_to_predecessor`, if provided, is stored on the new
   *  WindowScan as-is (see its doc comment) for solve_window()'s IMU regularization factor --
   *  omitted (std::nullopt) only for the very first scan ever pushed (WindowedLIO's bootstrap path),
   *  which has no predecessor to preintegrate against. */
  void push_scan(cio_lio::map::Vector3dVector raw_points, const Sophus::SE3d& predicted_pose,
                 std::optional<Sophus::SE3d> imu_relative_to_predecessor = std::nullopt);

  /** Subtask 5's exit path: if the window now holds more than window_size scans, permanently fuses
   *  the oldest one's points into the persistent map (grouped by voxel coordinate, one
   *  BonxaiLocalMap::merge_voxel_aggregate() call per voxel -- no leave-one-out, this is a permanent
   *  commit, not a residual target), then drops it from the window. Formal Schur-complement
   *  marginalization of the departing pose is explicitly NOT performed here (Decision 3 in the
   *  implementation plan: the block-diagonal solver never builds cross-scan Hessian information in
   *  the first place, so there is nothing to marginalize away -- a plain drop is exact under that
   *  simplification, not an approximation on top of it). No-op if the window isn't over capacity.
   *
   *  Task 52 follow-up (user-requested, 2026-08-22): each departing point is effectively "labeled"
   *  dynamic/static by its voxel's classification AT THIS EXACT MOMENT (is_voxel_dynamic(), the
   *  state the voxel happens to be in as the point exits the window -- no separate per-point field is
   *  stored, since this check IS the label). When `filter_dynamic_voxels` is true, a point whose
   *  voxel is currently classified dynamic is excluded from the persistent-map fusion entirely (never
   *  reaches merge_voxel_aggregate()) -- only static-classified points become part of the permanent
   *  map. Classification itself (update_dynamic_voxel_state()) is unaffected by this flag, same as
   *  WindowedOptimizerConfig::filter_dynamic_voxels's residual-side counterpart; default false
   *  reproduces pre-this-change behavior exactly (every departing point is fused, regardless of
   *  classification). */
  void pop_oldest_if_full(bool filter_dynamic_voxels = false);

  /** Subtask 3 (Task 50: per-point re-binning): re-bins every POINT of every scan whose
   *  cumulative_delta has exceeded its rebin_threshold -- removes each of that scan's points from
   *  window_aggregate_ at their old (binned_pose) contribution, recomputes world_coord at the scan's
   *  CURRENT pose, and re-adds. Returns true if at least one scan was actually re-binned (i.e.
   *  window_aggregate() changed) -- Task 48 perf investigation found that solve_window()'s
   *  per-outer-iteration fuse step (previously always re-run) produces byte-for-byte the same result
   *  as the prior outer iteration whenever nothing here changed (the common case, ~79% of outer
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

  // TEMP DEBUG (Task 50 follow-up investigation): next value to assign to a newly-pushed scan's
  // debug_scan_id, incremented every push_scan() call. Remove once root-caused.
  size_t debug_next_scan_id = 0;

  // TEMP DEBUG (Task 52 follow-up): cumulative count of points excluded from persistent-map fusion
  // by pop_oldest_if_full()'s filter_dynamic_voxels gate (only incremented when that argument is
  // true). Never reset internally. Lets an offline pass check whether is_voxel_dynamic() actually
  // fires at all near a specific timestamp of interest (e.g. a previously-investigated shared RPE
  // spike) -- a classifier that never excludes anything there would trivially fail to change
  // anything, a different conclusion from "dynamic objects aren't the cause". Remove once root-caused.
  size_t debug_dynamic_points_excluded_at_eviction = 0;

  /** Task 52 (dynamic voxel filtering): call once per WindowedLIO::register_scan() call, after the
   *  window's state has fully settled for that call (push + solve + eviction), to update every
   *  touched voxel's dynamic/static classification. Compares each voxel's CURRENT "spread" (see
   *  voxel_spread() in multi_scan_window.cpp) in window_aggregate() against its value at the
   *  PREVIOUS call: strictly grown -> classified dynamic; otherwise (shrunk, unchanged, or this is
   *  the voxel's first-ever observation) -> classified static. Deliberately unconditional (not
   *  gated by rebin_threshold/cumulative_delta) -- dynamic-object detection needs a check on every
   *  call, independent of any individual scan's own staleness budget. Runs regardless of whether
   *  WindowedOptimizerConfig::filter_dynamic_voxels is enabled, so the classification history stays
   *  live even while filtering is off (or while a voxel is filtered out) -- per the user's explicit
   *  design: an object that moves away must be detectable again once its old voxel's spread drops
   *  back down, which requires the spread history to keep updating even for already-dynamic voxels. */
  void update_dynamic_voxel_state();

  /** Task 52: whether the voxel at `coord` is currently classified as dynamic (see
   *  update_dynamic_voxel_state()). False for any voxel never classified (e.g. not yet observed, or
   *  below the minimum point count for a meaningful spread estimate) -- "unknown" defaults to
   *  "usable", matching the user's explicit choice not to withhold a voxel just for lack of history. */
  bool is_voxel_dynamic(const Eigen::Vector3i& coord) const;

  // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): bulk-replaces the per-voxel
  // cost-trend intensity map, called once per solve_window() call with every voxel that had a
  // before/after residual-cost comparison this call (see windowed_optimizer.cpp's [DBG-COSTDELTA]
  // block) -- 1.0 for a voxel whose total residual cost DECREASED (the optimizer improved its fit)
  // this call, 0.0 for one that INCREASED, 0.5 for exactly unchanged. Old entries for voxels not
  // touched this call are discarded (bulk replace, not merge) -- this is a per-call snapshot, not an
  // accumulated history like is_voxel_dynamic(). Remove once root-caused.
  void set_voxel_cost_intensity_map(std::unordered_map<Eigen::Vector3i, float, cio_lio::map::VoxelHash> new_map);

  // TEMP DEBUG (follow-up investigation, 2026-08-23, user-requested): this voxel's cost-trend
  // intensity from the most recent set_voxel_cost_intensity_map() call (see its doc comment) --
  // 0.5 (neutral) for any voxel not present in that snapshot. Remove once root-caused.
  float voxel_cost_intensity(const Eigen::Vector3i& coord) const;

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

  /** Task 47 perf refactor (Task 50: now built from individual points, not per-scan voxel means --
   *  see add_scan_points_to_aggregate()): read access to the window's own (map-EXCLUDED) per-voxel
   *  Gaussian sum, in the same WORLD-frame coordinate space as the persistent map -- the single
   *  shared accumulator every in-window scan's points contribute to directly, replacing Task 47's
   *  two-stage per-scan-world_cache-then-merge pipeline. Invariant: at all times, equals the fusion
   *  of every currently-in-window point, each treated as a degenerate (count=1, covariance=0)
   *  Gaussian at its CURRENT contribution coordinate (modulo periodic-resync floating-point drift,
   *  see kResyncEveryNScans) -- NEVER rebuilt from raw points on the hot path, only updated by
   *  merge_gaussians()/leave_one_out() folds. */
  const std::unordered_map<Eigen::Vector3i, cio_lio::map::VoxelGaussian, cio_lio::map::VoxelHash>&
  window_aggregate() const {
    return window_aggregate_;
  }

private:
  /** Subtask 3e: re-derives rebin_threshold for every scan currently in the window, from its
   *  current age (0 == most recently pushed). Called after every push/pop, since every scan's age
   *  shifts by one. */
  void refresh_rebin_thresholds();

  /** Task 50: computes world_coord for every point of `scan` at its CURRENT pose, folds each in as a
   *  degenerate Gaussian (merge_gaussians) into window_aggregate_, and sets scan.binned_pose =
   *  scan.pose. Called when a scan enters the window and, per-point, when a rebin refreshes it. */
  void add_scan_points_to_aggregate(WindowScan& scan);
  /** Task 50: the algebraic inverse of add_scan_points_to_aggregate() (leave_one_out per point) --
   *  removes every point of `scan` from window_aggregate_ using its ALREADY-STORED world_coord and
   *  scan.binned_pose (never a fresh recomputation at the scan's current pose, or the subtraction
   *  would not exactly undo what was previously added -- see pop_oldest_if_full()'s and
   *  rebin_stale_scans()'s own comments on this invariant). Erases a voxel's entry entirely (rather
   *  than leaving a dead zero-count one) if this was its sole remaining point. */
  void remove_scan_points_from_aggregate(const WindowScan& scan);
  /** Task 47 perf refactor: discards window_aggregate_ and rebuilds it from scratch by re-fusing
   *  every currently-in-window scan's points at their already-cached contribution (binned_pose) --
   *  cheap (O(window points), not O(raw points) since points ARE the raw/downsampled data already)
   *  insurance against the floating-point drift repeated incremental leave_one_out() subtraction can
   *  accumulate over a long add/remove chain (worst case: catastrophic cancellation when a removed
   *  contribution dominates the total). Called every kResyncEveryNScans pushes -- same maintenance
   *  philosophy as kReleaseMemoryEveryNEvictions below, not a new one. */
  void resync_window_aggregate();

  cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& persistent_map_;
  std::deque<WindowScan> scans_;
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

  /** Task 52: one voxel's dynamic/static classification history -- see
   *  update_dynamic_voxel_state()'s doc comment for the update rule. */
  struct VoxelDynamicState {
    double last_spread = 0.0;
    bool has_previous_spread = false;
    bool is_dynamic = false;
  };
  std::unordered_map<Eigen::Vector3i, VoxelDynamicState, cio_lio::map::VoxelHash> voxel_dynamic_state_;

  // TEMP DEBUG (follow-up investigation, 2026-08-23): see set_voxel_cost_intensity_map()'s doc
  // comment. Remove once root-caused.
  std::unordered_map<Eigen::Vector3i, float, cio_lio::map::VoxelHash> voxel_cost_intensity_;
};

} // namespace cio_lio::core
