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
#include "cio_lio_core/voxel_map_stats.hpp"
#include "cio_lio_map/util.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
#include <sophus/se3.hpp>
#include <unordered_map>

namespace cio_lio::core {

/** Task 47 perf refactor: one voxel's cached WORLD-frame projection of a local_stats entry,
 *  computed by refresh_world_cache() at the scan's pose *at the time of the last bin/rebin event*
 *  (WindowScan::world_cache_pose) -- reused, not recomputed, by every outer iteration of
 *  solve_window() until the next rebin. mean_local is carried alongside purely so the windowed
 *  optimizer doesn't need a second lookup into local_stats to build a residual term. */
struct WorldVoxelCache {
  Eigen::Vector3d mean_local;
  cio_lio::map::VoxelGaussian world;
};

/** Task 47, Subtask 1/3/3f: one scan's state inside the sliding window. `local_stats` is populated
 *  once at bin_scan() and never recomputed again for the rest of the scan's lifetime in the window
 *  (see bin_scan()'s doc comment for why a later rebin event doesn't need to touch it) -- the
 *  optimizer only ever reads it (via world_cache, transformed analytically -- see
 *  voxel_map_stats.hpp's transform_to_world()), never revisiting raw_points after the initial
 *  bin_scan() call. */
struct WindowScan {
  /** Current pose estimate -- the windowed optimizer's per-scan variable. */
  Sophus::SE3d pose;

  /** Subtask 3b: mean distance of raw_points from the sensor origin, computed once at bin_scan()
   *  time. Weights the rotational contribution to cumulative_delta -- a point far from the sensor
   *  moves more, for the same rotation, than one close to it. */
  double r_avg = 0.0;

  /** Subtask 3b/3c: accumulated estimate (in meters) of the average point displacement since the
   *  last (re-)binning, reset to 0 there. Compared against rebin_threshold to decide when
   *  local_stats has gone stale enough to warrant recomputing from raw_points. */
  double cumulative_delta = 0.0;

  /** Subtask 3c/3e: threshold (meters) cumulative_delta must exceed before a re-bin is triggered.
   *  Set by set_rebin_threshold(), tighter for recently-window-joined scans. */
  double rebin_threshold = 0.0;

  /** Subtask 1: per-voxel sufficient statistics in this scan's own local (sensor) frame, keyed by
   *  the same Eigen::Vector3i/VoxelHash scheme voxel_down_sample.hpp/DecoupledScanIndexer already
   *  use elsewhere in this codebase (deliberately not Bonxai's internal coordinate type -- see
   *  Decision 1 in the implementation plan). Reserved/reused across re-binning events via
   *  unordered_map::clear(), never reallocated. */
  std::unordered_map<Eigen::Vector3i, VoxelLocalStats, cio_lio::map::VoxelHash> local_stats;

  /** Subtask 3f: non-owning reference to this scan's raw (already deskewed) points, needed to
   *  re-bin. Backing storage is owned by MultiScanWindow's raw-points ring buffer -- guaranteed to
   *  outlive this WindowScan for as long as it stays in the window. */
  const cio_lio::map::Vector3dVector* raw_points = nullptr;

  /** Task 47 perf refactor: world-frame cache of local_stats, keyed by WORLD-frame voxel
   *  coordinate (the same coordinate space the persistent map's own voxel grid and
   *  MultiScanWindow's window_aggregate use -- see BonxaiLocalMap::voxel_size()'s single-source-of-
   *  truth doc comment). Populated by refresh_world_cache(), called immediately after every
   *  bin_scan() (push and rebin) -- NEVER recomputed mid-solve_window(), unlike a per-outer-
   *  iteration transform_to_world() would be. Staleness is bounded by the SAME
   *  cumulative_delta <= rebin_threshold guarantee bin_scan()/local_stats already rely on. */
  std::unordered_map<Eigen::Vector3i, WorldVoxelCache, cio_lio::map::VoxelHash> world_cache;

  /** This scan's pose at the moment world_cache was last (re)computed -- not read by the
   *  optimizer directly, kept for diagnostics/tests asserting world_cache's staleness bound. */
  Sophus::SE3d world_cache_pose;
};

/** Subtask 1: computes local_stats and r_avg from raw_points in a single O(N) pass, and resets
 *  cumulative_delta to 0. Called exactly ONCE per scan, when it enters the window --
 *  local_stats/r_avg are keyed/computed entirely from raw_points (already-deskewed, immutable for
 *  the scan's lifetime in the window) in that scan's own LOCAL frame at a FIXED voxel_size, so
 *  re-running this on a later rebin event would produce byte-for-byte the same local_stats/r_avg as
 *  before -- pure wasted O(raw points) work (found during the Task 48 perf investigation; this used
 *  to also be called on every rebin event). What actually needs refreshing on a rebin is
 *  refresh_world_cache() below (its WORLD-frame projection, which genuinely depends on the scan's
 *  current, evolving pose) -- see MultiScanWindow::rebin_stale_scans(), which only resets
 *  cumulative_delta directly and calls refresh_world_cache(), not this function. voxel_size must
 *  match the window's/persistent map's own resolution. */
void bin_scan(WindowScan& scan, const cio_lio::map::Vector3dVector& raw_points, double voxel_size);

/** Task 47 perf refactor: (re)computes scan.world_cache and scan.world_cache_pose from
 *  scan.local_stats and scan.pose -- O(number of occupied local voxels), NOT O(raw points) (unlike
 *  bin_scan()). Must be called immediately after every bin_scan() call (both at push_scan() and at
 *  a rebin event) so world_cache's staleness bound stays tied to bin_scan()'s own rebin_threshold
 *  guarantee -- calling it at any other time (e.g. mid-outer-iteration) would silently widen that
 *  bound beyond what needs_rebin()/rebin_threshold were designed to guarantee. voxel_size must
 *  match the window's/persistent map's own resolution. */
void refresh_world_cache(WindowScan& scan, double voxel_size);

/** Subtask 3b: folds one Gauss-Newton step's tangent-space update into cumulative_delta.
 *  dx follows the same Eigen::Vector6d layout Sophus::SE3d::exp() consumes elsewhere in this
 *  codebase ([translation(0:3), rotation(3:6)]) -- dx is the *pre-exponentiated* solver step
 *  (H.ldlt().solve(-b)), not a Sophus::SE3d, so no extra .log() round trip is needed. */
void accumulate_pose_delta(WindowScan& scan, const Eigen::Vector6d& dx);

/** Subtask 3c: whether cumulative_delta has exceeded rebin_threshold. */
bool needs_rebin(const WindowScan& scan);

/** Subtask 3e: sets rebin_threshold using the fixed age-based rule for this iteration -- the
 *  newest kTightThresholdWindowScans scans (by insertion order, age_in_window == 0 being the most
 *  recently added) get a tight voxel_size/4.0 threshold; older scans get that threshold relaxed by
 *  kRelaxedMultiplier. (Adaptive, history-based relaxation, as the task text also permits, is a
 *  documented follow-up, not implemented here.) */
void set_rebin_threshold(WindowScan& scan, double voxel_size, size_t age_in_window);

/** Subtask 3e's fixed-rule constants. */
inline constexpr size_t kTightThresholdWindowScans = 2;
inline constexpr double kRelaxedThresholdMultiplier = 2.0;

} // namespace cio_lio::core
