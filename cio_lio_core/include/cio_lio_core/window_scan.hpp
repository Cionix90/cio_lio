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
#include <vector>

namespace cio_lio::core {

/** Task 50: one downsampled point of a WindowScan, tracked individually (replacing Task 47's
 *  per-scan-per-voxel VoxelLocalStats binning) so the windowed optimizer's residual is computed
 *  per-point against the window's single shared accumulator (MultiScanWindow::window_aggregate_),
 *  matching the DMSA-SLAM reference design (see Task 50's TASK.md entry for the full comparison and
 *  the math agreed with the user before implementation). `local` is immutable for as long as the
 *  scan is in the window (downsampled points never change once a scan is pushed). `world_coord` is
 *  the WORLD-frame voxel coordinate this point is CURRENTLY contributing to inside
 *  window_aggregate_ -- computed at bin/rebin time under the scan's pose *at that moment*
 *  (WindowScan::binned_pose), not recomputed every inner GN iteration: the same staleness bound
 *  Task 47's rebin_threshold/cumulative_delta mechanism has always provided, now applied at
 *  per-point granularity instead of per-voxel-mean granularity. */
struct ScanPoint {
  Eigen::Vector3d local;
  Eigen::Vector3i world_coord;
};

/** Task 47, Subtask 1/3/3f (Task 50: per-point, not per-voxel): one scan's state inside the sliding
 *  window. `points` is populated once at bin_scan_points() (scan entry) and never has entries
 *  added/removed for the rest of the scan's lifetime in the window -- only each entry's
 *  `world_coord` changes, at a rebin event (see MultiScanWindow::rebin_stale_scans()). The optimizer
 *  reads `points` directly (each entry IS a residual target lookup key + the point itself), never
 *  revisiting raw scan data after the initial bin_scan_points() call. */
struct WindowScan {
  /** Current pose estimate -- the windowed optimizer's per-scan variable. */
  Sophus::SE3d pose;

  /** Subtask 3b: mean distance of this scan's points from the sensor origin, computed once at
   *  bin_scan_points() time. Weights the rotational contribution to cumulative_delta -- a point far
   *  from the sensor moves more, for the same rotation, than one close to it. */
  double r_avg = 0.0;

  /** Subtask 3b/3c: accumulated estimate (in meters) of the average point displacement since the
   *  last (re-)binning, reset to 0 there. Compared against rebin_threshold to decide when a point's
   *  world_coord assignment has gone stale enough to warrant recomputing. */
  double cumulative_delta = 0.0;

  /** Subtask 3c/3e: threshold (meters) cumulative_delta must exceed before a re-bin is triggered.
   *  Set by set_rebin_threshold(), tighter for recently-window-joined scans. */
  double rebin_threshold = 0.0;

  /** Task 50 IMU-factor follow-up: the IMU-preintegrated relative transform from this scan's
   *  immediate TEMPORAL predecessor (the scan pushed into the window immediately before this one --
   *  NOT necessarily its current window neighbor, if the predecessor has since been evicted) to this
   *  scan, i.e. `predecessor_pose_at_push_time.inverse() * this_scan_predicted_pose`. Computed ONCE
   *  by WindowedLIO::register_scan() (reusing the SAME integrate_dense() call already used for the
   *  scan's initial pose prediction) and set at push time -- never recomputed afterward, same
   *  "computed once, read many times" pattern as r_avg. Used by solve_window() to build a per-outer-
   *  iteration IMU regularization factor pulling this scan and its temporal predecessor toward
   *  mutual IMU-consistency (see windowed_optimizer.hpp's ImuRotationFactor / the IMU translation
   *  terms folded into the ordinary residual-term list) -- the continuous, per-window-pose-pair
   *  factor the DMSA-SLAM reference design has and this codebase's windowed solver previously
   *  lacked entirely (Task 49's comparison finding). Only meaningful if has_imu_factor is true. */
  Sophus::SE3d imu_relative_to_predecessor;

  /** False only for the very first scan ever pushed into the window (WindowedLIO's bootstrap path,
   *  which has no predecessor to preintegrate against) -- true for every other scan. */
  bool has_imu_factor = false;

  /** Task 50: this scan's downsampled points (local/sensor frame), each carrying its current
   *  contribution coordinate into the window's shared accumulator (MultiScanWindow::
   *  window_aggregate_). Owned directly (no ring-buffer indirection needed -- Task 47's
   *  raw_points_ring_/WindowScan::raw_points pointer are gone, since there is no more separate
   *  per-scan local voxel binning step to point back to). Reserved/reused across the scan's
   *  lifetime, never reallocated per-iteration. */
  std::vector<ScanPoint> points;

  /** This scan's pose at the moment `points[].world_coord` was last (re)computed -- i.e. the pose
   *  under which every point's CURRENT contribution to window_aggregate_ was actually added. Not
   *  read by the optimizer directly; needed by MultiScanWindow::remove_scan_points_from_aggregate()
   *  to correctly leave-one-out exactly what was added (never a fresher recomputation, which would
   *  violate leave_one_out()'s algebraic-inverse precondition), and kept for diagnostics/tests
   *  asserting the staleness bound. */
  Sophus::SE3d binned_pose;

  // TEMP DEBUG (Task 50 follow-up investigation): stable identifier assigned once by
  // MultiScanWindow::push_scan(), constant for this physical scan's entire residency in the window
  // -- lets an offline pass reconstruct one scan's own pose trajectory across multiple
  // register_scan() calls (a scan's `age` in the window shifts by one at every call, so age alone
  // can't be used to track it). Remove once root-caused.
  size_t debug_scan_id = 0;
};

/** Subtask 1 (Task 50: per-point, no per-scan voxel binning): copies local_points into scan.points
 *  and computes r_avg, resetting cumulative_delta to 0. Called exactly ONCE per scan, when it enters
 *  the window -- local_points are already deskewed/downsampled by the caller. Does NOT touch
 *  MultiScanWindow::window_aggregate_ or assign world_coord -- that's
 *  MultiScanWindow::add_scan_points_to_aggregate()'s job, since it requires the shared accumulator
 *  this free function deliberately has no access to (keeps window_scan.hpp's free functions pure
 *  per-scan, no window-level state). */
void bin_scan_points(WindowScan& scan, const cio_lio::map::Vector3dVector& local_points);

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
