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
#include "cio_lio_core/alternating_optimizer.hpp"
#include "cio_lio_core/imu_preintegration.hpp"
#include "cio_lio_core/multi_scan_window.hpp"
#include "cio_lio_core/windowed_optimizer.hpp"
#include <mutex>

namespace cio_lio::core {

/** Task 47: multi-scan-to-map registration on a sliding window (DMSA-style, persistent map) --
 *  a new, additional registration mode alongside LIO's existing single-scan-to-map algorithm, not
 *  a replacement for it (see the implementation plan's Context section). Mirrors LIO's public
 *  surface (Config, add_imu_measurement, register_scan) so it is a structurally consistent
 *  alternative, but is intentionally simpler in scope: no config.initialization_phase/IMU-bias
 *  bootstrap, no debug topics, no decoupled-downsampling pipeline, no ICP-rejection pose-delta
 *  gating -- only what's needed to drive the windowed algorithm end to end and be benchmarkable
 *  ("questo task copre esclusivamente l'architettura core", per the task's own scope). */
class WindowedLIO {
public:
  struct Config {
    /** Enable per-point scan deskewing via the dense IMU trajectory (same mechanism LIO uses). */
    bool deskew = true;
    /** Voxel resolution (m) -- shared by the persistent map, the window's per-scan local binning,
     *  and window-voxel lookups (Subtask 1-6 all assume one consistent resolution). */
    double voxel_size = 1.0;
    /** Voxel-downsample resolution (m) applied to each incoming scan before it enters the window. */
    double scan_voxel_size = 1.0;
    double max_range = 100.0;
    double min_range = 1.0;
    bool use_first_wins_reduce = true;
    double deskew_time_bucket_eps = 0.001;
    bool single_cell_search = true;

    /** Number of scans jointly optimized in the sliding window (Subtask 5). */
    size_t window_size = 5;
    /** Windowed solver config (Subtask 6, Decision 3) -- outer re-fusion / per-scan inner GN caps. */
    size_t max_outer_iterations = 10;
    size_t max_inner_iterations_per_scan = 5;
    /** See WindowedOptimizerConfig::convergence_criterion's doc comment -- a shared threshold for
     *  both the inner loop's step-norm AND relative-cost-reduction stopping checks. */
    double convergence_criterion = 1e-4;
    /** See WindowedOptimizerConfig::min_points_per_voxel's doc comment. */
    int min_points_per_voxel = 2;
    /** See WindowedOptimizerConfig::imu_translation_weight's/imu_rotation_weight's doc comments --
     *  both 0.0 by default (IMU factor disabled). */
    double imu_translation_weight = 0.0;
    double imu_rotation_weight = 0.0;
    /** Task 51 validation experiment: when true (default, matches pre-existing behavior exactly),
     *  register_scan()'s one-time bootstrap estimates initial gyroscope/accelerometer bias and
     *  gravity direction from the IMU samples accumulated before the first LiDAR scan, under an
     *  explicit "platform is static during this interval" assumption (see the bootstrap block's own
     *  doc comment). When false, that estimation is skipped entirely -- imu_bias stays zero and
     *  lidar_state.pose's orientation stays raw identity, exactly matching LIO::bootstrap_first_scan()
     *  with config.initialization_phase=false. Added to test whether InnerCity1/Marketplace1's
     *  catastrophic full-bag divergence (Task 51) is caused by this bootstrap silently absorbing real
     *  platform motion (not sensor bias) into a permanent bias estimate when the static assumption is
     *  false for those bags' recordings -- NOT a recommended permanent setting on its own (see Task
     *  51's "what to do" step 2: disabling this unconditionally reintroduces the real-sensor-bias
     *  problem this estimation was originally added to fix). */
    bool estimate_initial_bias = true;
    /** See WindowedOptimizerConfig::dilute_point_residual_by_count's doc comment -- default true
     *  matches pre-existing behavior exactly. */
    bool dilute_point_residual_by_count = true;
    /** Gates TWO independent uses of the dynamic/static voxel classification when true (see
     *  WindowedOptimizerConfig::filter_dynamic_voxels's doc comment for the first): (1) the
     *  point-vs-map residual terms, as before, AND (2) MultiScanWindow::pop_oldest_if_full()'s
     *  persistent-map fusion -- a departing point whose voxel is classified dynamic at the moment it
     *  exits the window is never fused into the persistent map (see that method's doc comment).
     *  Classification itself (MultiScanWindow::update_dynamic_voxel_state()) always runs regardless
     *  of this flag. Default false reproduces pre-this-change behavior exactly on both fronts. */
    bool filter_dynamic_voxels = false;
    /** See WindowedOptimizerConfig::search_map_neighbors_if_empty's doc comment -- default false
     *  matches pre-existing behavior exactly (hard single-voxel map lookup, no neighbor fallback). */
    bool search_map_neighbors_if_empty = false;
    /** See WindowedOptimizerConfig::cost_verified_line_search's doc comment -- default false matches
     *  pre-existing behavior exactly (raw GN step applied unconditionally). */
    bool cost_verified_line_search = false;
    /** See WindowedOptimizerConfig::levenberg_marquardt_damping's doc comment -- Task 48: this and
     *  the two knobs below were never previously exposed outside their WindowedOptimizerConfig
     *  hardcoded default, all tuned reactively during the original real-time divergence debugging.
     *  Exposed now to re-tune them once the real root cause (per-scan cost, not solver damping) is
     *  under control -- a lower value may recover local tracking precision (RPE) without
     *  reintroducing the instability it was raised to fix. */
    double levenberg_marquardt_damping = 200.0;
    /** See WindowedOptimizerConfig::max_step_norm's doc comment. */
    double max_step_norm = 1.0;
    /** See WindowedOptimizerConfig::max_total_pose_delta's doc comment. */
    double max_total_pose_delta = 2.0;

    /** Same safety-valve philosophy as LIO::Config::max_pose_delta: after solve_window(), if the
     *  newly-pushed scan's converged pose has moved further than this from its IMU-predicted
     *  initial guess, the update is rejected and the scan falls back to the prediction instead --
     *  applied here (unlike LIO) because a bad windowed-solver result can permanently corrupt the
     *  shared persistent map on the next eviction, not just this one scan's own pose. */
    double max_pose_delta = 1.0;

    /** Task 53 (two-stage alternating window/map optimizer): when true, register_scan() calls
     *  optimize_window_alternating() instead of the existing single-stage solve_window() --
     *  independently selectable so the two optimizers can be A/B compared on the same real-bag
     *  data (the user's explicit request when this task was scoped), not a replacement. Default
     *  false reproduces pre-this-change behavior exactly. */
    bool use_alternating_optimizer = false;
    /** See AlternatingOptimizerConfig::min_contributors's doc comment (compute_stage_a()'s
     *  leave-one-out replacement guard). Only used when use_alternating_optimizer is true. */
    int alternating_min_contributors = 2;
    /** See AlternatingOptimizerConfig::min_map_points's doc comment (compute_stage_b()'s
     *  persistent-map evidence floor). Only used when use_alternating_optimizer is true. */
    int alternating_min_map_points = 5;
    /** See AlternatingOptimizerConfig's doc comment -- oscillation-mitigation LM damping
     *  multiplier step/cap. Only used when use_alternating_optimizer is true. */
    double alternating_damping_multiplier_step = 2.0;
    double alternating_max_damping_multiplier = 32.0;
  };

  Config config;

  /** Persistent map -- receives scans as they're evicted from the window (Subtask 5), and is
   *  consulted (not just written to) by the windowed optimizer's fusion step (Subtask 4). */
  cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell> map;

  /** Sliding window of jointly-optimized scans. */
  MultiScanWindow window;

  /** Current best pose/velocity estimate -- the most recently registered scan's converged state,
   *  same State type and update convention (tangent-space finite difference over dt) LIO's own
   *  lidar_state uses, so downstream consumers (e.g. a ROS node) can treat it identically. */
  cio_lio::map::State lidar_state;

  explicit WindowedLIO(const Config& config_);

  /** Thread-safe (see _imu_buffer_mutex): briefly locked, cheap (a single push_back). Safe to call
   *  from a different thread than register_scan(), which the windowed solve's cost (jointly
   *  optimizing up to window_size scans, materially more expensive per call than LIO's single-scan
   *  ICP) makes far more likely to matter in practice than for LIO -- a caller whose LiDAR callback
   *  runs register_scan() inline on the same single-threaded executor as its IMU callback will
   *  starve IMU processing during a slow solve, corrupting the velocity/pose finite-difference used
   *  for the *next* scan's IMU-predicted initial guess (observed directly: this was a real,
   *  previously-undiagnosed cause of runaway pose divergence on real bag data, not a bug in the
   *  fusion/solver math itself -- see windowed_online_node.cpp's worker-thread split, the fix). */
  void add_imu_measurement(const cio_lio::map::ImuControl& base_imu);
  void add_imu_measurement(const Sophus::SE3d& extrinsic_imu2base, const cio_lio::map::ImuControl& raw_imu);

  /** Registers one LiDAR scan: preprocesses (clip/downsample/deskew), predicts its initial pose via
   *  IMU preintegration, pushes it into the window, runs the windowed solve, evicts the oldest scan
   *  into the persistent map if the window is now over capacity, and updates lidar_state. Returns
   *  the deskewed/clipped/downsampled scan (same contract as LIO::register_scan()).
   *
   *  Only the brief snapshot-and-reset of the accumulated IMU samples (at the very start) takes
   *  _imu_buffer_mutex -- the rest (preprocessing, the windowed solve) runs unlocked, so a
   *  concurrent add_imu_measurement() from another thread is never blocked for longer than that
   *  copy. Like LIO::preprocess()/align_and_update(), NOT safe to call concurrently with itself --
   *  a caller with a dedicated worker thread for scans (see windowed_online_node.cpp) must still
   *  invoke this strictly one call at a time, in scan order. */
  cio_lio::map::Vector3dVector register_scan(const cio_lio::map::Vector3dVector& scan,
                                             const cio_lio::map::TimestampVector& timestamps);

private:
  bool _bootstrapped = false;
  std::mutex _imu_buffer_mutex;
  ImuSampleBuffer imu_sample_buffer;
  DenseTrajectoryBuffer dense_traj_buffer;
  /** Zero-initialized, unestimated -- this iteration has no IMU-bias initialization phase (LIO's
   *  config.initialization_phase equivalent), consistent with the reduced scope noted above. */
  cio_lio::map::ImuBias imu_bias;

  /** Task 53: persists across register_scan() calls, exactly like the rest of this class's running
   *  state -- see AlternatingOptimizerState's doc comment for why window_transform is a
   *  reporting/diagnostic accumulator only. Only touched when config.use_alternating_optimizer is
   *  true. */
  AlternatingOptimizerState alternating_state_;
};

} // namespace cio_lio::core
