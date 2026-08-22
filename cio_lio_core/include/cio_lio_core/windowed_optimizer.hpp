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
#include "cio_lio_core/multi_scan_window.hpp"
#include <optional>

namespace cio_lio::core {

/** One scan's fixed residual term for the duration of one outer iteration's inner GN loop:
 *  mean_local is this scan's own voxel mean in its local frame (re-transformed to world at the
 *  scan's *current* pose every inner step); target_mean/target_information are the leave-one-out
 *  fused Gaussian's world-frame mean and (normalized, inverted) covariance, held fixed across all
 *  inner iterations (Decision 3). */
struct ResidualTerm {
  Eigen::Vector3d mean_local;
  Eigen::Vector3d target_mean;
  Eigen::Matrix3d target_information;
};

/** Task 47, Subtask 6 (Decision 3: block-diagonal with outer re-fusion, not full off-diagonal
 *  H_ij -- see the implementation plan for the justification). */
struct WindowedOptimizerConfig {
  /** Outer loop: re-fuses leave-one-out targets from the current poses, then runs one capped inner
   *  GN solve per scan against those fixed targets. */
  size_t max_outer_iterations = 10;
  /** Inner loop: per-scan Gauss-Newton steps against this outer iteration's fixed leave-one-out
   *  targets. */
  size_t max_inner_iterations_per_scan = 5;
  /** Both loops stop early once every scan's step norm drops below this (same convergence-test
   *  convention as LIO::Config::convergence_criterion). */
  double convergence_criterion = 1e-5;
  /** Levenberg-Marquardt-style fixed damping added to H's diagonal before each inner-loop solve
   *  (H += damping * I). Voxel-level residuals give each scan far fewer, coarser constraints than
   *  LIO's per-point ICP (hundreds of points vs. tens of voxels), so H can be poorly conditioned
   *  early in a window's lifetime (e.g. a fast-moving scan sharing few voxels with the rest of the
   *  window) -- undamped Gauss-Newton can then take a huge, technically-finite step that
   *  kMinResidualTermsForSolve/the NaN check below don't catch, and since this scan's local_stats
   *  eventually get permanently fused into the persistent map on eviction, one bad step corrupts
   *  the map irrecoverably (observed directly: real-bag odometry diverging to ~10^20-scale poses
   *  with no crash and no NaN). A fixed, unconditional damping term is the plain, unglamorous fix;
   *  an adaptive (trust-region-style) schedule is a natural follow-up if this proves too
   *  conservative on well-conditioned scans. */
  double levenberg_marquardt_damping = 200.0;
  /** Hard backstop: a single inner-loop step larger than this (meters-equivalent, translation +
   *  rotation combined via the same Vector6d norm LIO::icp() itself checks against
   *  convergence_criterion) is rejected outright rather than applied -- same "reject an implausible
   *  jump" spirit as LIO::Config::max_pose_delta, applied per-step instead of only once per scan,
   *  since a single divergent outer iteration is enough to permanently corrupt the persistent map
   *  on the next eviction. */
  double max_step_norm = 1.0;
  /** A second, broader backstop on top of max_step_norm: after every outer iteration, any scan
   *  whose pose has moved further than this from where it stood at the *start* of this
   *  solve_window() call is reverted to that starting pose (both its position and
   *  cumulative_delta/rebin bookkeeping). max_step_norm alone bounds a single inner-loop step, but
   *  many small-but-nonzero *finite* steps can still compound into a large, wrong pose over
   *  max_outer_iterations x max_inner_iterations_per_scan repetitions within one call -- observed
   *  directly on real (non-synthetic) bag data as multi-order-of-magnitude divergence even with
   *  max_step_norm and levenberg_marquardt_damping both in place, for scans *other* than the one
   *  WindowedLIO's own max_pose_delta check happens to look at (every scan in the window is
   *  updated each outer iteration, not just the newest one). */
  double max_total_pose_delta = 2.0;
  /** Task 47 perf refactor: after leave-one-out fusion at a voxel, if the resulting evidence's
   *  total point count is below this, that voxel is excluded from the optimization entirely for
   *  the scan(s) in question -- cheaper (skips leave_one_out()/information_from_gaussian() work
   *  for low-evidence voxels) AND more principled than the old "at least 2 contributing scans"
   *  heuristic it replaces, which conflated "enough scans" with "enough points" (a scan can
   *  contribute more than one point to a voxel on real, denser LiDAR data than this repo's
   *  lattice-aligned synthetic test clouds, where each local voxel typically holds exactly one raw
   *  point per scan). Default of 2 is chosen to closely reproduce the old gate on those synthetic
   *  test clouds; raise it for real, denser sensor data where a stricter filter is beneficial. */
  int min_points_per_voxel = 2;
};

/** Task 47 perf refactor: the per-voxel fuse/gate/leave-one-out decision, extracted into a small,
 *  directly-unit-testable free function -- costs nothing at runtime inside solve_window()'s hot
 *  loop (the compiler inlines it back). fused_all = window_total (+ map_aggregate, if the persistent
 *  map has evidence there too, per Subtask 4) is the "everyone including this contributor"
 *  evidence; if that's too sparse (min_points_per_voxel), there's nothing to register against at
 *  all. Otherwise leave_one_out() isolates "everyone else"; if THAT'S too sparse, the correction
 *  target itself isn't trustworthy enough to use, even though fused_all alone was. */
std::optional<ResidualTerm> compute_residual_term_for_voxel(const WorldVoxelCache& cached,
                                                             const cio_lio::map::VoxelGaussian& window_total,
                                                             const std::optional<cio_lio::map::VoxelGaussian>& map_aggregate,
                                                             int min_points_per_voxel);

/** Runs the windowed joint registration: for each outer iteration, derives every touched voxel's
 *  leave-one-out fused target (Subtask 4) from each scan's world_cache (a world-frame projection of
 *  local_stats, refreshed only at bin/rebin time -- see WindowScan::world_cache's doc comment) and
 *  window.window_aggregate() (the window's own incrementally-maintained per-voxel sum, see
 *  MultiScanWindow's doc comments) *and* the persistent map's own existing aggregate there if any
 *  (window.persistent_map().get_voxel_aggregate(), cached once per solve_window() call -- anchors
 *  the window to previously-evicted scans' accumulated evidence, not just to itself), then solves
 *  each scan's pose independently and in parallel (TBB) against its own fixed targets (Subtask 6),
 *  accumulates each step's cumulative_delta (Subtask 3b), and re-bins any scan that's gone stale
 *  (Subtask 3) before the next outer iteration -- rebinning also refreshes that scan's world_cache
 *  and folds the change into window.window_aggregate(). A scan with no residuals this outer
 *  iteration (no other window scan or persistent-map evidence at any of its voxels -- e.g. the very
 *  first scan pushed into an empty window/map) is left at its current pose for that iteration.
 *  No-op if the window is empty. */
void solve_window(MultiScanWindow& window, const WindowedOptimizerConfig& config);

} // namespace cio_lio::core
