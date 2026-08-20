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

namespace cio_lio::core {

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
};

/** Runs the windowed joint registration: for each outer iteration, re-derives every touched voxel's
 *  leave-one-out fused target (Subtask 4) from the window's current per-scan local_stats (Subtask
 *  2's analytic transform, never touching raw points) *and* the persistent map's own existing
 *  aggregate there if any (window.persistent_map().get_voxel_aggregate() -- anchors the window to
 *  previously-evicted scans' accumulated evidence, not just to itself), then solves each scan's
 *  pose independently and in parallel (TBB) against its own fixed targets (Subtask 6), accumulates
 *  each step's cumulative_delta (Subtask 3b), and re-bins any scan that's gone stale (Subtask 3)
 *  before the next outer iteration. A scan with no residuals this outer iteration (no other window
 *  scan or persistent-map evidence at any of its voxels -- e.g. the very first scan pushed into an
 *  empty window/map) is left at its current pose for that iteration. No-op if the window is
 *  empty. */
void solve_window(MultiScanWindow& window, const WindowedOptimizerConfig& config);

} // namespace cio_lio::core
