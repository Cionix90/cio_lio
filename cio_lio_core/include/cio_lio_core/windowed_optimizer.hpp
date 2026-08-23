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

/** Task 50: one POINT's fixed residual term for the duration of one outer iteration's inner GN loop
 *  (replaces Task 47's per-VOXEL-MEAN ResidualTerm). `point_local` is this point's coordinate in its
 *  scan's local frame (re-transformed to world at the scan's *current* pose every inner step);
 *  `target_mean`/`target_information` are the window+map fused Gaussian's world-frame mean and
 *  (normalized, inverted) covariance for this point's voxel, held fixed across all inner iterations
 *  (Decision 3). Self-inclusive by design (Option A, agreed with the user, matching the DMSA-SLAM
 *  reference implementation exactly): target_mean/target_information are computed from the fused
 *  Gaussian INCLUDING this point's own contribution -- there is deliberately no leave-one-out
 *  subtraction at the residual level (unlike Task 47's per-scan-voxel-mean design). leave_one_out()
 *  (voxel_map_stats.hpp) is still used elsewhere, but only for window_aggregate_ maintenance
 *  (MultiScanWindow::remove_scan_points_from_aggregate()), never to build this target. */
struct ResidualTerm {
  Eigen::Vector3d point_local;
  Eigen::Vector3d target_mean;
  Eigen::Matrix3d target_information;
};

/** Task 50 IMU-factor follow-up: one scan's rotation-only IMU regularization term for the current
 *  outer iteration -- pulls scan.pose.so3() toward target_rotation (a neighbor's CURRENT rotation
 *  composed with the IMU-preintegrated relative rotation between them, both fixed for this outer
 *  iteration's inner loop, same "fixed target, current pose" pattern ResidualTerm uses). Kept
 *  separate from ResidualTerm rather than shoehorned into its point-residual shape, since a pure
 *  rotation residual's Jacobian is structurally different (see accumulate_imu_rotation_factor()).
 *  The matching translation half of the same factor IS representable as an ordinary ResidualTerm
 *  (point_local=Zero -- a "virtual point" at the scan's own sensor origin, target_mean = the
 *  neighbor-implied predicted world position) and is folded directly into the same per-scan
 *  translation-term list solve_window() builds, not tracked separately here. */
struct ImuRotationFactor {
  Sophus::SO3d target_rotation;
  /** Isotropic weight (rad^-2-equivalent), NOT divided by point count when accumulated into H/b --
   *  see WindowedOptimizerConfig::imu_rotation_weight's doc comment for why this term is
   *  deliberately kept undiluted, unlike the point-vs-map residual average. */
  double weight = 0.0;
};

/** Task 47, Subtask 6 (Decision 3: block-diagonal with outer re-fusion, not full off-diagonal
 *  H_ij -- see the implementation plan for the justification). */
struct WindowedOptimizerConfig {
  /** Outer loop: re-fuses targets from the current window_aggregate_/map state, then runs one capped
   *  inner GN solve per scan against those fixed targets. */
  size_t max_outer_iterations = 10;
  /** Inner loop: per-scan Gauss-Newton steps against this outer iteration's fixed targets. */
  size_t max_inner_iterations_per_scan = 5;
  /** Shared threshold for two independent stopping checks in the inner GN loop
   *  (solve_scan_inner_loop): (a) the step norm itself (same convergence-test convention as
   *  LIO::Config::convergence_criterion), and (b) the RELATIVE reduction in the scan's own total
   *  weighted residual cost from one inner iteration to the next (standard LM practice, same
   *  convention as e.g. Ceres's function_tolerance) -- added because a small step does not always
   *  mean a converged alignment: a structurally weak gradient (e.g. Task 50's self-inclusive
   *  residual, where a point sharing a voxel with few other contributors has little left to correct
   *  against) can also produce a small step far from any meaningful minimum. The outer loop still
   *  only checks the step-norm form of this threshold. Default raised from 1e-5 (a step-norm-only
   *  value) to 1e-4 when the cost-based check was added -- 1e-4 is a standard relative-cost
   *  tolerance (dimensionless), not comparable in magnitude to the old pure step-norm threshold. */
  double convergence_criterion = 1e-4;
  /** Levenberg-Marquardt-style fixed damping added to H's diagonal before each inner-loop solve
   *  (H += damping * I). A fixed, unconditional damping term is the plain, unglamorous fix for
   *  occasional poorly-conditioned per-scan systems (e.g. a fast-moving scan sharing few voxels with
   *  the rest of the window early in its lifetime); an adaptive (trust-region-style) schedule is a
   *  natural follow-up if this proves too conservative on well-conditioned scans. */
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
   *  max_outer_iterations x max_inner_iterations_per_scan repetitions within one call. */
  double max_total_pose_delta = 2.0;
  /** Task 47 perf refactor: if a point's window+map fused evidence has a total point count below
   *  this, that point is excluded from the optimization entirely for this outer iteration -- cheaper
   *  (skips information_from_gaussian() work for low-evidence voxels) and a simple floor on how
   *  little evidence a residual can be built from. Default of 2 is a conservative floor; raise it for
   *  real, denser sensor data where a stricter filter is beneficial. */
  int min_points_per_voxel = 2;
  /** Task 50 IMU-factor follow-up: isotropic weight for the IMU-preintegrated relative-TRANSLATION
   *  regularization term between a scan and each of its temporal window neighbors (see
   *  WindowScan::imu_relative_to_predecessor). Matches DMSA-SLAM's reference design (Task 49's
   *  comparison finding): the windowed optimizer previously had NO residual gradient independent of
   *  the self-referential point-vs-shared-map term, which Task 50's own real-bag investigation found
   *  produces near-zero per-scan corrections (~1-2mm over a scan's entire window residency) because
   *  a point sharing a voxel with few other contributors has structurally little left to correct
   *  against, regardless of LM damping or the stopping criterion (both directly tested and ruled
   *  out). Deliberately NOT divided by the point-residual count when accumulated into H/b (see
   *  solve_scan_inner_loop()) -- averaging it the same way would reintroduce exactly the dilution-by-
   *  point-count problem this factor exists to counteract. 0.0 (default) disables the IMU factor
   *  entirely, reproducing pre-this-change behavior exactly -- must be set explicitly to enable it,
   *  since its correct weight is not yet empirically tuned. */
  double imu_translation_weight = 0.0;
  /** Task 50 IMU-factor follow-up: isotropic weight (rad^-2-equivalent) for the matching
   *  relative-ROTATION regularization term -- see imu_translation_weight's doc comment (same
   *  rationale, same "0.0 disables" default, same "not divided by point count" treatment) and
   *  ImuRotationFactor's doc comment for the residual/Jacobian shape. */
  double imu_rotation_weight = 0.0;
  /** Task 50 follow-up experiment (user-requested, 2026-08-22): when true (default, matches
   *  pre-existing behavior exactly), the point-vs-map residual terms' H/b contribution is divided by
   *  the scan's own total point-term count before damping is added -- meaning a densely-populated
   *  voxel (many points, from many window scans, sharing that voxel) is diluted down to the SAME
   *  per-term weight as a sparse one, since every point in the scan shares the same divisor. Compared
   *  directly against the real DMSA-SLAM reference implementation
   *  (github.com/davidskdds/DMSA_LiDAR_SLAM): DMSA's own cost function builds ONE scalar residual PER
   *  VOXEL/CLUSTER (not diluted by the scan's total point count -- a dense voxel's own internal
   *  scatter contributes proportionally more to the overall cost, a sparse voxel's less), never an
   *  average over all points in the scan. When this flag is false, H/b skip the division entirely --
   *  closer to DMSA's un-diluted weighting philosophy, while keeping this implementation's existing
   *  per-POINT (not per-voxel-cluster) residual granularity (a more invasive change to switch to
   *  per-cluster scalars was considered and deliberately deferred, see Task 50's TASK.md entry).
   *  Motivated directly by Task 50's own finding that the diluted (default) weighting produces a
   *  near-zero per-scan LIDAR correction (~1-2mm measured on real bag data, independent of LM damping
   *  or the stopping criterion, both tested and ruled out separately) -- suspected to be, at least in
   *  part, an artifact of this dilution rather than only the self-inclusive (no leave-one-out)
   *  residual target itself. */
  bool dilute_point_residual_by_count = true;
  /** Task 52 (dynamic-object voxel filtering, user-requested 2026-08-22): when true, a point whose
   *  voxel is currently classified dynamic (MultiScanWindow::is_voxel_dynamic(), based on that
   *  voxel's window_aggregate_ spread having strictly grown since the previous register_scan() call --
   *  see update_dynamic_voxel_state()'s doc comment) is skipped entirely when building this outer
   *  iteration's residual terms: no ResidualTerm is built for it, so it contributes nothing to H/b and
   *  cannot pull the scan's pose toward a moving object's transient position. Classification itself
   *  (update_dynamic_voxel_state()) always runs regardless of this flag -- only whether the
   *  classification is ACTED on here is gated. 0.0-equivalent default (false) reproduces pre-this-
   *  change behavior exactly: every voxel with enough points is usable, matching min_points_per_voxel's
   *  own "opt-in filter" precedent. */
  bool filter_dynamic_voxels = false;
  /** Follow-up investigation (2026-08-23, user-requested): when true, a persistent-map lookup
   *  (BonxaiLocalMap::get_voxel_aggregate()) that finds nothing at the point's EXACT voxel falls back
   *  to the same 27-cell (26 neighbors + itself) search the scan-to-map path's
   *  get_closest_neighbor() already uses, instead of leaving that point with no map anchor at all.
   *  Root-caused directly: a larger `window_size` makes solve_window() rely proportionally more on
   *  the window's own (self-referential, not-yet-map-validated) evidence -- once ANY pose error
   *  (even a fraction of a voxel) creeps in, the exact-voxel lookup starts landing on coordinates the
   *  map has never actually visited, silently starving that point's residual of its map anchor and
   *  letting the whole window drift on mutually-reinforcing-but-wrong evidence, a vicious cycle that
   *  measurably compounds (see the investigation's [DBG-MAPANCHOR] finding: the map-anchored point
   *  fraction collapsed from ~89% to ~12% once window_size=15 started diverging on real InnerCity1
   *  data). The exact-voxel check always runs first and is skipped (cheapest, most common case) if it
   *  already finds something -- the neighbor fallback only costs anything when that first lookup is
   *  empty. Default false reproduces pre-this-change behavior exactly (hard single-voxel lookup, no
   *  fallback), matching every other experimental knob's "opt-in" precedent in this file. */
  bool search_map_neighbors_if_empty = false;
  /** Follow-up investigation (2026-08-23, user-requested): when true, solve_scan_inner_loop() never
   *  applies a Gauss-Newton step without first VERIFYING it actually reduces this scan's own total
   *  residual cost -- a DMSA-style backtracking line search (try the full step, then progressively
   *  halved fractions down to a small floor, accepting the first one that helps; reject the step
   *  entirely if none do). Compared directly against the real DMSA-SLAM reference implementation
   *  (github.com/davidskdds/DMSA_LiDAR_SLAM, DmsaOptimizer.h's adaptiveStepSize()): DMSA NEVER
   *  applies a raw GN step without this check, precisely because a fixed LM damping constant alone
   *  cannot guarantee every step improves the objective -- this codebase's pre-existing behavior
   *  (false) applies the raw step unconditionally (subject only to max_step_norm's magnitude cap),
   *  only checking cost AFTERWARD to decide whether to keep iterating, never to decide whether to
   *  keep the step just taken. Root-caused as a likely contributor to real, measured `window_size`
   *  instability (window_size=15 diverges catastrophically on InnerCity1 while window_size=5 stays
   *  stable, even though the raw per-point information magnitude does NOT grow with window_size --
   *  see the investigation's [DBG-INFOSCALE] finding ruling that hypothesis out): more scans
   *  updating in the same outer iteration against partially-stale shared targets (Jacobi-style,
   *  block-diagonal, uncoupled -- see solve_window()'s own Decision 3 note) makes an occasional
   *  cost-increasing step more likely as window_size grows, and nothing currently catches it before
   *  it's applied. Default false reproduces pre-this-change behavior exactly. */
  bool cost_verified_line_search = false;
};

/** Follow-up investigation (2026-08-22)/Task 53 follow-up: accumulates one point-vs-target residual
 *  term's contribution into a scan's own 6x6 H / 6x1 b (RIGHT/body-frame perturbation Jacobian,
 *  J = [R, -R*hat(point_local)] -- see the .cpp definition's doc comment for the full derivation and
 *  root-cause). Exposed (not file-local) so Stage A of the two-stage alternating optimizer
 *  (stage_a_alignment.cpp) can reuse it verbatim for its own per-scan quad-term accumulation,
 *  instead of duplicating the Jacobian. */
void accumulate_residual_term(const ResidualTerm& term, const Sophus::SE3d& pose, Eigen::Matrix6d& H,
                              Eigen::Vector6d& b);

/** Task 50 IMU-factor follow-up/Task 53 follow-up: rotation-only IMU regularization counterpart of
 *  accumulate_residual_term() -- see the .cpp definition's doc comment for the residual/Jacobian
 *  shape. Exposed for the same reason as accumulate_residual_term() above. */
void accumulate_imu_rotation_factor(const ImuRotationFactor& factor, const Sophus::SE3d& pose, Eigen::Matrix6d& H,
                                    Eigen::Vector6d& b);

/** Task 50 (replaces Task 47's compute_residual_term_for_voxel()): the per-point fuse/gate decision,
 *  extracted into a small, directly-unit-testable free function -- costs nothing at runtime inside
 *  solve_window()'s hot loop (the compiler inlines it back). fused_all = window_total (+
 *  map_aggregate, if the persistent map has evidence there too) is this point's voxel's "everyone,
 *  including this point" evidence -- self-inclusive by design (Option A), no leave-one-out. If that's
 *  too sparse (min_points_per_voxel), there's nothing to register this point against. */
std::optional<ResidualTerm> compute_residual_term_for_point(const Eigen::Vector3d& point_local,
                                                             const cio_lio::map::VoxelGaussian& window_total,
                                                             const std::optional<cio_lio::map::VoxelGaussian>& map_aggregate,
                                                             int min_points_per_voxel);

/** Task 53 follow-up (prerequisite plumbing for the two-stage alternating window/map optimizer):
 *  extracted from solve_window()'s per-outer-iteration IMU-factor-construction step so Stage A can
 *  reuse it verbatim instead of duplicating the logic. Builds scan `i`'s IMU regularization terms
 *  against its temporal predecessor/successor (`scans[i-1]`/`scans[i+1]`, whichever are in-window
 *  and have `has_imu_factor` set), using each neighbor's pose from `poses_before_outer` (fixed for
 *  the current outer iteration, same Gauss-Seidel "fixed target, current pose" treatment the
 *  point-vs-map residuals already use). Clears `translation_terms`/`rotation_factors` first,
 *  matching solve_window()'s existing per-outer-iteration refresh behavior -- a scan with no
 *  in-window IMU-linked neighbor this call ends up with both empty, not stale entries from a
 *  previous iteration. */
void build_imu_factors_for_scan(size_t i, const std::deque<WindowScan>& scans,
                                const std::vector<Sophus::SE3d>& poses_before_outer,
                                double imu_translation_weight, double imu_rotation_weight,
                                std::vector<ResidualTerm>& translation_terms,
                                std::vector<ImuRotationFactor>& rotation_factors);

/** Runs the windowed joint registration: for each outer iteration, derives every touched voxel's
 *  fused (window + persistent map, self-inclusive) target from window.window_aggregate() (the
 *  window's own incrementally-maintained per-voxel sum, built directly from every in-window point --
 *  see MultiScanWindow's doc comments) and the persistent map's own existing aggregate there if any
 *  (window.persistent_map().get_voxel_aggregate(), cached once per solve_window() call -- anchors
 *  the window to previously-evicted scans' accumulated evidence, not just to itself), then solves
 *  each scan's pose independently and in parallel (TBB) against its own points' fixed targets
 *  (Subtask 6), accumulates each step's cumulative_delta (Subtask 3b), and re-bins any scan that's
 *  gone stale (Subtask 3) before the next outer iteration -- rebinning also refreshes that scan's
 *  points' world_coord and folds the change into window.window_aggregate(). A scan with too few
 *  residual points this outer iteration is left at its current pose for that iteration. Task 50
 *  IMU-factor follow-up: when imu_translation_weight/imu_rotation_weight are nonzero, also builds
 *  (fresh, every outer iteration -- see the note above per_scan_imu_translation_terms in the .cpp)
 *  an IMU regularization factor pulling each scan toward IMU-preintegrated consistency with its
 *  temporal window neighbors, matching the DMSA-SLAM reference design's continuous inter-pose IMU
 *  factor (see Task 49's comparison finding) -- both weights default to 0.0 (factor disabled),
 *  reproducing pre-this-change behavior exactly. No-op if the window is empty. */
void solve_window(MultiScanWindow& window, const WindowedOptimizerConfig& config);

} // namespace cio_lio::core
