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
#include "cio_lio_map/util.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
#include <functional>
#include <unordered_map>
#include <vector>

namespace cio_lio::map {

/** Output of DecoupledScanIndexer::compute(): both consumers' inputs, derived from one shared base
 *  pass instead of two independent full passes over the input frame. */
struct DecoupledPreprocessResult {
  /** Real observed points, one per occupied ICP-resolution voxel. */
  Vector3dVector keypoints;
  /** Level 1's own output -- one representative (already-deskewed) point per occupied
   *  preprocess-voxel, always populated. Denser than keypoints whenever icp_voxel_multiplier > 1,
   *  so it's a genuinely richer map input than keypoints while staying far cheaper than raw points
   *  -- see LIO::Config::use_decoupled_downsampling, which feeds this directly into
   *  BonxaiLocalMap::update()'s existing per-point incremental path. */
  Vector3dVector fine_points;
  /** Wall-clock cost of the last compute() by step (Task 58): base pass, deskew of the fine
   *  representatives, ICP regroup, output copy; plus the occupied voxels at both resolutions. */
  struct Timing {
    double base_ms = 0.0;
    double deskew_ms = 0.0;
    double regroup_ms = 0.0;
    double output_ms = 0.0;
    std::size_t fine_voxels = 0;
    std::size_t icp_voxels = 0;
  };
  Timing timing;
};

/**
 * Replaces two independent full-O(n) passes over a scan (ICP-keypoint downsampling and a
 * genuinely denser map input) with one shared base pass at a finer "preprocess" resolution, plus
 * one cheap O(P) regroup (P = number of occupied preprocess-voxels, P << n) that derives the ICP
 * keypoints from that single base pass -- the map input is the base pass's own output
 * (fine_points), used as-is.
 *
 * Implemented with a plain std::unordered_map, single serial pass -- the same hash-map,
 * single-pass pattern BonxaiLocalMap already uses for the map's own voxel insertion, and the one
 * the plain hash-map downsampler (voxel_down_sample()) already uses -- both demonstrably
 * competitive-to-faster than any sort-based scheme tried in this codebase at real per-scan data
 * sizes, because it does genuinely less total work (O(n)/O(p) hash inserts, zero sort
 * comparisons, zero TBB task-dispatch overhead) rather than trading serial work for (at this
 * scale, often not-recouped) parallelism. This class is therefore intentionally serial.
 *
 * Why the fine (preprocess-resolution) level still exists, even though ICP only consumes a
 * coarser regroup of it: deskewing needs a per-point pose, but computing one for every raw point
 * is exactly the cost Task 30 eliminated. Picking one representative point (and its timestamp)
 * per small fine voxel, deskewing *that*, and only then regrouping to ICP resolution keeps
 * deskewing cheap while still applying a *tight* locally-constant-motion approximation (small
 * fine voxel = small time span = small pose error from using one pose for every point that
 * shared it) -- collapsing straight to ICP resolution without this intermediate step would force
 * choosing between deskewing every raw point (expensive) or deskewing a whole coarse voxel's
 * worth of points, spanning more time, with one pose (a much cruder approximation).
 *
 * Precondition: scan_voxel_size (ICP) == preprocess_voxel_size * icp_voxel_multiplier, a positive
 * integer. The base pass and the regroup happen entirely within the input frame's own frame
 * (before any pose transform) -- nested axis-aligned grids sharing the same origin are exactly
 * related by integer floor-division (see voxel_multiplier_math.hpp), regardless of frame.
 *
 * ReduceStrategy composition asymmetry: FirstWins composes *exactly*: ties are broken by
 * comparing representative_original_index explicitly (never by hash-map iteration/bucket order,
 * which is unspecified and unrelated to scan order) -- the keypoint this produces is bit-identical
 * to what a single flat FirstWins pass at ICP resolution would produce. ClosestToCenter does *not*
 * compose exactly: the point closest to its preprocess-voxel's center is not necessarily the point
 * closest to the coarser ICP-voxel's center -- still always a real observed point, but an
 * additional approximation on top of everything else here. FirstWins is recommended for this
 * reason.
 */
class DecoupledScanIndexer {
public:
  explicit DecoupledScanIndexer();

  DecoupledPreprocessResult compute(const Vector3dVector& frame, double preprocess_voxel_size,
                                    int icp_voxel_multiplier, ReduceStrategy strategy = ReduceStrategy::FirstWins);

  /** Deskew-after-downsample variant of compute(), for callers that haven't deskewed `frame` yet.
   *  Applies `relative_pose(timestamps[i])` to each finest preprocess-voxel's representative point
   *  once the base pass has *fully* determined it (ClosestToCenter's winner can change until every
   *  point has been seen, so deskewing happens in a second pass over the fine map, not during
   *  insertion) -- see the class doc comment for why this fine-grained deskew reference point still
   *  matters. The regroup (ICP-side representative-point pick) then runs unchanged on this
   *  already-deskewed intermediate output. `relative_pose` should already fold in the scan-to-scan
   *  motion inverse, i.e. be exactly what a caller would pass as one argument to `pose * point` in
   *  deskew_scan's own per-point loop -- this class stays agnostic of how that composition is
   *  built. */
  DecoupledPreprocessResult compute(const Vector3dVector& frame, const TimestampVector& timestamps,
                                    double preprocess_voxel_size, int icp_voxel_multiplier,
                                    const std::function<Sophus::SE3d(Nsec)>& relative_pose,
                                    ReduceStrategy strategy = ReduceStrategy::FirstWins);

private:
  DecoupledPreprocessResult compute_impl(const Vector3dVector& frame, double preprocess_voxel_size,
                                         int icp_voxel_multiplier, ReduceStrategy strategy,
                                         const TimestampVector* timestamps,
                                         const std::function<Sophus::SE3d(Nsec)>* relative_pose);

  /** Shared value type for both the fine (base-pass) and ICP-regroup hash maps -- both are "pick one
   *  representative point among several candidates sharing a voxel" problems, just at different
   *  resolutions and different candidate sets (raw points vs. fine-voxel representatives). */
  struct RepresentativeEntry {
    Eigen::Vector3d representative_point = Eigen::Vector3d::Zero();
    /** Index into the *original* `frame` passed to compute() -- needed so FirstWins tie-breaking at
     *  the ICP regroup level still reflects true scan order, since hash-map iteration order is
     *  unspecified and unrelated to it. */
    uint32_t representative_original_index = 0;
    /** Only meaningful for ReduceStrategy::ClosestToCenter -- squared distance from
     *  representative_point to its voxel's center, cached so a later candidate can be compared
     *  against it without recomputing. */
    double sq_dist_to_center = 0.0;
  };

  /** Level 1 (base pass, O(n)): one entry per occupied preprocess-voxel. Reused across compute()
   *  calls (cleared, never shrunk) to avoid a fresh bucket-array allocation every scan. */
  std::unordered_map<Eigen::Vector3i, RepresentativeEntry, VoxelHash> _fine_map;
  /** Level 2 (ICP regroup, O(p)): one entry per occupied ICP-voxel, built from _fine_map's values. */
  std::unordered_map<Eigen::Vector3i, RepresentativeEntry, VoxelHash> _icp_map;
  /** Deskew pose per distinct timestamp (ns) of the current scan (Task 58). */
  std::unordered_map<Nsec::rep, Sophus::SE3d> m_pose_cache;
};

} // namespace cio_lio::map
