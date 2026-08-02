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
#include "cio_lio_map/sort_based_voxel_downsampler.hpp"
#include "cio_lio_map/sorted_voxel_index.hpp"
#include "cio_lio_map/util.hpp"
#include "cio_lio_map/voxel_gaussian_aggregator.hpp"
#include <functional>
#include <vector>

namespace cio_lio::map {

/** Output of HierarchicalScanIndexer::compute(): both consumers' inputs, derived from one shared
 *  base pass instead of two independent full passes over the input frame. */
struct HierarchicalPreprocessResult {
  /** Real observed points, one per occupied ICP-resolution voxel -- drop-in replacement for
   *  SortBasedVoxelDownsampler's/voxel_down_sample's output, same ReduceStrategy semantics. */
  Vector3dVector keypoints;
  /** Per-occupied-map-resolution-voxel Gaussians, still in the input frame's own frame (no
   *  transform applied) -- drop-in replacement for VoxelGaussianAggregator::compute()'s output. */
  std::vector<VoxelGaussian> map_input_gaussians;
};

/**
 * Replaces two independent full-O(n) passes over a scan (ICP-keypoint downsampling +
 * per-scan-voxel Gaussian aggregation for map input, see VoxelGaussianAggregator) with one shared
 * base pass at a finer "preprocess" resolution, plus two cheap O(P) regroups (P = number of
 * occupied preprocess-voxels, P << n) that derive the ICP keypoints and the map-input Gaussians
 * from that single base pass -- reusing SortedVoxelIndex three times (once per level: base pass,
 * ICP-side regroup, map-side regroup), each as its own persistent instance (SortedVoxelIndex::build()
 * mutates scratch state in place, so the three levels cannot share one instance, same reasoning as
 * BonxaiLocalMap's separate map_index_/gaussian_index_ members).
 *
 * Precondition: voxel_size (map) == preprocess_voxel_size * map_voxel_multiplier and
 * scan_voxel_size (ICP) == preprocess_voxel_size * icp_voxel_multiplier, both positive integer
 * multipliers, independent of each other. The base pass, and both regroups, happen entirely within
 * the input frame's own frame (before any pose transform) -- nested axis-aligned grids sharing the
 * same origin are exactly related by integer floor-division (see voxel_multiplier_math.hpp),
 * regardless of frame; this has nothing to do with, and does not revisit, the separate
 * rotation-approximation caveat that applies later, when a map_input_gaussians entry is eventually
 * transformed into map frame and inserted (see BonxaiLocalMap::update_with_gaussians()).
 *
 * ReduceStrategy composition asymmetry (see also sort_based_voxel_downsampler.hpp):
 * - FirstWins composes *exactly*: since ties are broken by original point index at every level
 *   (explicitly, not by relying on SortedVoxelIndex's own (key, array-position) tie-break, which
 *   would be wrong at the two regroup levels -- there "array position" means position in the
 *   intermediate per-preprocess-voxel array, not the original point index), the keypoint this
 *   produces is bit-identical to what a single flat FirstWins pass at ICP resolution would produce.
 * - ClosestToCenter does *not* compose exactly: the point closest to its preprocess-voxel's center
 *   is not necessarily the point closest to the coarser ICP-voxel's center. Still always a real
 *   observed point, but an additional approximation on top of everything else here -- small for
 *   modest multipliers, but real. FirstWins is recommended for this reason when using the
 *   hierarchical path specifically.
 * - The map-side regroup has no such asymmetry: Gaussian combination (merge_gaussians()) is
 *   associative and commutative regardless of grouping order, so it is always exact.
 */
class HierarchicalScanIndexer {
public:
  /** @param num_threads Only used to size initial scratch reservations; actual TBB parallelism is
   *  governed by the process-wide tbb::global_control set up by LIO's constructor. */
  explicit HierarchicalScanIndexer(int num_threads);

  HierarchicalPreprocessResult compute(const Vector3dVector& frame, double preprocess_voxel_size,
                                       int map_voxel_multiplier, int icp_voxel_multiplier,
                                       ReduceStrategy strategy = ReduceStrategy::FirstWins);

  /** Task 32: deskew-before-downsample variant of compute(), for callers that haven't deskewed
   *  `frame` yet (Config::downsample_before_deskew). Applies `relative_pose(timestamps[i])` to each
   *  finest preprocess-voxel's representative point and raw Gaussian (via transform_gaussian(), O(1)
   *  per cell) immediately after the base pass builds it, *before* either coarser regroup runs --
   *  deskewing at preprocess-voxel granularity is a tighter locally-constant-motion approximation
   *  than deskewing at the coarser ICP-voxel granularity the non-hierarchical
   *  downsample_before_deskew path already relies on. Both regroups (ICP-side representative-point
   *  pick, map-side merge_gaussians()) then run unchanged on this already-deskewed intermediate
   *  output. `relative_pose` should already fold in the scan-to-scan motion inverse, i.e. be exactly
   *  what a caller would pass as one argument to `pose * point` in deskew_scan's own per-point loop --
   *  this class stays agnostic of how that composition is built. */
  HierarchicalPreprocessResult compute(const Vector3dVector& frame, const TimestampVector& timestamps,
                                       double preprocess_voxel_size, int map_voxel_multiplier,
                                       int icp_voxel_multiplier,
                                       const std::function<Sophus::SE3d(Nsec)>& relative_pose,
                                       ReduceStrategy strategy = ReduceStrategy::FirstWins);

private:
  HierarchicalPreprocessResult compute_impl(const Vector3dVector& frame, double preprocess_voxel_size,
                                            int map_voxel_multiplier, int icp_voxel_multiplier,
                                            ReduceStrategy strategy, const TimestampVector* timestamps,
                                            const std::function<Sophus::SE3d(Nsec)>* relative_pose);

  struct PreprocessVoxelEntry {
    Eigen::Vector3i fine_voxel = Eigen::Vector3i::Zero();
    VoxelGaussian gaussian;
    Eigen::Vector3d representative_point = Eigen::Vector3d::Zero();
    /** Index into the *original* `frame` passed to compute(), not into _preprocess_entries --
     *  needed so FirstWins tie-breaking at the coarser regroup levels still reflects true scan
     *  order, since position in _preprocess_entries has no relation to original point order
     *  (SortedVoxelIndex::for_each_run's parallel output-slot claiming is order-agnostic). */
    uint32_t representative_original_index = 0;
  };

  int _num_threads;
  SortedVoxelIndex _base_index;
  SortedVoxelIndex _icp_regroup_index;
  SortedVoxelIndex _map_regroup_index;
  /** Reused across compute() calls, grown (never shrunk). */
  std::vector<PreprocessVoxelEntry> _preprocess_entries;
};

} // namespace cio_lio::map
