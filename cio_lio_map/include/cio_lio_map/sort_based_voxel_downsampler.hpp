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
#include "cio_lio_map/sorted_voxel_index.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
#include <cstdint>
#include <functional>

namespace cio_lio::map {

/**
 * Parallel, sort-based voxel downsampler (Task 30 Option 3, fully implementing Task 21's design):
 * packs a 63-bit voxel key per point, sorts the (key, index) pairs so same-voxel points become
 * contiguous, then reduces each contiguous run in parallel fixed-size blocks via a single shared
 * atomic output-offset counter -- no concurrent hash map, no per-point lock. The pack/sort/run
 * scaffolding itself lives in SortedVoxelIndex (shared with BonxaiLocalMap::add_points_sorted).
 * Modeled on gtsam_points::voxelgrid_sampling, but deliberately keeps "closest point to voxel
 * center" semantics (matching voxel_down_sample) instead of averaging, so switching downsamplers
 * is a pure performance change, not an accuracy one.
 */
// ReduceStrategy is defined in voxel_down_sample.hpp (already included above) and shared by every
// downsampler in this package.

class SortBasedVoxelDownsampler {
public:
  /** @param num_threads Only used to size the initial scratch-buffer reservation; actual TBB
   *  parallelism is governed by the process-wide tbb::global_control set up by LIO's constructor. */
  explicit SortBasedVoxelDownsampler(int num_threads);

  /** Drop-in replacement for the free-function voxel_down_sample(frame, voxel_size). */
  Vector3dVector downsample(const Vector3dVector& frame, double voxel_size,
                             ReduceStrategy strategy = ReduceStrategy::ClosestToCenter);

  /** Task 33: deskew-before-downsample variant, for callers that haven't deskewed `frame` yet
   *  (Config::downsample_before_deskew composed with use_sort_based_downsampler). Deskews each
   *  surviving voxel's representative point (using its own original timestamp) right when it's
   *  selected, inside the same parallel for_each_run visitor that already runs the reduction --
   *  mirrors HierarchicalScanIndexer's timestamp-carrying compute() overload. `relative_pose`
   *  should already fold in the scan-to-scan motion inverse, same convention as that overload. */
  Vector3dVector downsample(const Vector3dVector& frame, const TimestampVector& timestamps, double voxel_size,
                             const std::function<Sophus::SE3d(Nsec)>& relative_pose,
                             ReduceStrategy strategy = ReduceStrategy::FirstWins);

private:
  int _num_threads;

  /** Reused across calls, grown (never shrunk) to the largest frame size seen so far, to avoid a
   *  fresh heap allocation for the (key, index) working array on every scan. */
  SortedVoxelIndex _index;
};

} // namespace cio_lio::map
