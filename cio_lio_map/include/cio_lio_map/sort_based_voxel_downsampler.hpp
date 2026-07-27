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
#include "cio_lio_map/voxel_down_sample.hpp"
#include <cstdint>
#include <utility>
#include <vector>

namespace cio_lio::map {

/**
 * Parallel, sort-based voxel downsampler (Task 30 Option 3, fully implementing Task 21's design):
 * packs a 63-bit voxel key per point, tbb::parallel_sort's the (key, index) pairs so same-voxel
 * points become contiguous, then reduces each contiguous run in parallel fixed-size blocks via a
 * single shared atomic output-offset counter -- no concurrent hash map, no per-point lock. Modeled
 * on gtsam_points::voxelgrid_sampling, but deliberately keeps "closest point to voxel center"
 * semantics (matching voxel_down_sample) instead of averaging, so switching downsamplers is a pure
 * performance change, not an accuracy one.
 */
/** Which representative point to keep per voxel run once points are grouped by voxel key. */
enum class ReduceStrategy {
  /** Keep the point closest to the voxel's geometric center (original semantics, matches
   *  voxel_down_sample). Requires computing a squared distance for every point in the run. */
  ClosestToCenter,
  /** Keep whichever point is encountered first in the (arbitrary, pre-sort) input order for that
   *  voxel -- cheaper, skips the distance computation entirely. The reduction ratio (how many
   *  voxels survive) is identical to ClosestToCenter; only which point represents each voxel
   *  differs. */
  FirstWins,
};

class SortBasedVoxelDownsampler {
public:
  /** @param num_threads Only used to size the initial scratch-buffer reservation; actual TBB
   *  parallelism is governed by the process-wide tbb::global_control set up by LIO's constructor. */
  explicit SortBasedVoxelDownsampler(int num_threads);

  /** Drop-in replacement for the free-function voxel_down_sample(frame, voxel_size). */
  Vector3dVector downsample(const Vector3dVector& frame, double voxel_size,
                             ReduceStrategy strategy = ReduceStrategy::ClosestToCenter);

private:
  /** Below this input size, run a plain serial loop instead of dispatching to TBB (avoids
   *  parallel-overhead regressions on already-small clouds). Matches gtsam_points' serial-fallback
   *  threshold for its quick-sort helper. */
  static constexpr size_t SERIAL_FALLBACK_THRESHOLD = 1024;

  /** Points processed per reduce block; a voxel run that spans a block boundary is fully handled by
   *  the block containing its first element. */
  static constexpr size_t BLOCK_SIZE = 1024;

  int _num_threads;

  /** Reused across calls, grown (never shrunk) to the largest frame size seen so far, to avoid a
   *  fresh heap allocation for the (key, index) working array on every scan. */
  std::vector<std::pair<uint64_t, uint32_t>> _key_index_scratch;
};

} // namespace cio_lio::map
