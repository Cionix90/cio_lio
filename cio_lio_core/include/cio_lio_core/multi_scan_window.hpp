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
#include "cio_lio_core/window_scan.hpp"
#include "cio_lio_map/bonxai_local_map.hpp"
#include "cio_lio_map/covariance_informed_cell.hpp"
#include <deque>

namespace cio_lio::core {

/** Task 47, Subtask 5: owns the sliding window of WindowScans and drives their entry/exit against
 *  the shared persistent map. Deliberately IMU-agnostic -- push_scan() takes an already-predicted
 *  initial pose from the caller (WindowedLIO, via imu_preintegration.hpp's predict_absolute()),
 *  keeping IMU integration and window/map bookkeeping decoupled, same separation of concerns as the
 *  existing LIO class keeps between imu_preintegration.hpp and lio.cpp. */
class MultiScanWindow {
public:
  MultiScanWindow(cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& persistent_map,
                  size_t window_size, double voxel_size);

  /** Subtask 5's entry path: bins raw_points (Subtask 1) and appends a new WindowScan at
   *  predicted_pose. raw_points is moved into this window's own backing ring buffer -- the
   *  resulting WindowScan::raw_points pointer stays valid for as long as this scan remains in the
   *  window (std::deque guarantees element-address stability across push_back()/pop_front()). Also
   *  re-derives every scan's rebin_threshold for its new age (Subtask 3e). */
  void push_scan(cio_lio::map::Vector3dVector raw_points, const Sophus::SE3d& predicted_pose);

  /** Subtask 5's exit path: if the window now holds more than window_size scans, permanently fuses
   *  the oldest one's local_stats into the persistent map (transform_to_world() +
   *  BonxaiLocalMap::merge_voxel_aggregate() per voxel -- no leave-one-out, this is a permanent
   *  commit, not a residual target), then drops it from the window. Formal Schur-complement
   *  marginalization of the departing pose is explicitly NOT performed here (Decision 3 in the
   *  implementation plan: the block-diagonal solver never builds cross-scan Hessian information in
   *  the first place, so there is nothing to marginalize away -- a plain drop is exact under that
   *  simplification, not an approximation on top of it). No-op if the window isn't over capacity. */
  void pop_oldest_if_full();

  /** Subtask 3: re-bins every scan whose cumulative_delta has exceeded its rebin_threshold. */
  void rebin_stale_scans();

  std::deque<WindowScan>& scans() { return scans_; }
  const std::deque<WindowScan>& scans() const { return scans_; }
  size_t size() const { return scans_.size(); }
  size_t window_size() const { return window_size_; }
  double voxel_size() const { return voxel_size_; }
  /** Read access to the persistent map, so the windowed optimizer can fold its existing knowledge
   *  of a voxel into a fresh fuse() alongside the window's own scan contributions (Subtask 4). */
  const cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& persistent_map() const {
    return persistent_map_;
  }

private:
  /** Subtask 3e: re-derives rebin_threshold for every scan currently in the window, from its
   *  current age (0 == most recently pushed). Called after every push/pop, since every scan's age
   *  shifts by one. */
  void refresh_rebin_thresholds();

  cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& persistent_map_;
  std::deque<WindowScan> scans_;
  std::deque<cio_lio::map::Vector3dVector> raw_points_ring_;
  size_t window_size_;
  double voxel_size_;
  /** Task 47 bugfix: BonxaiLocalMap::update() (the existing scan-to-map LIO's path) always follows
   *  add_points() with remove_points_far_from_location() and a periodic release_unused_memory() --
   *  merge_voxel_aggregate() (this window's own path into the same map) does neither on its own, so
   *  pop_oldest_if_full() must do it explicitly, or the persistent map grows without bound (observed
   *  directly: 10+ GB RSS within a few minutes of real bag playback before this fix). Same
   *  kReleaseMemoryEveryNUpdates=50 cadence as BonxaiLocalMap's own internal counter. */
  unsigned int evictions_since_last_release_ = 0;
  static constexpr unsigned int kReleaseMemoryEveryNEvictions = 50;
};

} // namespace cio_lio::core
