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

#include "cio_lio_core/imu_preintegration.hpp"

namespace cio_lio::core {

/** Interpolates the dense IMU-rate trajectory `traj` at time `t` (seconds): LERP on
 *  translation, SLERP on rotation quaternions, between the two dense-trajectory poses
 *  bracketing `t`. Clamps to the first/last pose if `t` is outside `traj`'s range.
 *  `traj` must not be empty.
 *
 *  Deliberately a binary search (std::upper_bound), not a hand-maintained monotonic
 *  cursor: the existing deskew_scan() (lio.cpp) queries a `relative_pose_at_time`-style
 *  functor once with the scan's end time *before* iterating scan points in whatever
 *  order they arrive in the (downsampled, not timestamp-order-guaranteed) point cloud --
 *  a shared monotonic cursor across that mixed access pattern would silently break. The
 *  dense trajectory is tiny (tens of samples per scan, see
 *  DenseTrajectoryBuffer/ImuSampleBuffer's reserve() sizing), so O(log n) per query is
 *  cheap and this stays a drop-in replacement for the closed-form relative_motion()
 *  functor deskew_scan() and DecoupledScanIndexer::compute() already expect (Nsec ->
 *  Sophus::SE3d, composed by the caller against the scan-start pose). */
Sophus::SE3d interpolate(const DenseTrajectoryBuffer& traj, double t);

} // namespace cio_lio::core
