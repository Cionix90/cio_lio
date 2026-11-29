// Copyright (c) 2026 Jacopo Cioni.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
// on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
// the specific language governing permissions and limitations under the License.
//
// This file is derived from RKO-LIO (https://github.com/PRBonn/rko_lio), distributed under the following
// license:
//
// MIT License
//
// Copyright (c) 2025 Meher V.R. Malladi.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include "cio_lio_core/imu_preintegration.hpp"
#include "cio_lio_map/util.hpp"
#include <algorithm>
#include <concepts>
#include <unordered_map>

namespace cio_lio::core {
using cio_lio::map::Nsec;
using cio_lio::map::TimestampVector;
using cio_lio::map::Vector3dVector;

/** Interpolates the dense IMU-rate trajectory `traj` at time `t` (seconds): LERP on
 *  translation, SLERP on rotation quaternions, between the two dense-trajectory poses
 *  bracketing `t`. Clamps to the first/last pose if `t` is outside `traj`'s range.
 *  `traj` must not be empty.
 *
 *  Deliberately a binary search (std::upper_bound), not a hand-maintained monotonic
 *  cursor: deskew_scan() below queries a `relative_pose_at_time`-style functor once with
 *  the scan's end time *before* iterating scan points in whatever order they arrive in
 *  the (downsampled, not timestamp-order-guaranteed) point cloud -- a shared monotonic
 *  cursor across that mixed access pattern would silently break. The dense trajectory is
 *  tiny (tens of samples per scan, see DenseTrajectoryBuffer/ImuSampleBuffer's reserve()
 *  sizing), so O(log n) per query is cheap and this stays a drop-in replacement for the
 *  closed-form relative_motion() functor deskew_scan() and DecoupledScanIndexer::compute()
 *  already expect (Nsec -> Sophus::SE3d, composed by the caller against the scan-start
 *  pose). */
Sophus::SE3d interpolate(const DenseTrajectoryBuffer& traj, double t);

/** Deskews frame by composing, per point, the relative motion (from relative_pose_at_time,
 *  typically interpolate() above bound against a DenseTrajectoryBuffer) between that point's own
 *  timestamp and the scan's end_time. time_bucket_eps_s > 0 (Task 30, Option 2) buckets per-point
 *  timestamps within that epsilon so the expensive relative_pose_at_time() call (a real
 *  Sophus::SE3d::exp()/SLERP) runs once per bucket instead of once per raw point -- mirrors glim's
 *  CloudDeskewing::deskew. Originally private to LIO's own preprocess() pipeline (lio.cpp); moved
 *  here (Task 47) so the windowed multi-scan registration's own per-scan deskewing can reuse it
 *  exactly rather than duplicating it. */
template <typename Functor>
  requires requires(Functor f, Nsec stamp) {
    { f(stamp) } -> std::same_as<Sophus::SE3d>;
  }
Vector3dVector deskew_scan(const Vector3dVector& frame, const TimestampVector& timestamps, const Nsec end_time,
                           const Functor& relative_pose_at_time, const double time_bucket_eps_s = 0.0) {
  const Sophus::SE3d scan_to_scan_motion_inverse = relative_pose_at_time(end_time).inverse();

  if (time_bucket_eps_s <= 0.0) {
    Vector3dVector deskewed(frame.size());
    std::transform(frame.cbegin(), frame.cend(), timestamps.cbegin(), deskewed.begin(),
                   [&](const Eigen::Vector3d& point, const Nsec timestamp) {
                     return (scan_to_scan_motion_inverse * relative_pose_at_time(timestamp)) * point;
                   });
    return deskewed;
  }

  const int64_t bucket_ns = static_cast<int64_t>(time_bucket_eps_s * 1e9);
  std::unordered_map<int64_t, Sophus::SE3d> bucket_pose_cache;
  // Task 38: the number of distinct buckets is bounded by (scan duration / time_bucket_eps_s), order
  // ~100 for typical scan durations and the shipped eps -- not frame.size().
  constexpr size_t kTypicalBucketCountReserve = 256;
  bucket_pose_cache.reserve(kTypicalBucketCountReserve);
  Vector3dVector deskewed(frame.size());
  for (size_t i = 0; i < frame.size(); ++i) {
    const int64_t bucket_key = timestamps[i].count() / bucket_ns;
    auto [it, inserted] = bucket_pose_cache.try_emplace(bucket_key, Sophus::SE3d{});
    if (inserted) {
      it->second = scan_to_scan_motion_inverse * relative_pose_at_time(timestamps[i]);
    }
    deskewed[i] = it->second * frame[i];
  }
  return deskewed;
}

} // namespace cio_lio::core
