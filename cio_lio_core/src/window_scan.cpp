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

#include "cio_lio_core/window_scan.hpp"

namespace cio_lio::core {

void bin_scan(WindowScan& scan, const cio_lio::map::Vector3dVector& raw_points, double voxel_size) {
  scan.local_stats.clear();
  scan.raw_points = &raw_points;

  const double inv_voxel_size = 1.0 / voxel_size;
  double range_sum = 0.0;
  for (const auto& point : raw_points) {
    const Eigen::Vector3i coord = cio_lio::map::point_to_voxel(point, inv_voxel_size);
    update_running_stats(scan.local_stats[coord], point);
    range_sum += point.norm();
  }
  scan.r_avg = raw_points.empty() ? 0.0 : range_sum / static_cast<double>(raw_points.size());
  scan.cumulative_delta = 0.0;
}

void accumulate_pose_delta(WindowScan& scan, const Eigen::Vector6d& dx) {
  const double trans_contrib = dx.head<3>().norm();
  const double rot_contrib = dx.tail<3>().norm() * scan.r_avg;
  scan.cumulative_delta += rot_contrib + trans_contrib;
}

bool needs_rebin(const WindowScan& scan) { return scan.cumulative_delta > scan.rebin_threshold; }

void set_rebin_threshold(WindowScan& scan, double voxel_size, size_t age_in_window) {
  const double tight_threshold = voxel_size / 4.0;
  scan.rebin_threshold =
      (age_in_window < kTightThresholdWindowScans) ? tight_threshold : tight_threshold * kRelaxedThresholdMultiplier;
}

} // namespace cio_lio::core
