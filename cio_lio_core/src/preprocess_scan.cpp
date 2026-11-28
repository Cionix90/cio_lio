#include "cio_lio_core/preprocess_scan.hpp"
#include <algorithm>

namespace cio_lio::core {

Vector3dVector clip_scan(const Vector3dVector& frame, const LIO::Config& config) {
  Vector3dVector clipped_frame;
  clipped_frame.reserve(frame.size());
  // Task 38: min_range/max_range are non-negative metric thresholds, so comparing squaredNorm()
  // against precomputed squared thresholds gives the exact same inclusion decision as norm()
  // against the thresholds themselves, without a sqrt() per point.
  const double min_range_sq = config.min_range * config.min_range;
  const double max_range_sq = config.max_range * config.max_range;
  std::for_each(frame.cbegin(), frame.cend(), [&](const auto& point) {
    const double point_range_sq = point.squaredNorm();
    if (point_range_sq > min_range_sq && point_range_sq < max_range_sq) {
      clipped_frame.emplace_back(point);
    }
  });
  return clipped_frame;
}

std::pair<Vector3dVector, TimestampVector> clip_scan(const Vector3dVector& frame,
                                                      const TimestampVector& timestamps,
                                                      const LIO::Config& config) {
  Vector3dVector clipped_points;
  TimestampVector clipped_timestamps;
  clipped_points.reserve(frame.size());
  clipped_timestamps.reserve(frame.size());
  const double min_range_sq = config.min_range * config.min_range;
  const double max_range_sq = config.max_range * config.max_range;
  for (size_t i = 0; i < frame.size(); ++i) {
    const double point_range_sq = frame[i].squaredNorm();
    if (point_range_sq > min_range_sq && point_range_sq < max_range_sq) {
      clipped_points.emplace_back(frame[i]);
      clipped_timestamps.emplace_back(timestamps[i]);
    }
  }
  return {std::move(clipped_points), std::move(clipped_timestamps)};
}

} // namespace cio_lio::core
