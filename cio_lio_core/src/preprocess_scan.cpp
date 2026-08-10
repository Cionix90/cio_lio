#include "cio_lio_core/preprocess_scan.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
#include <algorithm>

namespace cio_lio::core {

using cio_lio::map::voxel_down_sample;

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

Vector3dVector downsample_scan(const Vector3dVector& frame, const LIO::Config& config) {
  const double scan_voxel_size = effective_scan_voxel_size(config);
  const auto strategy =
      config.use_first_wins_reduce ? cio_lio::map::ReduceStrategy::FirstWins : cio_lio::map::ReduceStrategy::ClosestToCenter;
  return voxel_down_sample(frame, scan_voxel_size, strategy);
}

std::pair<Vector3dVector, TimestampVector> downsample_scan(const Vector3dVector& frame,
                                                            const TimestampVector& timestamps,
                                                            const LIO::Config& config) {
  const auto strategy =
      config.use_first_wins_reduce ? cio_lio::map::ReduceStrategy::FirstWins : cio_lio::map::ReduceStrategy::ClosestToCenter;
  return voxel_down_sample(frame, timestamps, config.scan_voxel_size, strategy);
}

PreprocessingResult preprocess_scan(const Vector3dVector& frame, const LIO::Config& config) {
  Vector3dVector clipped_frame = clip_scan(frame, config);
  Vector3dVector keypoints = downsample_scan(clipped_frame, config);
  return {.filtered_frame = std::move(clipped_frame), .keypoints = std::move(keypoints)};
}

} // namespace cio_lio::core
