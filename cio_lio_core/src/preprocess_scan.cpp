#include "cio_lio_core/preprocess_scan.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
#include <algorithm>

namespace cio_lio::core {

using cio_lio::map::voxel_down_sample;

Vector3dVector clip_scan(const Vector3dVector& frame, const LIO::Config& config) {
  Vector3dVector clipped_frame;
  clipped_frame.reserve(frame.size());
  std::for_each(frame.cbegin(), frame.cend(), [&](const auto& point) {
    const double point_range = point.norm();
    if (point_range > config.min_range && point_range < config.max_range) {
      clipped_frame.emplace_back(point);
    }
  });
  clipped_frame.shrink_to_fit();
  return clipped_frame;
}

std::pair<Vector3dVector, TimestampVector> clip_scan(const Vector3dVector& frame,
                                                      const TimestampVector& timestamps,
                                                      const LIO::Config& config) {
  Vector3dVector clipped_points;
  TimestampVector clipped_timestamps;
  clipped_points.reserve(frame.size());
  clipped_timestamps.reserve(frame.size());
  for (size_t i = 0; i < frame.size(); ++i) {
    const double point_range = frame[i].norm();
    if (point_range > config.min_range && point_range < config.max_range) {
      clipped_points.emplace_back(frame[i]);
      clipped_timestamps.emplace_back(timestamps[i]);
    }
  }
  clipped_points.shrink_to_fit();
  clipped_timestamps.shrink_to_fit();
  return {std::move(clipped_points), std::move(clipped_timestamps)};
}

Vector3dVector downsample_scan(const Vector3dVector& frame,
                               const LIO::Config& config,
                               SortBasedVoxelDownsampler* sort_based_downsampler) {
  const double scan_voxel_size = effective_scan_voxel_size(config);
  const auto strategy =
      config.use_first_wins_reduce ? cio_lio::map::ReduceStrategy::FirstWins : cio_lio::map::ReduceStrategy::ClosestToCenter;
  if (config.use_sort_based_downsampler && sort_based_downsampler != nullptr) {
    return sort_based_downsampler->downsample(frame, scan_voxel_size, strategy);
  }
  return voxel_down_sample(frame, scan_voxel_size, strategy);
}

std::pair<Vector3dVector, TimestampVector> downsample_scan(const Vector3dVector& frame,
                                                            const TimestampVector& timestamps,
                                                            const LIO::Config& config) {
  const auto strategy =
      config.use_first_wins_reduce ? cio_lio::map::ReduceStrategy::FirstWins : cio_lio::map::ReduceStrategy::ClosestToCenter;
  return voxel_down_sample(frame, timestamps, config.scan_voxel_size, strategy);
}

PreprocessingResult preprocess_scan(const Vector3dVector& frame,
                                    const LIO::Config& config,
                                    SortBasedVoxelDownsampler* sort_based_downsampler) {
  Vector3dVector clipped_frame = clip_scan(frame, config);
  Vector3dVector keypoints = downsample_scan(clipped_frame, config, sort_based_downsampler);
  return {.filtered_frame = std::move(clipped_frame), .keypoints = std::move(keypoints)};
}

} // namespace cio_lio::core
