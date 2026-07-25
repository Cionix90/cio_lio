#include "cio_lio_core/preprocess_scan.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
namespace cio_lio::core {

using cio_lio::map::voxel_down_sample;

PreprocessingResult preprocess_scan(const Vector3dVector& frame, const LIO::Config& config) {
  Vector3dVector clipped_frame;
  clipped_frame.reserve(frame.size());

  std::for_each(frame.cbegin(), frame.cend(), [&](const auto& point) {
    const double point_range = point.norm();
    if (point_range > config.min_range && point_range < config.max_range) {
      clipped_frame.emplace_back(point);
    }
  });
  clipped_frame.shrink_to_fit();

  Vector3dVector keypoints = voxel_down_sample(clipped_frame, config.scan_voxel_size);
  return {.filtered_frame = std::move(clipped_frame), .keypoints = std::move(keypoints)};
}

} // namespace cio_lio::core
