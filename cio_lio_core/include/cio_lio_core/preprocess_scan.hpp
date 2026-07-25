#pragma once
#include <Eigen/Dense>
#include <vector>

#include "cio_lio_core/lio.hpp"

namespace cio_lio::core {

struct PreprocessingResult {
  Vector3dVector filtered_frame;
  Vector3dVector keypoints;
};

// clip and downsample the input cloud
PreprocessingResult preprocess_scan(const Vector3dVector& frame, const LIO::Config& config);

} // namespace cio_lio::core
