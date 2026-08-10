#pragma once
#include <Eigen/Dense>
#include <utility>
#include <vector>

#include "cio_lio_core/lio.hpp"

namespace cio_lio::core {

struct PreprocessingResult {
  Vector3dVector filtered_frame;
  Vector3dVector keypoints;
};

/** Range-clip only: drop points outside [config.min_range, config.max_range]. */
Vector3dVector clip_scan(const Vector3dVector& frame, const LIO::Config& config);

/** Range-clip only, carrying the per-point timestamps through in lockstep (Task 30, Option 1). */
std::pair<Vector3dVector, TimestampVector> clip_scan(const Vector3dVector& frame,
                                                      const TimestampVector& timestamps,
                                                      const LIO::Config& config);

/** Voxel-downsample only, at config.scan_voxel_size. */
Vector3dVector downsample_scan(const Vector3dVector& frame, const LIO::Config& config);

/** Voxel-downsample only, carrying through the timestamp of whichever raw point was kept as each
 *  voxel's representative (Task 30, Option 1). */
std::pair<Vector3dVector, TimestampVector> downsample_scan(const Vector3dVector& frame,
                                                            const TimestampVector& timestamps,
                                                            const LIO::Config& config);

/** clip then downsample, in that order -- used for the first-scan bootstrap path, which has no
 *  deskewing step and therefore no pipeline-order choice to make. */
PreprocessingResult preprocess_scan(const Vector3dVector& frame, const LIO::Config& config);

} // namespace cio_lio::core
