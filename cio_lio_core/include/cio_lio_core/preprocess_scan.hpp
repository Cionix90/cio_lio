#pragma once
#include <Eigen/Dense>
#include <utility>
#include <vector>

#include "cio_lio_core/lio.hpp"

namespace cio_lio::core {

/** Range-clip only: drop points outside [config.min_range, config.max_range]. */
Vector3dVector clip_scan(const Vector3dVector& frame, const LIO::Config& config);

/** Range-clip only, carrying the per-point timestamps through in lockstep (Task 30, Option 1). */
std::pair<Vector3dVector, TimestampVector> clip_scan(const Vector3dVector& frame,
                                                      const TimestampVector& timestamps,
                                                      const LIO::Config& config);

// Task 91: the voxel downsampling of the scan happens only in DecoupledScanIndexer (cio_lio_map); the single-
// resolution downsample_scan()/preprocess_scan() of the removed use_decoupled_downsampling=false path are gone.

} // namespace cio_lio::core
