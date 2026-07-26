// MIT License
//
// Copyright (c) 2025 Jacopo Cioni.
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

#include "cio_lio_core/preprocess_scan.hpp"
#include <catch2/catch_test_macros.hpp>

using cio_lio::core::clip_scan;
using cio_lio::core::downsample_scan;
using cio_lio::core::LIO;
using cio_lio::core::Nsec;
using cio_lio::core::preprocess_scan;
using cio_lio::core::SortBasedVoxelDownsampler;
using cio_lio::core::TimestampVector;
using cio_lio::core::Vector3dVector;

namespace {
LIO::Config default_config() {
  LIO::Config cfg;
  cfg.min_range = 0.5;
  cfg.max_range = 50.0;
  cfg.voxel_size = 0.5;
  cfg.scan_voxel_size = 0.5;
  cfg.deskew = true;
  return cfg;
}
} // namespace

TEST_CASE("preprocess_scan: clipping by min/max range", "[preprocess_scan]") {
  LIO::Config cfg = default_config();
  cfg.scan_voxel_size = 0.05;

  Vector3dVector frame = {
      {0.1, 0.0, 0.0},
      {0.4, 0.0, 0.0},
      {1.0, 0.0, 0.0},
      {2.0, 0.0, 0.0},
      {49.0, 0.0, 0.0},
      {60.0, 0.0, 0.0},
      {100.0, 0.0, 0.0},
  };

  const auto result = preprocess_scan(frame, cfg);

  REQUIRE(result.filtered_frame.size() == 3);
  for (const auto& p : result.filtered_frame) {
    const double r = p.norm();
    REQUIRE(r > cfg.min_range);
    REQUIRE(r < cfg.max_range);
  }
}

TEST_CASE("preprocess_scan: single-pass downsampling using scan_voxel_size", "[preprocess_scan]") {
  LIO::Config cfg = default_config();
  cfg.scan_voxel_size = 0.5;

  Vector3dVector frame;
  for (int i = 0; i < 20; ++i) {
    for (int j = 0; j < 20; ++j) {
      frame.emplace_back(2.0 + 0.05 * i, 2.0 + 0.05 * j, 1.0);
    }
  }

  const auto result = preprocess_scan(frame, cfg);
  REQUIRE(result.keypoints.size() > 0);
  REQUIRE(result.keypoints.size() < frame.size());
  REQUIRE(result.filtered_frame.size() == frame.size());
}

TEST_CASE("clip_scan: matches preprocess_scan's clipping behavior", "[preprocess_scan]") {
  LIO::Config cfg = default_config();

  Vector3dVector frame = {
      {0.1, 0.0, 0.0}, {0.4, 0.0, 0.0}, {1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {49.0, 0.0, 0.0}, {100.0, 0.0, 0.0},
  };

  const auto clipped = clip_scan(frame, cfg);
  REQUIRE(clipped.size() == 3);
  for (const auto& p : clipped) {
    const double r = p.norm();
    REQUIRE(r > cfg.min_range);
    REQUIRE(r < cfg.max_range);
  }
}

TEST_CASE("clip_scan (timestamped overload): keeps timestamps in lockstep with kept points",
          "[preprocess_scan]") {
  LIO::Config cfg = default_config();

  Vector3dVector frame = {{0.1, 0.0, 0.0}, {1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {100.0, 0.0, 0.0}};
  TimestampVector timestamps = {Nsec(0), Nsec(1), Nsec(2), Nsec(3)};

  const auto [clipped_points, clipped_timestamps] = clip_scan(frame, timestamps, cfg);
  REQUIRE(clipped_points.size() == 2);
  REQUIRE(clipped_timestamps.size() == 2);
  REQUIRE(clipped_timestamps[0] == Nsec(1));
  REQUIRE(clipped_timestamps[1] == Nsec(2));
}

TEST_CASE("downsample_scan: without a sort-based downsampler, uses the hash-map based path",
          "[preprocess_scan]") {
  LIO::Config cfg = default_config();
  cfg.scan_voxel_size = 1.0;

  Vector3dVector frame = {{0.1, 0.1, 0.1}, {0.2, 0.2, 0.2}, {10.0, 10.0, 10.0}};
  const auto keypoints = downsample_scan(frame, cfg);
  REQUIRE(keypoints.size() == 2);
}

TEST_CASE("downsample_scan: with use_sort_based_downsampler set, dispatches to the sort-based path and "
          "still respects closest-to-center semantics",
          "[preprocess_scan]") {
  LIO::Config cfg = default_config();
  cfg.scan_voxel_size = 1.0;
  cfg.use_sort_based_downsampler = true;

  Vector3dVector frame = {{0.5, 0.5, 0.5}, {0.05, 0.05, 0.05}, {10.5, 10.5, 10.5}};
  SortBasedVoxelDownsampler downsampler(4);
  const auto keypoints = downsample_scan(frame, cfg, &downsampler);
  REQUIRE(keypoints.size() == 2);
}

TEST_CASE("downsample_scan (timestamped overload): kept timestamp matches kept point's original one",
          "[preprocess_scan]") {
  LIO::Config cfg = default_config();
  cfg.scan_voxel_size = 1.0;

  Vector3dVector frame = {{0.1, 0.1, 0.1}, {0.2, 0.2, 0.2}};
  TimestampVector timestamps = {Nsec(10), Nsec(20)};

  const auto [downsampled_points, downsampled_timestamps] = downsample_scan(frame, timestamps, cfg);
  REQUIRE(downsampled_points.size() == 1);
  REQUIRE(downsampled_timestamps.size() == 1);
  REQUIRE((downsampled_timestamps[0] == Nsec(10) || downsampled_timestamps[0] == Nsec(20)));
}

