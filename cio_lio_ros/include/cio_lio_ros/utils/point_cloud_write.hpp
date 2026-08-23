// MIT License
//
// Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill
// Stachniss.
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
#include <Eigen/Core>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <vector>

namespace cio_lio::ros::utils {
std::unique_ptr<sensor_msgs::msg::PointCloud2> eigen_to_point_cloud2(const std::vector<Eigen::Vector3d>& points,
                                                                     const std_msgs::msg::Header& header);

// Task 52 follow-up: same x/y/z layout as eigen_to_point_cloud2(), plus a 4th FLOAT32 "intensity"
// field -- used to carry the dynamic/static voxel classification (see MultiScanWindow::
// is_voxel_dynamic()) alongside each point, so an external viewer (e.g. rviz2's "Intensity" color
// transformer) can visually distinguish them without a second topic. `intensities.size()` must equal
// `points.size()`.
std::unique_ptr<sensor_msgs::msg::PointCloud2> eigen_to_point_cloud2_with_intensity(
    const std::vector<Eigen::Vector3d>& points, const std::vector<float>& intensities,
    const std_msgs::msg::Header& header);
}
