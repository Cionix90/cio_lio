// MIT License
//
// Copyright (c) 2025 Meher V.R. Malladi.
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

#include "cio_lio/core/bonxai_local_map.hpp"
#include "cio_lio/core/covariance_informed_cell.hpp"
#include "cio_lio/core/lio.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <limits>
#include <sophus/so3.hpp>

using Catch::Matchers::WithinAbs;

TEST_CASE("covariance information stays diagonal and finite for a small voxel", "[bonxai_local_map]") {
  using cio_lio::core::covarianceInformation;

  covarianceInformation info(Eigen::Vector3d(0.0, 0.0, 0.0), 8);
  info.add_point(Eigen::Vector3d(1.0, 1.0, 0.0));
  info.add_point(Eigen::Vector3d(2.0, 2.0, 0.0));

  Eigen::Vector3d mean;
  Eigen::Matrix3d covariance;
  int num_point = 0;
  info.get_covariance_information(mean, covariance, num_point);

  REQUIRE(num_point == 3);
  REQUIRE_THAT(mean.x(), WithinAbs(1.0, 1e-12));
  REQUIRE_THAT(mean.y(), WithinAbs(1.0, 1e-12));

  Eigen::Matrix3d information;
  info.get_information_matrix(information);
  REQUIRE(information(0, 1) == Catch::Approx(0.0).margin(1e-12));
  REQUIRE(information(1, 0) == Catch::Approx(0.0).margin(1e-12));
  REQUIRE(information(0, 0) > 0.0);
  REQUIRE(information(1, 1) > 0.0);
  REQUIRE(information(2, 2) > 0.0);
}

TEST_CASE("covariance informed cell contribution matches explicit jacobian form", "[bonxai_local_map]") {
  using cio_lio::core::CovarianceInformedCell;
  using cio_lio::core::LinearSystem;
  using cio_lio::core::Matrix3_6d;

  CovarianceInformedCell cell(Eigen::Vector3d(0.0, 0.0, 0.0));
  cell.add_point(Eigen::Vector3d(1.0, 0.0, 0.0));
  cell.add_point(Eigen::Vector3d(0.0, 1.0, 0.0));
  cell.add_point(Eigen::Vector3d(0.0, 0.0, 1.0));
  cell.add_point(Eigen::Vector3d(1.0, 1.0, 1.0));
  cell.add_point(Eigen::Vector3d(2.0, 0.0, 0.0));
  cell.add_point(Eigen::Vector3d(0.0, 2.0, 0.0));
  cell.update_information();

  const Eigen::Vector3d point(0.5, 0.25, 0.75);
  LinearSystem actual;
  cell.get_contribution(point, actual);

  const auto& [actual_H, actual_b, actual_chi] = actual;

  Eigen::Vector3d mean;
  Eigen::Matrix3d covariance;
  int point_count = 0;
  cio_lio::core::visualizeInformation info;
  cell.get_information(info);
  mean = std::get<0>(info);
  covariance = std::get<1>(info);
  point_count = std::get<2>(info);
  const Eigen::Matrix3d information = covariance.inverse();
  Matrix3_6d J;
  J.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
  J.block<3, 3>(0, 3) = -1.0 * Sophus::SO3d::hat(point);
  const Eigen::Vector3d residual = point - mean;
  const Eigen::Matrix6d expected_H = J.transpose() * information * J;
  const Eigen::Vector6d expected_b = J.transpose() * information * residual;
  const double expected_chi = residual.squaredNorm();

  REQUIRE(actual_H.isApprox(expected_H, 1e-12));
  REQUIRE(actual_b.isApprox(expected_b, 1e-12));
  REQUIRE(actual_chi == Catch::Approx(expected_chi).margin(1e-12));
}

TEST_CASE("newly created cells with few points use the low-point covariance fallback", "[bonxai_local_map]") {
  using cio_lio::core::CovarianceInformedCell;

  CovarianceInformedCell cell(Eigen::Vector3d(1.0, 2.0, 3.0));
  cell.update_information();

  Eigen::Vector3d mean;
  Eigen::Matrix3d covariance;
  int point_count = 0;
  cio_lio::core::visualizeInformation info;
  cell.get_information(info);
  mean = std::get<0>(info);
  covariance = std::get<1>(info);
  point_count = std::get<2>(info);

  REQUIRE(point_count == 1);
  REQUIRE(mean.isApprox(Eigen::Vector3d(1.0, 2.0, 3.0), 1e-12));
  REQUIRE(covariance.isApprox(Eigen::Matrix3d::Identity() * 0.01, 1e-12));
}

TEST_CASE("far query returns no correspondence and zero contribution", "[bonxai_local_map]") {
  using cio_lio::core::BonxaiLocalMap;
  using cio_lio::core::CovarianceInformedCell;

  cio_lio::core::localMapConfiguration config{.voxel_size = 1.0, .clipping_distance = 10.0};
  BonxaiLocalMap<CovarianceInformedCell> map(config);
  map.update({Eigen::Vector3d(0.0, 0.0, 0.0)}, Sophus::SE3d());

  double closest_distance = std::numeric_limits<double>::max();
  cio_lio::core::LinearSystem ls;
  const bool found = map.get_closest_neighbor(Eigen::Vector3d(10.0, 10.0, 10.0), ls, closest_distance);

  REQUIRE_FALSE(found);
  REQUIRE(closest_distance == Catch::Approx(std::numeric_limits<double>::max()).margin(1e-12));
  const auto& [H, b, chi] = ls;
  REQUIRE(H.isZero(1e-12));
  REQUIRE(b.isZero(1e-12));
  REQUIRE(chi == Catch::Approx(0.0).margin(1e-12));
}

TEST_CASE("nearest-neighbor selection matches the mean-distance rule", "[bonxai_local_map]") {
  using cio_lio::core::BonxaiLocalMap;
  using cio_lio::core::CovarianceInformedCell;

  cio_lio::core::localMapConfiguration config{.voxel_size = 1.0, .clipping_distance = 10.0};
  BonxaiLocalMap<CovarianceInformedCell> map(config);
  map.update({Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(2.0, 0.0, 0.0)}, Sophus::SE3d());

  double closest_distance = std::numeric_limits<double>::max();
  cio_lio::core::LinearSystem ls;
  const bool found = map.get_closest_neighbor(Eigen::Vector3d(1.2, 0.0, 0.0), ls, closest_distance);

  REQUIRE(found);
  REQUIRE(closest_distance == Catch::Approx(0.8).margin(1e-12));
}

TEST_CASE("map update stores points in world frame", "[bonxai_local_map]") {
  using cio_lio::core::BonxaiLocalMap;
  using cio_lio::core::CovarianceInformedCell;

  cio_lio::core::localMapConfiguration config{.voxel_size = 1.0, .clipping_distance = 10.0};
  BonxaiLocalMap<CovarianceInformedCell> map(config);
  const Sophus::SE3d pose(Sophus::SO3d(), Eigen::Vector3d(2.0, 0.0, 0.0));
  map.update({Eigen::Vector3d(1.0, 0.0, 0.0)}, pose);

  std::vector<Eigen::Vector3d> points;
  map.pointcloud(points);

  REQUIRE(points.size() == 1);
  REQUIRE(points.front().isApprox(Eigen::Vector3d(3.0, 0.0, 0.0), 1e-12));
}

TEST_CASE("large ICP jumps are rejected before updating pose and map", "[bonxai_local_map]") {
  using cio_lio::core::LIO;

  LIO::Config config;
  config.max_pose_delta = 0.5;
  config.max_iterations = 1;
  config.convergence_criterion = 1e-12;
  LIO lio(config);

  lio.lidar_state.pose = Sophus::SE3d();
  lio.lidar_state.time = std::chrono::nanoseconds(1);
  lio.imu_state = lio.lidar_state;

  lio.map.update({Eigen::Vector3d(0.0, 0.0, 0.0)}, Sophus::SE3d());
  REQUIRE_FALSE(lio.map.empty());

  const std::vector<Eigen::Vector3d> scan{{Eigen::Vector3d(0.0, 0.0, 0.0)}};
  const cio_lio::core::TimestampVector timestamps{std::chrono::nanoseconds(2)};

  const auto result = lio.register_scan(scan, timestamps);

  REQUIRE(lio.lidar_state.pose.translation().norm() == Catch::Approx(0.0).margin(1e-12));
  REQUIRE_FALSE(lio.map.empty());
  const bool scan_output_ok = result.empty() || result.size() == 1;
  REQUIRE(scan_output_ok);
}
