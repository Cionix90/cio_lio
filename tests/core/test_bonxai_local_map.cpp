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
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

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
