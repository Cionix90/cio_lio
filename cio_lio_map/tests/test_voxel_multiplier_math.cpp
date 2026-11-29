// Copyright (c) 2026 Jacopo Cioni.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
// on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
// the specific language governing permissions and limitations under the License.

#include "cio_lio_map/voxel_multiplier_math.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cmath>

using cio_lio::map::floor_div;

namespace {
// Independent oracle: real-valued floor(a/n), rounding toward -infinity, matching std::floor's
// convention -- what floor_div() must reproduce exactly for integer a, n.
int32_t reference_floor_div(int32_t a, int32_t n) {
  return static_cast<int32_t>(std::floor(static_cast<double>(a) / static_cast<double>(n)));
}
} // namespace

TEST_CASE("floor_div: matches real-valued floor(a/n) on positive and negative a, various n",
          "[voxel_multiplier_math]") {
  for (int32_t n : {1, 2, 3, 4, 5, 7, 10}) {
    for (int32_t a = -50; a <= 50; ++a) {
      REQUIRE(floor_div(a, n) == reference_floor_div(a, n));
    }
  }
}

TEST_CASE("floor_div: exact multiples land precisely on the boundary", "[voxel_multiplier_math]") {
  REQUIRE(floor_div(6, 3) == 2);
  REQUIRE(floor_div(-6, 3) == -2);
  REQUIRE(floor_div(0, 3) == 0);
  REQUIRE(floor_div(9, 3) == 3);
  REQUIRE(floor_div(-9, 3) == -3);
}

TEST_CASE("floor_div: negative a truncates toward zero under naive C++ division -- this is exactly "
          "the bug floor_div fixes",
          "[voxel_multiplier_math]") {
  // Naive C++ integer division: -1 / 3 == 0 (truncates toward zero). Correct floor division is -1.
  REQUIRE(-1 / 3 == 0);
  REQUIRE(floor_div(-1, 3) == -1);
  REQUIRE(-7 / 3 == -2); // C++ truncation
  REQUIRE(floor_div(-7, 3) == -3); // correct floor
}

TEST_CASE("floor_div: n = 1 is the identity", "[voxel_multiplier_math]") {
  for (int32_t a = -20; a <= 20; ++a) {
    REQUIRE(floor_div(a, 1) == a);
  }
}

TEST_CASE("floor_div: Eigen::Vector3i overload applies floor_div per axis", "[voxel_multiplier_math]") {
  const Eigen::Vector3i fine(-7, 5, -1);
  const Eigen::Vector3i coarse = floor_div(fine, 3);
  REQUIRE(coarse.x() == floor_div(-7, 3));
  REQUIRE(coarse.y() == floor_div(5, 3));
  REQUIRE(coarse.z() == floor_div(-1, 3));
}
