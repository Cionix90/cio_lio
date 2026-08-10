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
