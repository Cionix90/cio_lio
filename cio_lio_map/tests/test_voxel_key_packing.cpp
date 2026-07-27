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

#include "cio_lio_map/voxel_key_packing.hpp"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <tuple>
#include <vector>

using cio_lio::map::kVoxelKeyAxisBias;
using cio_lio::map::pack_voxel_key;
using cio_lio::map::unpack_voxel_key;

namespace {
bool coord_equal(const Bonxai::CoordT& a, const Bonxai::CoordT& b) {
  return a.x == b.x && a.y == b.y && a.z == b.z;
}
} // namespace

TEST_CASE("voxel_key_packing: round-trip on known coordinates", "[voxel_key_packing]") {
  const std::vector<Bonxai::CoordT> coords = {
      Bonxai::CoordT(0, 0, 0),
      Bonxai::CoordT(1, 2, 3),
      Bonxai::CoordT(-1, -2, -3),
      Bonxai::CoordT(-1, 0, 1),
      Bonxai::CoordT(static_cast<int32_t>(kVoxelKeyAxisBias - 1), 0, 0),
      Bonxai::CoordT(-static_cast<int32_t>(kVoxelKeyAxisBias), 0, 0),
  };
  for (const auto& coord : coords) {
    const uint64_t key = pack_voxel_key(coord);
    const Bonxai::CoordT round_tripped = unpack_voxel_key(key);
    REQUIRE(coord_equal(coord, round_tripped));
  }
}

TEST_CASE("voxel_key_packing: round-trip on random coordinates within the representable range",
          "[voxel_key_packing]") {
  std::mt19937 rng(42);
  const int32_t limit = static_cast<int32_t>(kVoxelKeyAxisBias) - 1;
  std::uniform_int_distribution<int32_t> dist(-limit - 1, limit);
  for (int i = 0; i < 1000; ++i) {
    const Bonxai::CoordT coord(dist(rng), dist(rng), dist(rng));
    const uint64_t key = pack_voxel_key(coord);
    REQUIRE(coord_equal(coord, unpack_voxel_key(key)));
  }
}

TEST_CASE("voxel_key_packing: two points assigned to the same coord always pack to the same key",
          "[voxel_key_packing]") {
  const Bonxai::CoordT coord_a(5, -7, 12);
  const Bonxai::CoordT coord_b(5, -7, 12);
  REQUIRE(pack_voxel_key(coord_a) == pack_voxel_key(coord_b));
}

TEST_CASE("voxel_key_packing: sorting by packed key matches lexicographic (x,y,z) ordering of CoordT",
          "[voxel_key_packing]") {
  std::mt19937 rng(7);
  const int32_t limit = static_cast<int32_t>(kVoxelKeyAxisBias) - 1;
  std::uniform_int_distribution<int32_t> dist(-limit - 1, limit);

  std::vector<Bonxai::CoordT> coords;
  for (int i = 0; i < 500; ++i) {
    coords.emplace_back(dist(rng), dist(rng), dist(rng));
  }

  std::vector<Bonxai::CoordT> by_key = coords;
  std::sort(by_key.begin(), by_key.end(), [](const Bonxai::CoordT& a, const Bonxai::CoordT& b) {
    return pack_voxel_key(a) < pack_voxel_key(b);
  });

  std::vector<Bonxai::CoordT> by_lex = coords;
  std::sort(by_lex.begin(), by_lex.end(), [](const Bonxai::CoordT& a, const Bonxai::CoordT& b) {
    return std::tie(a.x, a.y, a.z) < std::tie(b.x, b.y, b.z);
  });

  REQUIRE(by_key.size() == by_lex.size());
  for (size_t i = 0; i < by_key.size(); ++i) {
    REQUIRE(coord_equal(by_key[i], by_lex[i]));
  }
}
