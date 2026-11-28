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

#include "cio_lio_map/bonxai_local_map.hpp"
#include "cio_lio_map/covariance_informed_cell.hpp"
#include "cio_lio_map/voxel_down_sample.hpp"
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <random>
#include <vector>

using cio_lio::map::BonxaiLocalMap;
using cio_lio::map::CovarianceInformedCell;
using cio_lio::map::localMapConfiguration;
using cio_lio::map::visualizeInformation;

namespace {

std::vector<Eigen::Vector3d> random_cloud(size_t n, double extent, unsigned int seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dist(-extent, extent);
  std::vector<Eigen::Vector3d> points;
  points.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    points.emplace_back(dist(rng), dist(rng), dist(rng));
  }
  return points;
}

BonxaiLocalMap<CovarianceInformedCell> make_map(double voxel_size) {
  return BonxaiLocalMap<CovarianceInformedCell>(localMapConfiguration{
      .voxel_size = voxel_size,
      .clipping_distance = 1000.0, // large enough that update()'s pruning never removes test points
  });
}

} // namespace

TEST_CASE("BonxaiLocalMap: update() handles an empty batch", "[bonxai_local_map]") {
  auto map = make_map(0.5);
  REQUIRE(map.empty());
  map.update({}, Sophus::SE3d());
  REQUIRE(map.empty());
}

TEST_CASE("BonxaiLocalMap: update() handles a single-point batch", "[bonxai_local_map]") {
  auto map = make_map(0.5);
  map.update({Eigen::Vector3d(1.0, 2.0, 3.0)}, Sophus::SE3d());
  REQUIRE_FALSE(map.empty());

  std::vector<visualizeInformation> cells;
  map.covariance_information(cells);
  REQUIRE(cells.size() == 1);
  const auto& [mean, covariance, num_point] = cells.front();
  REQUIRE(mean.isApprox(Eigen::Vector3d(1.0, 2.0, 3.0)));
  REQUIRE(num_point == 1);
  (void)covariance;
}

// Task 37: get_closest_neighbor()'s accessor-reuse overload must return identical results to the
// fresh-accessor-per-query overload, even when the *same* accessor is reused across many queries
// landing in different, non-adjacent voxels in a randomized order -- proving Bonxai's ConstAccessor
// cache correctly falls back to a full lookup on a cache miss instead of ever returning stale data
// for a coordinate outside its currently-cached node.
TEST_CASE("BonxaiLocalMap: get_closest_neighbor() accessor-reuse overload matches fresh-accessor-per-query",
          "[bonxai_local_map][task37]") {
  // Task 91: the search is the query's own voxel only, so the voxels are coarse enough (1000 in the cube, 2000
  // points) that most queries land in an occupied one.
  const double voxel_size = 0.6;
  auto map = make_map(voxel_size);
  const auto points = random_cloud(2000, 6.0, /*seed=*/37);
  // Cells become ICP correspondences once they have seen map_min_scans scans.
  for (int scan = 0; scan < CovarianceInformedCell::modelConfig().map_min_scans; ++scan) {
    map.update(points, Sophus::SE3d());
  }

  // Query points spread across the same extent, in an order that does NOT follow spatial locality
  // (shuffled), so consecutive queries with the reused accessor frequently miss its cache and must
  // fall back to a full lookup -- the scenario this test is specifically trying to catch a bug in.
  auto queries = random_cloud(500, 6.0, /*seed=*/38);
  std::mt19937 shuffle_rng(39);
  std::shuffle(queries.begin(), queries.end(), shuffle_rng);

  auto reused_accessor = map.create_const_accessor();
  int found = 0;
  for (const auto& query : queries) {
    cio_lio::map::LinearSystem fresh_ls;
    cio_lio::map::LinearSystem reused_ls;
    double fresh_distance = 0.0;
    double reused_distance = 0.0;
    // Follow-up investigation (2026-08-23): get_closest_neighbor() now takes point_local + pose
    // instead of a pre-transformed world point -- pass Sophus::SE3d() (identity) here so query is
    // treated as both local and world (matching map.update(points, Sophus::SE3d()) above).
    const bool fresh_found = map.get_closest_neighbor(query, Sophus::SE3d(), fresh_ls, fresh_distance);
    const bool reused_found =
        map.get_closest_neighbor(reused_accessor, query, Sophus::SE3d(), reused_ls, reused_distance);
    REQUIRE(fresh_found == reused_found);
    REQUIRE_THAT(fresh_distance, Catch::Matchers::WithinAbs(reused_distance, 1e-12));
    if (!fresh_found) {
      continue;
    }
    ++found;
    const auto& [fresh_jtj, fresh_jtr, fresh_chi] = fresh_ls;
    const auto& [reused_jtj, reused_jtr, reused_chi] = reused_ls;
    REQUIRE(fresh_jtj.isApprox(reused_jtj, 1e-12));
    REQUIRE(fresh_jtr.isApprox(reused_jtr, 1e-12));
    REQUIRE_THAT(fresh_chi, Catch::Matchers::WithinAbs(reused_chi, 1e-12));
  }
  REQUIRE(found > 100);
}

// Points of one scan that share a voxel, interleaved with points of other voxels, all reach the same cell.
TEST_CASE("BonxaiLocalMap: a scan's points sharing a voxel are folded into one cell",
          "[bonxai_local_map]") {
  auto map = make_map(0.5);

  // Points 0, 3, 6 land in the same voxel: a tight cluster at (0.10, 0.10, 0.10) +/- 0.01, inside one 0.5 m voxel
  // and away from the voxel boundaries. The rest are spread across distinct, far-apart voxels.
  const std::vector<Eigen::Vector3d> points = {
      {0.10, 0.10, 0.10}, // voxel A
      {5.00, 0.00, 0.00}, // voxel B
      {0.00, 5.00, 0.00}, // voxel C
      {0.11, 0.10, 0.10}, // voxel A again
      {0.00, 0.00, 5.00}, // voxel D
      {5.00, 5.00, 0.00}, // voxel E
      {0.09, 0.10, 0.10}, // voxel A again
      {5.00, 0.00, 5.00}, // voxel F
  };
  map.update(points, Sophus::SE3d());

  std::vector<visualizeInformation> cells;
  map.covariance_information(cells);
  REQUIRE(cells.size() == 6); // voxels A through F

  bool found_voxel_a = false;
  for (const auto& [mean, covariance, num_point] : cells) {
    if (num_point == 3) {
      found_voxel_a = true;
      // Mean of {0.10, 0.11, 0.09} on x/y/z is (0.10, 0.10, 0.10).
      REQUIRE(mean.isApprox(Eigen::Vector3d(0.10, 0.10, 0.10), 1e-9));
      (void)covariance;
    }
  }
  REQUIRE(found_voxel_a);
}

TEST_CASE("BonxaiLocalMap: voxel_size() returns the configured resolution", "[bonxai_local_map]") {
  const double voxel_size = 0.37;
  auto map = make_map(voxel_size);
  REQUIRE(map.voxel_size() == Catch::Approx(voxel_size));
}

// point_to_voxel() (the downsampling grid) and Bonxai's own posToCoord() (the map grid) are two independently
// implemented floor-divide grids: this black-box test confirms they agree on which points share a cell, guarding
// against a future divergence (e.g. a Bonxai version bump) without touching the vendored Bonxai submodule.
TEST_CASE("BonxaiLocalMap/point_to_voxel: points point_to_voxel() maps to the same key land in the "
          "same Bonxai cell, and a different key lands in a different cell",
          "[bonxai_local_map]") {
  const double voxel_size = 0.5;
  auto map = make_map(voxel_size);
  const Eigen::Vector3d p1(0.10, 0.10, 0.10);
  const Eigen::Vector3d p2(0.40, 0.05, 0.20); // same point_to_voxel key as p1 at voxel_size=0.5
  const Eigen::Vector3d p3(0.60, 0.10, 0.10); // different key

  REQUIRE(cio_lio::map::point_to_voxel(p1, 1.0 / voxel_size) == cio_lio::map::point_to_voxel(p2, 1.0 / voxel_size));
  REQUIRE(cio_lio::map::point_to_voxel(p1, 1.0 / voxel_size) != cio_lio::map::point_to_voxel(p3, 1.0 / voxel_size));

  map.update({p1, p2, p3}, Sophus::SE3d());
  std::vector<visualizeInformation> cells;
  map.covariance_information(cells);
  REQUIRE(cells.size() == 2);
  std::vector<int> counts;
  for (const auto& cell : cells) {
    counts.push_back(std::get<2>(cell));
  }
  std::sort(counts.begin(), counts.end());
  REQUIRE(counts == std::vector<int>{1, 2}); // p1, p2 in the same Bonxai cell, as point_to_voxel() predicted
}
