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
#include "cio_lio_map/voxel_gaussian.hpp"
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
using cio_lio::map::VoxelGaussian;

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

VoxelGaussian direct_welford(const std::vector<Eigen::Vector3d>& points) {
  VoxelGaussian gaussian;
  for (const auto& p : points) {
    ++gaussian.count;
    const Eigen::Vector3d delta = p - gaussian.mean;
    gaussian.mean += delta / static_cast<double>(gaussian.count);
    const Eigen::Vector3d delta2 = p - gaussian.mean;
    gaussian.covariance_sum += delta * delta2.transpose();
  }
  return gaussian;
}

BonxaiLocalMap<CovarianceInformedCell> make_map(double voxel_size, bool single_cell_search = false) {
  return BonxaiLocalMap<CovarianceInformedCell>(localMapConfiguration{
      .voxel_size = voxel_size,
      .clipping_distance = 1000.0, // large enough that update()'s pruning never removes test points
      .single_cell_search = single_cell_search,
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
  const double voxel_size = 0.3;
  auto map = make_map(voxel_size);
  const auto points = random_cloud(2000, 6.0, /*seed=*/37);
  map.update(points, Sophus::SE3d());

  // Query points spread across the same extent, in an order that does NOT follow spatial locality
  // (shuffled), so consecutive queries with the reused accessor frequently miss its cache and must
  // fall back to a full lookup -- the scenario this test is specifically trying to catch a bug in.
  auto queries = random_cloud(500, 6.0, /*seed=*/38);
  std::mt19937 shuffle_rng(39);
  std::shuffle(queries.begin(), queries.end(), shuffle_rng);

  auto reused_accessor = map.create_const_accessor();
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
    const auto& [fresh_jtj, fresh_jtr, fresh_chi] = fresh_ls;
    const auto& [reused_jtj, reused_jtr, reused_chi] = reused_ls;
    REQUIRE(fresh_jtj.isApprox(reused_jtj, 1e-12));
    REQUIRE(fresh_jtr.isApprox(reused_jtr, 1e-12));
    REQUIRE_THAT(fresh_chi, Catch::Matchers::WithinAbs(reused_chi, 1e-12));
  }
}

// Task 38: add_points()'s cells_to_update_ tracker was changed from a std::list to a fixed-size array
// with within-window deduplication (a cell hit more than once before the next kUpdateEveryNPoints-point
// flush is only queued for update_information() once). Deduplicating the *flush queue* must never affect
// add_point()'s own per-point Welford accumulation -- every point must still be folded into its cell's
// running mean/covariance regardless of how many times that cell's information matrix gets refreshed.
// This test forces 3 of the first 8 inserted points into the same voxel (guaranteeing the dedup path is
// exercised within one flush window) and checks the final accumulated point count and mean are correct.
TEST_CASE("BonxaiLocalMap: add_points() cells_to_update_ dedup doesn't drop or miscount points",
          "[bonxai_local_map][task38]") {
  auto map = make_map(0.5);

  // Points 0, 3, 6 (indices within the first kUpdateEveryNPoints=8) all land in the same voxel -- a
  // tight cluster at (0.10, 0.10, 0.10) +/- 0.01, comfortably inside a single 0.5-sized voxel bin, away
  // from any voxel-boundary multiple of 0.5 (unlike a cluster centered exactly at the origin, which
  // would risk floor()'s asymmetric binning around zero splitting it across voxels). The rest are
  // spread across distinct, far-apart voxels.
  const std::vector<Eigen::Vector3d> points = {
      {0.10, 0.10, 0.10}, // voxel A
      {5.00, 0.00, 0.00}, // voxel B
      {0.00, 5.00, 0.00}, // voxel C
      {0.11, 0.10, 0.10}, // voxel A again
      {0.00, 0.00, 5.00}, // voxel D
      {5.00, 5.00, 0.00}, // voxel E
      {0.09, 0.10, 0.10}, // voxel A again (3rd hit within the first 8 points)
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

// Task 47: merge_voxel_aggregate() is the persistent-map entry point the windowed multi-scan
// registration uses to fuse a whole window scan's per-voxel statistics directly, without revisiting
// its raw points. It must produce the exact same cell state as feeding the same points through
// add_points()/update() one at a time -- verified by building the aggregate independently (direct
// Welford over the raw points, matching test_voxel_gaussian.cpp's reference pattern) and comparing
// against a map built the ordinary way.
TEST_CASE("BonxaiLocalMap: merge_voxel_aggregate() matches feeding the same points through update()",
          "[bonxai_local_map][task47]") {
  const double voxel_size = 5.0; // large enough that the whole cluster below lands in one voxel
  // Offset away from (0,0,0) so the +-1.0 extent cloud doesn't straddle a voxel boundary at a
  // multiple of voxel_size (same pitfall noted in the task38 dedup test above).
  const Eigen::Vector3d offset(1.5, 1.5, 1.5);
  auto points = random_cloud(50, 1.0, /*seed=*/47);
  for (auto& p : points) {
    p += offset;
  }

  auto reference_map = make_map(voxel_size);
  reference_map.update(points, Sophus::SE3d());

  auto aggregate_map = make_map(voxel_size);
  const VoxelGaussian aggregate = direct_welford(points);
  aggregate_map.merge_voxel_aggregate(aggregate.mean, aggregate.mean, aggregate.covariance_sum, aggregate.count);

  std::vector<visualizeInformation> reference_cells;
  reference_map.covariance_information(reference_cells);
  std::vector<visualizeInformation> aggregate_cells;
  aggregate_map.covariance_information(aggregate_cells);

  REQUIRE(reference_cells.size() == 1);
  REQUIRE(aggregate_cells.size() == 1);
  const auto& [ref_mean, ref_covariance, ref_count] = reference_cells.front();
  const auto& [agg_mean, agg_covariance, agg_count] = aggregate_cells.front();
  REQUIRE(ref_count == agg_count);
  REQUIRE(ref_mean.isApprox(agg_mean, 1e-9));
  REQUIRE(ref_covariance.isApprox(agg_covariance, 1e-9));
}

// A second merge_voxel_aggregate() call into an already-populated cell must fuse (not overwrite) --
// same guarantee CovarianceInformedCell::merge_aggregate() already provides, exercised here through
// the map-level entry point with two separate aggregate batches landing in the same voxel.
TEST_CASE("BonxaiLocalMap: merge_voxel_aggregate() fuses into an existing cell, not overwrites",
          "[bonxai_local_map][task47]") {
  const double voxel_size = 5.0;
  const Eigen::Vector3d offset(1.5, 1.5, 1.5);
  auto part_a = random_cloud(30, 1.0, /*seed=*/48);
  auto part_b = random_cloud(20, 1.0, /*seed=*/49);
  for (auto& p : part_a) {
    p += offset;
  }
  for (auto& p : part_b) {
    p += offset;
  }
  std::vector<Eigen::Vector3d> all_points = part_a;
  all_points.insert(all_points.end(), part_b.begin(), part_b.end());

  auto reference_map = make_map(voxel_size);
  reference_map.update(all_points, Sophus::SE3d());

  auto aggregate_map = make_map(voxel_size);
  const VoxelGaussian gaussian_a = direct_welford(part_a);
  const VoxelGaussian gaussian_b = direct_welford(part_b);
  aggregate_map.merge_voxel_aggregate(gaussian_a.mean, gaussian_a.mean, gaussian_a.covariance_sum, gaussian_a.count);
  aggregate_map.merge_voxel_aggregate(gaussian_b.mean, gaussian_b.mean, gaussian_b.covariance_sum, gaussian_b.count);

  std::vector<visualizeInformation> reference_cells;
  reference_map.covariance_information(reference_cells);
  std::vector<visualizeInformation> aggregate_cells;
  aggregate_map.covariance_information(aggregate_cells);

  REQUIRE(reference_cells.size() == 1);
  REQUIRE(aggregate_cells.size() == 1);
  const auto& [ref_mean, ref_covariance, ref_count] = reference_cells.front();
  const auto& [agg_mean, agg_covariance, agg_count] = aggregate_cells.front();
  REQUIRE(ref_count == agg_count);
  REQUIRE(ref_mean.isApprox(agg_mean, 1e-9));
  REQUIRE(ref_covariance.isApprox(agg_covariance, 1e-9));
}

// Task 47: get_voxel_aggregate() is the read-side counterpart of merge_voxel_aggregate(), letting
// the windowed multi-scan registration fold the persistent map's existing knowledge of a voxel into
// its own fuse()/leave_one_out() computation.
TEST_CASE("BonxaiLocalMap: get_voxel_aggregate() returns nullopt for an absent voxel and the raw "
          "aggregate for a populated one",
          "[bonxai_local_map][task47]") {
  const double voxel_size = 5.0;
  const Eigen::Vector3d offset(1.5, 1.5, 1.5);
  auto points = random_cloud(50, 1.0, /*seed=*/50);
  for (auto& p : points) {
    p += offset;
  }

  auto map = make_map(voxel_size);
  REQUIRE_FALSE(map.get_voxel_aggregate(offset).has_value());

  map.update(points, Sophus::SE3d());
  const auto aggregate = map.get_voxel_aggregate(offset);
  REQUIRE(aggregate.has_value());

  const VoxelGaussian reference = direct_welford(points);
  REQUIRE(aggregate->count == reference.count);
  REQUIRE(aggregate->mean.isApprox(reference.mean, 1e-9));
  // update() feeds raw points through add_point()'s incremental Welford path, not
  // merge_voxel_aggregate() -- covariance_sum should still match a from-scratch Welford pass exactly.
  REQUIRE(aggregate->covariance_sum.isApprox(reference.covariance_sum, 1e-9));
}

// Follow-up investigation (2026-08-23, user-requested): get_voxel_aggregate()'s optional 27-cell
// (26 neighbors + itself) fallback, mirroring get_closest_neighbor()'s existing non-single-cell mode
// -- exercises all three cases: default (false) ignores a populated neighbor, true falls back to it
// when the exact voxel is empty, and true still prefers an exact match when one exists.
TEST_CASE("BonxaiLocalMap: get_voxel_aggregate() with search_neighbors_if_empty=false (default) "
          "ignores a populated neighbor",
          "[bonxai_local_map][task_followup]") {
  const double voxel_size = 5.0;
  const Eigen::Vector3d populated_offset(11.0, 11.0, 11.0); // voxel (2,2,2)
  const Eigen::Vector3d empty_query(16.0, 11.0, 11.0);      // voxel (3,2,2) -- a neighbor, itself empty

  auto points = random_cloud(50, 1.0, /*seed=*/51);
  for (auto& p : points) {
    p += populated_offset;
  }

  auto map = make_map(voxel_size);
  map.update(points, Sophus::SE3d());

  REQUIRE(map.get_voxel_aggregate(populated_offset).has_value());        // exact voxel has data
  REQUIRE_FALSE(map.get_voxel_aggregate(empty_query).has_value());       // default: exact-only
  REQUIRE_FALSE(map.get_voxel_aggregate(empty_query, false).has_value()); // explicit false: same
}

TEST_CASE("BonxaiLocalMap: get_voxel_aggregate(search_neighbors_if_empty=true) falls back to the "
          "closest populated neighbor when the exact voxel is empty",
          "[bonxai_local_map][task_followup]") {
  const double voxel_size = 5.0;
  const Eigen::Vector3d populated_offset(11.0, 11.0, 11.0);
  const Eigen::Vector3d empty_query(16.0, 11.0, 11.0); // neighbor voxel, itself empty

  auto points = random_cloud(50, 1.0, /*seed=*/51);
  for (auto& p : points) {
    p += populated_offset;
  }

  auto map = make_map(voxel_size);
  map.update(points, Sophus::SE3d());

  const auto fallback = map.get_voxel_aggregate(empty_query, /*search_neighbors_if_empty=*/true);
  const auto exact = map.get_voxel_aggregate(populated_offset);
  REQUIRE(fallback.has_value());
  REQUIRE(exact.has_value());
  REQUIRE(fallback->count == exact->count);
  REQUIRE(fallback->mean.isApprox(exact->mean, 1e-9));
}

TEST_CASE("BonxaiLocalMap: get_voxel_aggregate(search_neighbors_if_empty=true) still prefers an "
          "exact match over any neighbor",
          "[bonxai_local_map][task_followup]") {
  const double voxel_size = 5.0;
  const Eigen::Vector3d exact_offset(11.0, 11.0, 11.0);
  const Eigen::Vector3d neighbor_offset(16.0, 11.0, 11.0);

  auto exact_points = random_cloud(50, 1.0, /*seed=*/52);
  for (auto& p : exact_points) {
    p += exact_offset;
  }
  auto neighbor_points = random_cloud(50, 1.0, /*seed=*/53);
  for (auto& p : neighbor_points) {
    p += neighbor_offset;
  }

  auto map = make_map(voxel_size);
  map.update(exact_points, Sophus::SE3d());
  map.update(neighbor_points, Sophus::SE3d());

  const auto fallback = map.get_voxel_aggregate(exact_offset, /*search_neighbors_if_empty=*/true);
  const auto exact = map.get_voxel_aggregate(exact_offset, false);
  REQUIRE(fallback.has_value());
  REQUIRE(exact.has_value());
  REQUIRE(fallback->count == exact->count);
  REQUIRE(fallback->mean.isApprox(exact->mean, 1e-9));
}

// Task 47 perf refactor: voxel_size() is the single source of truth callers (MultiScanWindow) now
// derive their own voxel_size from, instead of an independently-passed value.
TEST_CASE("BonxaiLocalMap: voxel_size() returns the configured resolution", "[bonxai_local_map][task47]") {
  const double voxel_size = 0.37;
  auto map = make_map(voxel_size);
  REQUIRE(map.voxel_size() == Catch::Approx(voxel_size));
}

// Task 47 perf refactor: point_to_voxel() (used by MultiScanWindow/solve_window/window_scan) and
// Bonxai's own internal posToCoord() (used inside merge_voxel_aggregate()/get_voxel_aggregate()) are
// two independently-implemented, formula-identical floor-divide grids -- this black-box test
// confirms they agree on which points share a cell, guarding against a future divergence (e.g. a
// Bonxai version bump) without touching the vendored Bonxai submodule itself.
TEST_CASE("BonxaiLocalMap/point_to_voxel: points point_to_voxel() maps to the same key land in the "
          "same Bonxai cell, and a different key lands in a different cell",
          "[bonxai_local_map][task47]") {
  const double voxel_size = 0.5;
  auto map = make_map(voxel_size);
  const Eigen::Vector3d p1(0.10, 0.10, 0.10);
  const Eigen::Vector3d p2(0.40, 0.05, 0.20); // same point_to_voxel key as p1 at voxel_size=0.5
  const Eigen::Vector3d p3(0.60, 0.10, 0.10); // different key

  REQUIRE(cio_lio::map::point_to_voxel(p1, 1.0 / voxel_size) == cio_lio::map::point_to_voxel(p2, 1.0 / voxel_size));
  REQUIRE(cio_lio::map::point_to_voxel(p1, 1.0 / voxel_size) != cio_lio::map::point_to_voxel(p3, 1.0 / voxel_size));

  map.merge_voxel_aggregate(p1, p1, Eigen::Matrix3d::Zero(), 1);
  map.merge_voxel_aggregate(p2, p2, Eigen::Matrix3d::Zero(), 1);
  const auto agg_p1 = map.get_voxel_aggregate(p1);
  REQUIRE(agg_p1.has_value());
  REQUIRE(agg_p1->count == 2); // p1, p2 landed in the SAME Bonxai cell, as point_to_voxel() predicted

  map.merge_voxel_aggregate(p3, p3, Eigen::Matrix3d::Zero(), 1);
  const auto agg_p3 = map.get_voxel_aggregate(p3);
  REQUIRE(agg_p3->count == 1); // p3's cell is independent of p1/p2's
}
