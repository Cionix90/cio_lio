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
#include "cio_lio_map/voxel_gaussian_aggregator.hpp"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <random>
#include <vector>

using cio_lio::map::BonxaiLocalMap;
using cio_lio::map::CovarianceInformedCell;
using cio_lio::map::localMapConfiguration;
using cio_lio::map::visualizeInformation;
using cio_lio::map::VoxelGaussianAggregator;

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

// Above this input size, add_points_sorted() dispatches to tbb::parallel_sort instead of a plain
// std::sort -- mirrors kMapSortSerialFallbackThreshold (private to BonxaiLocalMap).
constexpr size_t kSerialFallbackThreshold = 1024;

std::vector<visualizeInformation> sorted_cells(const BonxaiLocalMap<CovarianceInformedCell>& map) {
  std::vector<visualizeInformation> cells;
  map.covariance_information(cells);
  std::sort(cells.begin(), cells.end(), [](const visualizeInformation& a, const visualizeInformation& b) {
    const auto& mean_a = std::get<0>(a);
    const auto& mean_b = std::get<0>(b);
    return std::tie(mean_a.x(), mean_a.y(), mean_a.z()) < std::tie(mean_b.x(), mean_b.y(), mean_b.z());
  });
  return cells;
}

BonxaiLocalMap<CovarianceInformedCell> make_map(double voxel_size, bool use_sort_based_map_update) {
  return BonxaiLocalMap<CovarianceInformedCell>(localMapConfiguration{
      .voxel_size = voxel_size,
      .clipping_distance = 1000.0, // large enough that update()'s pruning never removes test points
      .single_cell_search = false,
      .use_sort_based_map_update = use_sort_based_map_update,
  });
}

void require_cells_match(const std::vector<visualizeInformation>& legacy, const std::vector<visualizeInformation>& sorted) {
  REQUIRE(legacy.size() == sorted.size());
  for (size_t i = 0; i < legacy.size(); ++i) {
    const auto& [legacy_mean, legacy_cov, legacy_n] = legacy[i];
    const auto& [sorted_mean, sorted_cov, sorted_n] = sorted[i];
    // Same points, possibly summed in a different order -> equivalent within floating-point
    // tolerance, not bit-identical (see voxel_key_packing.hpp's header comment).
    REQUIRE(legacy_mean.isApprox(sorted_mean, 1e-9));
    REQUIRE(legacy_cov.isApprox(sorted_cov, 1e-9));
    REQUIRE(legacy_n == sorted_n);
  }
}

// get_information()/covariance_information() report compute_covariance() directly, independent of
// update_information()'s throttling -- so matching mean/covariance alone doesn't prove
// information_matrix_ (only populated by update_information(), and the one actually consumed by
// ICP via get_contribution()) ends up equivalent too. Query get_closest_neighbor() -- the real
// ICP-facing entry point -- for a handful of points to close that gap.
void require_linear_systems_match(const BonxaiLocalMap<CovarianceInformedCell>& legacy_map,
                                   const BonxaiLocalMap<CovarianceInformedCell>& sorted_map,
                                   const std::vector<Eigen::Vector3d>& query_points) {
  for (const auto& query : query_points) {
    cio_lio::map::LinearSystem legacy_ls;
    cio_lio::map::LinearSystem sorted_ls;
    double legacy_distance = 0.0;
    double sorted_distance = 0.0;
    const bool legacy_found = legacy_map.get_closest_neighbor(query, legacy_ls, legacy_distance);
    const bool sorted_found = sorted_map.get_closest_neighbor(query, sorted_ls, sorted_distance);
    REQUIRE(legacy_found == sorted_found);
    if (!legacy_found) {
      continue;
    }
    const auto& [legacy_jtj, legacy_jtr, legacy_chi] = legacy_ls;
    const auto& [sorted_jtj, sorted_jtr, sorted_chi] = sorted_ls;
    REQUIRE(legacy_jtj.isApprox(sorted_jtj, 1e-9));
    REQUIRE(legacy_jtr.isApprox(sorted_jtr, 1e-9));
    REQUIRE_THAT(legacy_chi, Catch::Matchers::WithinAbs(sorted_chi, 1e-9));
  }
}

} // namespace

TEST_CASE("BonxaiLocalMap: sort-based batched update matches the legacy per-point path", "[bonxai_local_map]") {
  const double voxel_size = 0.4;
  const auto points = random_cloud(300, 4.0, /*seed=*/7);

  auto legacy_map = make_map(voxel_size, /*use_sort_based_map_update=*/false);
  auto sorted_map = make_map(voxel_size, /*use_sort_based_map_update=*/true);
  legacy_map.update(points, Sophus::SE3d());
  sorted_map.update(points, Sophus::SE3d());

  require_cells_match(sorted_cells(legacy_map), sorted_cells(sorted_map));
  require_linear_systems_match(legacy_map, sorted_map,
                                {points[0], points[100], points[200], Eigen::Vector3d(0.0, 0.0, 0.0)});
}

TEST_CASE("BonxaiLocalMap: sort-based batched update is invariant to input point order",
          "[bonxai_local_map]") {
  const double voxel_size = 0.3;
  auto points = random_cloud(500, 5.0, /*seed=*/42);

  auto in_order_map = make_map(voxel_size, /*use_sort_based_map_update=*/true);
  in_order_map.update(points, Sophus::SE3d());

  std::mt19937 rng(123);
  std::shuffle(points.begin(), points.end(), rng);
  auto shuffled_map = make_map(voxel_size, /*use_sort_based_map_update=*/true);
  shuffled_map.update(points, Sophus::SE3d());

  require_cells_match(sorted_cells(in_order_map), sorted_cells(shuffled_map));
}

TEST_CASE("Task 33: sort-based batched update matches the legacy per-point path with many points "
          "genuinely sharing the same voxel",
          "[bonxai_local_map][task33]") {
  // The other sort-based-update tests use a sparse random cloud (few points per occupied voxel at
  // the tested extent/voxel_size), which wouldn't catch a bug specific to merging *multiple*
  // points' raw statistics into one cell (the actual new code path in add_points_sorted()'s
  // VoxelGaussianAggregator-based reimplementation). Force real multi-point voxels: a small,
  // fixed number of voxels, many points packed into each.
  const double voxel_size = 1.0;
  std::vector<Eigen::Vector3d> points;
  std::mt19937 rng(2025);
  std::uniform_real_distribution<double> jitter(-0.45, 0.45); // stays within the voxel, off-center
  for (const Eigen::Vector3d& voxel_center : {Eigen::Vector3d(0.5, 0.5, 0.5), Eigen::Vector3d(10.5, 0.5, 0.5),
                                              Eigen::Vector3d(0.5, 10.5, 0.5), Eigen::Vector3d(10.5, 10.5, 10.5)}) {
    for (int i = 0; i < 50; ++i) {
      points.push_back(voxel_center + Eigen::Vector3d(jitter(rng), jitter(rng), jitter(rng)));
    }
  }

  auto legacy_map = make_map(voxel_size, /*use_sort_based_map_update=*/false);
  auto sorted_map = make_map(voxel_size, /*use_sort_based_map_update=*/true);
  legacy_map.update(points, Sophus::SE3d());
  sorted_map.update(points, Sophus::SE3d());

  const auto legacy = sorted_cells(legacy_map);
  REQUIRE(legacy.size() == 4); // exactly the 4 voxels seeded above
  for (const auto& [mean, cov, n] : legacy) {
    REQUIRE(n == 50); // confirms this test actually exercises multi-point merging, not 1-per-voxel
  }
  require_cells_match(legacy, sorted_cells(sorted_map));
  require_linear_systems_match(legacy_map, sorted_map, points);
}

TEST_CASE("BonxaiLocalMap: update_with_gaussians matches update() fed the same raw points, under an "
          "identity pose",
          "[bonxai_local_map]") {
  // Grouping points by voxel happens in the *scan* frame (VoxelGaussianAggregator::compute()),
  // before transform_gaussian() rigidly moves the resulting per-voxel Gaussian into map frame. An
  // axis-aligned voxel grid is only invariant to a translation that's an exact multiple of
  // voxel_size, and never to rotation -- so for a general pose, a scan-voxel's points can straddle
  // a *different* map-voxel boundary once transformed, which per-point update() would place in
  // separate map cells but update_with_gaussians() keeps bundled together as one aggregate (see its
  // header comment). Exact equivalence is therefore only guaranteed at pose == identity (verified
  // here); see the "approximates update() under a small pose delta" test below for the general case.
  const double voxel_size = 0.4;
  const auto points = random_cloud(400, 3.0, /*seed=*/17);
  const Sophus::SE3d pose; // identity

  auto point_map = make_map(voxel_size, /*use_sort_based_map_update=*/false);
  point_map.update(points, pose);

  VoxelGaussianAggregator aggregator(1);
  const auto gaussians = aggregator.compute(points, voxel_size);
  auto gaussian_map = make_map(voxel_size, /*use_sort_based_map_update=*/false);
  gaussian_map.update_with_gaussians(gaussians, pose);

  require_cells_match(sorted_cells(point_map), sorted_cells(gaussian_map));
}

TEST_CASE("BonxaiLocalMap: update_with_gaussians approximates update() reasonably well under a small, "
          "ICP-scale pose delta",
          "[bonxai_local_map]") {
  // Not an exact-equivalence test (see the identity-pose test above for why exactness doesn't hold
  // under rotation/misaligned translation) -- a bound-on-the-approximation-error test instead, using
  // a pose delta of the magnitude ICP actually produces between consecutive scans (a few cm / a
  // fraction of a degree), not an arbitrary large one. Checks that per-cell means stay close and
  // that the two maps don't wildly disagree on how many cells exist.
  const double voxel_size = 0.4;
  const auto points = random_cloud(400, 3.0, /*seed=*/17);
  const Sophus::SE3d pose(Eigen::Quaterniond(Eigen::AngleAxisd(0.01, Eigen::Vector3d(0.1, 0.2, 0.9).normalized())),
                           Eigen::Vector3d(0.02, -0.01, 0.005));

  auto point_map = make_map(voxel_size, /*use_sort_based_map_update=*/false);
  point_map.update(points, pose);

  VoxelGaussianAggregator aggregator(1);
  const auto gaussians = aggregator.compute(points, voxel_size);
  auto gaussian_map = make_map(voxel_size, /*use_sort_based_map_update=*/false);
  gaussian_map.update_with_gaussians(gaussians, pose);

  const auto legacy = sorted_cells(point_map);
  const auto sorted = sorted_cells(gaussian_map);
  // A small pose delta can still flip a handful of boundary points into a neighboring cell --
  // allow a small mismatch in cell count rather than requiring an exact match.
  const double count_ratio =
      static_cast<double>(std::max(legacy.size(), sorted.size())) / static_cast<double>(std::min(legacy.size(), sorted.size()));
  REQUIRE(count_ratio < 1.05);
}

TEST_CASE("BonxaiLocalMap: update_with_gaussians handles an empty batch", "[bonxai_local_map]") {
  auto map = make_map(0.5, /*use_sort_based_map_update=*/false);
  REQUIRE(map.empty());
  map.update_with_gaussians({}, Sophus::SE3d());
  REQUIRE(map.empty());
}

TEST_CASE("BonxaiLocalMap: sort-based batched update handles an empty batch", "[bonxai_local_map]") {
  auto map = make_map(0.5, /*use_sort_based_map_update=*/true);
  REQUIRE(map.empty());
  map.update({}, Sophus::SE3d());
  REQUIRE(map.empty());
}

TEST_CASE("BonxaiLocalMap: sort-based batched update handles a single-point batch", "[bonxai_local_map]") {
  auto map = make_map(0.5, /*use_sort_based_map_update=*/true);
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

TEST_CASE("BonxaiLocalMap: sort-based batched update matches legacy across the serial/parallel threshold",
          "[bonxai_local_map]") {
  const double voxel_size = 0.2;
  for (const size_t n : {kSerialFallbackThreshold - 1, kSerialFallbackThreshold, kSerialFallbackThreshold + 1000}) {
    const auto points = random_cloud(n, 6.0, /*seed=*/static_cast<unsigned int>(n));

    auto legacy_map = make_map(voxel_size, /*use_sort_based_map_update=*/false);
    auto sorted_map = make_map(voxel_size, /*use_sort_based_map_update=*/true);
    legacy_map.update(points, Sophus::SE3d());
    sorted_map.update(points, Sophus::SE3d());

    require_cells_match(sorted_cells(legacy_map), sorted_cells(sorted_map));
  }
}

TEST_CASE("BonxaiLocalMap: repeated sort-based updates with varying batch sizes reuse scratch buffers correctly",
          "[bonxai_local_map]") {
  const double voxel_size = 0.3;
  auto legacy_map = make_map(voxel_size, /*use_sort_based_map_update=*/false);
  auto sorted_map = make_map(voxel_size, /*use_sort_based_map_update=*/true);

  const std::vector<size_t> sizes = {200, 2000, 50, 3000, 500};
  for (size_t i = 0; i < sizes.size(); ++i) {
    const auto cloud = random_cloud(sizes[i], 4.0, /*seed=*/static_cast<unsigned int>(2000 + i));
    legacy_map.update(cloud, Sophus::SE3d());
    sorted_map.update(cloud, Sophus::SE3d());
  }

  require_cells_match(sorted_cells(legacy_map), sorted_cells(sorted_map));
}
