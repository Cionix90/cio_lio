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

#include "cio_lio_map/covariance_informed_cell.hpp"
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <vector>

using cio_lio::map::CovarianceInformedCell;
using cio_lio::map::visualizeInformation;

namespace {
std::vector<Eigen::Vector3d> random_points(size_t n, double extent, unsigned int seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dist(-extent, extent);
  std::vector<Eigen::Vector3d> points;
  points.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    points.emplace_back(dist(rng), dist(rng), dist(rng));
  }
  return points;
}

// Direct two-pass mean/covariance-sum computation, independent of CovarianceInformedCell's own
// Welford recurrence -- an external oracle for what merge_aggregate() should reproduce.
struct DirectAggregate {
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  Eigen::Matrix3d covariance_sum = Eigen::Matrix3d::Zero();
  int count = 0;
};

DirectAggregate compute_direct(const std::vector<Eigen::Vector3d>& points) {
  DirectAggregate agg;
  agg.count = static_cast<int>(points.size());
  if (points.empty()) {
    return agg;
  }
  for (const auto& p : points) {
    agg.mean += p;
  }
  agg.mean /= static_cast<double>(points.size());
  for (const auto& p : points) {
    const Eigen::Vector3d delta = p - agg.mean;
    agg.covariance_sum += delta * delta.transpose();
  }
  return agg;
}

visualizeInformation cell_info(const CovarianceInformedCell& cell) {
  visualizeInformation info;
  cell.get_information(info);
  return info;
}
} // namespace

TEST_CASE("CovarianceInformedCell: add_point matches a direct two-pass computation", "[covariance_informed_cell]") {
  const auto points = random_points(50, 3.0, /*seed=*/1);
  const auto direct = compute_direct(points);

  CovarianceInformedCell cell(points[0]);
  for (size_t i = 1; i < points.size(); ++i) {
    cell.add_point(points[i]);
  }
  const auto [mean, covariance, count] = cell_info(cell);

  REQUIRE(mean.isApprox(direct.mean, 1e-9));
  REQUIRE(count == direct.count);
  // compute_covariance() divides by (count - 1) and adds a small ridge term -- compare against
  // the same normalization instead of the raw covariance_sum, which get_information() never exposes.
  const Eigen::Matrix3d expected_covariance =
      direct.covariance_sum / (static_cast<double>(direct.count) - 1) + 1e-4 * Eigen::Matrix3d::Identity();
  REQUIRE(covariance.isApprox(expected_covariance, 1e-9));
}

TEST_CASE("CovarianceInformedCell: merge_aggregate matches feeding every point through add_point",
          "[covariance_informed_cell]") {
  const auto points = random_points(80, 4.0, /*seed=*/2);
  const auto direct = compute_direct(points);

  CovarianceInformedCell point_by_point(points[0]);
  for (size_t i = 1; i < points.size(); ++i) {
    point_by_point.add_point(points[i]);
  }

  CovarianceInformedCell via_merge;
  via_merge.merge_aggregate(direct.mean, direct.covariance_sum, direct.count);

  const auto [pbp_mean, pbp_cov, pbp_count] = cell_info(point_by_point);
  const auto [merged_mean, merged_cov, merged_count] = cell_info(via_merge);

  REQUIRE(pbp_count == merged_count);
  REQUIRE(pbp_mean.isApprox(merged_mean, 1e-9));
  REQUIRE(pbp_cov.isApprox(merged_cov, 1e-9));
}

TEST_CASE("CovarianceInformedCell: merge_aggregate combining two partial aggregates matches one full aggregate",
          "[covariance_informed_cell]") {
  const auto points = random_points(100, 5.0, /*seed=*/3);
  const std::vector<Eigen::Vector3d> part_a(points.begin(), points.begin() + 37);
  const std::vector<Eigen::Vector3d> part_b(points.begin() + 37, points.end());

  const auto agg_a = compute_direct(part_a);
  const auto agg_b = compute_direct(part_b);
  const auto agg_full = compute_direct(points);

  CovarianceInformedCell cell;
  cell.merge_aggregate(agg_a.mean, agg_a.covariance_sum, agg_a.count);
  cell.merge_aggregate(agg_b.mean, agg_b.covariance_sum, agg_b.count);

  CovarianceInformedCell reference;
  reference.merge_aggregate(agg_full.mean, agg_full.covariance_sum, agg_full.count);

  const auto [combined_mean, combined_cov, combined_count] = cell_info(cell);
  const auto [reference_mean, reference_cov, reference_count] = cell_info(reference);

  REQUIRE(combined_count == reference_count);
  REQUIRE(combined_mean.isApprox(reference_mean, 1e-9));
  REQUIRE(combined_cov.isApprox(reference_cov, 1e-9));
}

TEST_CASE("CovarianceInformedCell: merge_aggregate with other_count <= 0 is a no-op", "[covariance_informed_cell]") {
  const auto points = random_points(10, 2.0, /*seed=*/4);
  CovarianceInformedCell cell(points[0]);
  for (size_t i = 1; i < points.size(); ++i) {
    cell.add_point(points[i]);
  }
  const auto [mean_before, cov_before, count_before] = cell_info(cell);

  cell.merge_aggregate(Eigen::Vector3d(100.0, 100.0, 100.0), Eigen::Matrix3d::Identity(), 0);

  const auto [mean_after, cov_after, count_after] = cell_info(cell);
  REQUIRE(count_before == count_after);
  REQUIRE(mean_before.isApprox(mean_after, 1e-12));
  REQUIRE(cov_before.isApprox(cov_after, 1e-12));
}

TEST_CASE("CovarianceInformedCell: merge_aggregate into a fresh default-constructed cell adopts the aggregate as-is",
          "[covariance_informed_cell]") {
  const Eigen::Vector3d mean(1.0, -2.0, 3.0);
  const Eigen::Matrix3d covariance_sum = Eigen::Matrix3d::Identity() * 2.0;

  CovarianceInformedCell cell;
  cell.merge_aggregate(mean, covariance_sum, 5);

  const auto [result_mean, result_covariance, result_count] = cell_info(cell);
  REQUIRE(result_count == 5);
  REQUIRE(result_mean.isApprox(mean, 1e-12));
  const Eigen::Matrix3d expected_covariance = covariance_sum / 4.0 + 1e-4 * Eigen::Matrix3d::Identity();
  REQUIRE(result_covariance.isApprox(expected_covariance, 1e-9));
}
