// MIT License
//
// Copyright (c) 2026 Jacopo Cioni.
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

// Statistics of the scan means kept by the cell for the pose covariance L2 (TASK.md Tasks 67-68).

#include "cio_lio_map/bonxai_local_map.hpp"
#include "cio_lio_map/cell_model_config.hpp"
#include "cio_lio_map/covariance_informed_cell.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>
#include <sophus/se3.hpp>
#include <vector>

using cio_lio::map::BonxaiLocalMap;
using cio_lio::map::CellModelConfig;
using cio_lio::map::CoherenceStats;
using cio_lio::map::CovarianceInformedCell;
using cio_lio::map::localMapConfiguration;

namespace {

    class ScopedCellConfig {
        public:
            explicit ScopedCellConfig(const CellModelConfig& config) { CovarianceInformedCell::setModelConfig(config); }
            ~ScopedCellConfig() { CovarianceInformedCell::setModelConfig(CellModelConfig{}); }
            ScopedCellConfig(const ScopedCellConfig&) = delete;
            ScopedCellConfig& operator=(const ScopedCellConfig&) = delete;
    };

    CellModelConfig trackingConfig(bool scan_weight) {
        CellModelConfig config;
        config.track_coherence = true;
        config.map_scan_weight = scan_weight;
        config.map_min_scans = 1;
        return config;
    }

    // K groups of 1-8 points around a world point far from the origin: each scan's points are offset together by
    // ~1 cm (the dispersion B_c measures) and spread by ~10 cm inside the group.
    std::vector<std::vector<Eigen::Vector3d>> makeGroups(int scans, std::mt19937& rng) {
        const Eigen::Vector3d center(312.4, -207.9, 48.3);
        std::normal_distribution<double> offset(0.0, 0.01);
        std::normal_distribution<double> spread(0.0, 0.1);
        std::uniform_int_distribution<int> size(1, 8);
        std::vector<std::vector<Eigen::Vector3d>> groups;
        for (int s = 0; s < scans; ++s) {
            const Eigen::Vector3d shift(offset(rng), offset(rng), offset(rng));
            std::vector<Eigen::Vector3d> group;
            const int count = size(rng);
            for (int i = 0; i < count; ++i) {
                group.push_back(center + shift + Eigen::Vector3d(spread(rng), spread(rng), 0.2 * spread(rng)));
            }
            groups.push_back(group);
        }
        return groups;
    }

    Eigen::Vector3d groupMean(const std::vector<Eigen::Vector3d>& group) {
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        for (const Eigen::Vector3d& point : group) {
            sum += point;
        }
        return sum / static_cast<double>(group.size());
    }

} // namespace

TEST_CASE("CoherenceStats: B_c from the statistics equals the direct sum over the scan means", "[coherence]") {
    for (const bool scan_weight : {true, false}) {
        const ScopedCellConfig scoped(trackingConfig(scan_weight));
        std::mt19937 rng(67);
        const auto groups = makeGroups(25, rng);
        CovarianceInformedCell cell;
        for (const auto& group : groups) {
            cell.addScanGroup(group);
        }
        const CoherenceStats* stats = cell.coherence();
        REQUIRE(stats != nullptr);
        REQUIRE(stats->scans == 25);

        // Direct: B_c = sum_s (m_s - mu_c)(m_s - mu_c)^T about the cell's own (point-weighted) mean;
        // N_c = sum_s Sigma_s / m_s with the unbiased Sigma_s (groups of 2 points or more); sum_s 1 / m_s.
        Eigen::Vector3d means_sum = Eigen::Vector3d::Zero();
        Eigen::Matrix3d direct = Eigen::Matrix3d::Zero();
        Eigen::Matrix3d sampling = Eigen::Matrix3d::Zero();
        double inverse_points = 0.0;
        for (const auto& group : groups) {
            const Eigen::Vector3d offset = groupMean(group) - cell.mean();
            direct += offset * offset.transpose();
            means_sum += groupMean(group);
            const double m = static_cast<double>(group.size());
            inverse_points += 1.0 / m;
            if (group.size() >= 2) {
                Eigen::Matrix3d spread = Eigen::Matrix3d::Zero();
                for (const Eigen::Vector3d& point : group) {
                    spread += (point - groupMean(group)) * (point - groupMean(group)).transpose();
                }
                sampling += spread / (m - 1.0) / m;
            }
        }
        REQUIRE(stats->sampling.isApprox(sampling, 1e-12));
        REQUIRE(std::abs(stats->inverse_points - inverse_points) < 1e-12);
        const Eigen::Matrix3d from_stats = stats->scatterAbout(cell.mean());
        INFO("map_scan_weight " << scan_weight << "\ndirect\n" << direct << "\nstats\n" << from_stats);
        REQUIRE(from_stats.isApprox(direct, 1e-9));
        REQUIRE(stats->mean.isApprox(means_sum / 25.0, 1e-12));
        // With map_scan_weight every scan weighs 1 in total, so the cell's mean is the mean of the scan means.
        if (scan_weight) {
            REQUIRE((cell.mean() - stats->mean).norm() < 1e-9);
        }
    }
}

TEST_CASE("CoherenceStats: allocated only when tracked, copied with the cell", "[coherence]") {
    std::mt19937 rng(68);
    const auto groups = makeGroups(3, rng);
    {
        const ScopedCellConfig scoped(CellModelConfig{});
        CovarianceInformedCell cell;
        cell.addScanGroup(groups[0]);
        REQUIRE(cell.coherence() == nullptr);
    }
    const ScopedCellConfig scoped(trackingConfig(true));
    CovarianceInformedCell cell;
    cell.addScanGroup(groups[0]);
    CovarianceInformedCell copy = cell;
    REQUIRE(copy.coherence() != nullptr);
    REQUIRE(copy.coherence() != cell.coherence());
    copy.addScanGroup(groups[1]);
    REQUIRE(copy.coherence()->scans == 2);
    REQUIRE(cell.coherence()->scans == 1);
    // Bonxai creates a cell by assigning a fresh one: the slot's previous statistics go with it.
    copy = CovarianceInformedCell();
    REQUIRE(copy.coherence() == nullptr);

    // Through the map: each update is one scan for every cell it touches.
    BonxaiLocalMap<CovarianceInformedCell> map(localMapConfiguration{
        .voxel_size = 1.0, .clipping_distance = 1000.0, .single_cell_search = true, .clip_every = 1});
    for (const auto& group : groups) {
        map.update(group, Sophus::SE3d());
    }
    auto accessor = map.create_const_accessor();
    double distance = 0.0;
    const CovarianceInformedCell* mapped = map.get_closest_cell(accessor, groups[0][0], distance);
    REQUIRE(mapped != nullptr);
    REQUIRE(mapped->coherence() != nullptr);
    REQUIRE(mapped->coherence()->scans == mapped->scanCount());
}
