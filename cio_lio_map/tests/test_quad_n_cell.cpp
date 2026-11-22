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

#include "cio_lio_map/bonxai_local_map.hpp"
#include "cio_lio_map/cell_model_config.hpp"
#include "cio_lio_map/covariance_informed_cell.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <map>
#include <random>
#include <sophus/se3.hpp>
#include <tbb/global_control.h>
#include <tuple>
#include <vector>

// Map A cell (planes and gaussians) and the grouped map update.

using cio_lio::map::BonxaiLocalMap;
using cio_lio::map::CellModel;
using cio_lio::map::CellModelConfig;
using cio_lio::map::CovarianceInformedCell;
using cio_lio::map::LinearSystem;
using cio_lio::map::localMapConfiguration;
using cio_lio::map::visualizeInformation;

namespace {

    // Sets the process-wide cell configuration for one test and restores the default afterwards.
    class ScopedCellConfig {
        public:
            explicit ScopedCellConfig(const CellModelConfig& config) { CovarianceInformedCell::setModelConfig(config); }
            ~ScopedCellConfig() { CovarianceInformedCell::setModelConfig(CellModelConfig{}); }
            ScopedCellConfig(const ScopedCellConfig&) = delete;
            ScopedCellConfig& operator=(const ScopedCellConfig&) = delete;
    };

    // The default (shipped) configuration without the robust weight, so contributions are plain J^T Omega J.
    CellModelConfig unweightedConfig() {
        CellModelConfig config;
        config.robust_scale = 0.0;
        return config;
    }

    using Sampler = std::vector<Eigen::Vector3d> (*)(std::mt19937&, int);

    std::vector<Eigen::Vector3d> thinPlane(std::mt19937& rng, int count) {
        std::uniform_real_distribution<double> uniform(0.1, 0.9);
        std::normal_distribution<double> noise(0.0, 0.005);
        std::vector<Eigen::Vector3d> points;
        for (int i = 0; i < count; ++i) {
            points.emplace_back(uniform(rng), uniform(rng), 0.5 + noise(rng));
        }
        return points;
    }

    std::vector<Eigen::Vector3d> volume(std::mt19937& rng, int count) {
        std::uniform_real_distribution<double> uniform(0.1, 0.9);
        std::vector<Eigen::Vector3d> points;
        for (int i = 0; i < count; ++i) {
            points.emplace_back(uniform(rng), uniform(rng), uniform(rng));
        }
        return points;
    }

    CovarianceInformedCell feedScans(Sampler sampler, int scans, int points_per_scan, unsigned seed = 7) {
        std::mt19937 rng(seed);
        CovarianceInformedCell cell;
        for (int s = 0; s < scans; ++s) {
            const auto points = sampler(rng, points_per_scan);
            cell.addScanGroup(points);
        }
        return cell;
    }

    Eigen::Matrix<double, 3, 6> pointJacobian(const Sophus::SE3d& pose, const Eigen::Vector3d& point_local) {
        Eigen::Matrix<double, 3, 6> j;
        j.block<3, 3>(0, 0) = pose.rotationMatrix();
        j.block<3, 3>(0, 3) = -pose.rotationMatrix() * Sophus::SO3d::hat(point_local);
        return j;
    }

    // Central-difference gradient of energy(pose * Exp(xi)) at xi = 0.
    template <typename Energy>
    Eigen::Matrix<double, 6, 1> numericGradient(const Sophus::SE3d& pose, Energy energy) {
        constexpr double STEP = 1e-6;
        Eigen::Matrix<double, 6, 1> gradient;
        for (int k = 0; k < 6; ++k) {
            Eigen::Matrix<double, 6, 1> xi = Eigen::Matrix<double, 6, 1>::Zero();
            xi[k] = STEP;
            gradient[k] = (energy(pose * Sophus::SE3d::exp(xi)) - energy(pose * Sophus::SE3d::exp(-xi))) / (2 * STEP);
        }
        return gradient;
    }

    // The information matrix of map A for a cell (plane along its normal, or gaussian), from its covariance.
    Eigen::Matrix3d expectedInformation(const CovarianceInformedCell& cell, double sigma) {
        const Eigen::Matrix3d covariance = cell.covariance();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
        const Eigen::Vector3d n = solver.eigenvectors().col(0);
        const Eigen::Matrix3d floor = 1e-3 * Eigen::Matrix3d::Identity();
        return cell.model() == CellModel::PLANE
            ? Eigen::Matrix3d(n * n.transpose() / (solver.eigenvalues()[0] + sigma * sigma) + floor)
            : Eigen::Matrix3d((covariance + sigma * sigma * Eigen::Matrix3d::Identity()).inverse() + floor);
    }

    std::vector<visualizeInformation> sortedCells(const BonxaiLocalMap<CovarianceInformedCell>& map) {
        std::vector<visualizeInformation> cells;
        map.covariance_information(cells);
        std::sort(cells.begin(), cells.end(), [](const auto& a, const auto& b) {
            const Eigen::Vector3d& ma = std::get<0>(a);
            const Eigen::Vector3d& mb = std::get<0>(b);
            return std::lexicographical_compare(ma.data(), ma.data() + 3, mb.data(), mb.data() + 3);
        });
        return cells;
    }

    std::vector<std::vector<Eigen::Vector3d>> randomScans(int scans, int points, unsigned seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> uniform(-6.0, 6.0);
        std::vector<std::vector<Eigen::Vector3d>> result(scans);
        for (auto& scan : result) {
            for (int i = 0; i < points; ++i) {
                scan.emplace_back(uniform(rng), uniform(rng), 0.3 * uniform(rng));
            }
        }
        return result;
    }
} // namespace

TEST_CASE("weighted covariance uses reliability weights", "[map_a_cell]") {
    std::mt19937 rng(3);
    CovarianceInformedCell cell;
    std::vector<std::pair<Eigen::Vector3d, double>> weighted;
    for (const int size : {1, 4, 7, 2, 10}) {
        const auto points = volume(rng, size);
        cell.addScanGroup(points);
        for (const auto& p : points) {
            weighted.emplace_back(p, std::min(1.0, 1.0 / size));
        }
    }
    double total = 0.0;
    double total_sq = 0.0;
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const auto& [p, w] : weighted) {
        total += w;
        total_sq += w * w;
        mean += w * p;
    }
    mean /= total;
    Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero();
    for (const auto& [p, w] : weighted) {
        scatter += w * (p - mean) * (p - mean).transpose();
    }
    const Eigen::Matrix3d expected = scatter / (total - total_sq / total);
    REQUIRE(cell.weightSum() == Catch::Approx(5.0));
    REQUIRE(cell.scanCount() == 5);
    REQUIRE((cell.mean() - mean).norm() < 1e-12);
    REQUIRE((cell.covariance() - expected).norm() < 1e-12);
}

TEST_CASE("per-scan group statistics stay accurate far from the origin over many scans", "[map_a_cell]") {
    // Task 58: a scan's group is merged as a whole (group mean and scatter, then a weighted Chan merge); compare
    // with a two-pass reference on a thin cell 600 m from the origin fed by 400 scans.
    std::mt19937 rng(17);
    std::uniform_int_distribution<int> group_size(1, 40);
    const Eigen::Vector3d offset(612.25, -347.5, 21.0);
    CovarianceInformedCell cell;
    std::vector<std::pair<Eigen::Vector3d, double>> weighted;
    for (int scan = 0; scan < 400; ++scan) {
        auto points = thinPlane(rng, group_size(rng));
        for (auto& p : points) {
            p += offset;
        }
        cell.addScanGroup(points);
        for (const auto& p : points) {
            weighted.emplace_back(p, std::min(1.0, 1.0 / static_cast<double>(points.size())));
        }
    }
    long double total = 0.0L;
    long double total_sq = 0.0L;
    Eigen::Matrix<long double, 3, 1> mean = Eigen::Matrix<long double, 3, 1>::Zero();
    for (const auto& [p, w] : weighted) {
        total += w;
        total_sq += static_cast<long double>(w) * w;
        mean += static_cast<long double>(w) * p.cast<long double>();
    }
    mean /= total;
    Eigen::Matrix<long double, 3, 3> scatter = Eigen::Matrix<long double, 3, 3>::Zero();
    for (const auto& [p, w] : weighted) {
        const Eigen::Matrix<long double, 3, 1> d = p.cast<long double>() - mean;
        scatter += static_cast<long double>(w) * d * d.transpose();
    }
    const Eigen::Matrix3d expected = (scatter / (total - total_sq / total)).cast<double>();
    REQUIRE(cell.scanCount() == 400);
    REQUIRE((cell.mean() - mean.cast<double>()).norm() < 1e-9);
    REQUIRE((cell.covariance() - expected).norm() < 1e-10 * expected.norm());
}

TEST_CASE("cells are inactive before map_min_scans", "[map_a_cell]") {
    const auto young = feedScans(thinPlane, 4, 30);
    REQUIRE(young.model() == CellModel::INACTIVE);
    REQUIRE_FALSE(young.isActive());
    LinearSystem ls;
    young.get_contribution(Eigen::Vector3d(0.5, 0.5, 0.5), Sophus::SE3d(), ls);
    REQUIRE(std::get<0>(ls).isZero());
    REQUIRE(std::get<1>(ls).isZero());
    const auto mature = feedScans(thinPlane, 5, 30);
    REQUIRE(mature.model() == CellModel::PLANE);
    REQUIRE(mature.isActive());
}

TEST_CASE("thin cells are planes, thick cells are gaussians", "[map_a_cell]") {
    REQUIRE(feedScans(thinPlane, 8, 30).model() == CellModel::PLANE);
    REQUIRE(feedScans(volume, 8, 30).model() == CellModel::GAUSSIAN);
}

TEST_CASE("the gaussian is picked without eigendecomposition exactly when lambda0 exceeds the threshold",
          "[map_a_cell]") {
    // Task 58: anisotropic blobs whose smallest standard deviation straddles sqrt(tau^2 + 1e-4) ~ 3.16 cm, so the
    // shortcut (sigma - c I positive definite) is exercised on both sides of the threshold.
    const double threshold = 0.03 * 0.03 + 1e-4;
    std::mt19937 rng(23);
    std::uniform_real_distribution<double> thin_std(0.02, 0.045);
    std::uniform_real_distribution<double> angle(-3.0, 3.0);
    std::normal_distribution<double> unit(0.0, 1.0);
    int gaussians = 0;
    int planes = 0;
    for (int trial = 0; trial < 500; ++trial) {
        const Eigen::Vector3d stds(0.2, 0.15, thin_std(rng));
        const Eigen::Matrix3d rotation = Sophus::SO3d::exp(Eigen::Vector3d(angle(rng), angle(rng), angle(rng))).matrix();
        CovarianceInformedCell cell;
        for (int scan = 0; scan < 6; ++scan) {
            std::vector<Eigen::Vector3d> points;
            for (int i = 0; i < 40; ++i) {
                points.push_back(Eigen::Vector3d(0.5, 0.5, 0.5) +
                                 rotation * Eigen::Vector3d(stds[0] * unit(rng), stds[1] * unit(rng), stds[2] * unit(rng)));
            }
            cell.addScanGroup(points);
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver;
        solver.computeDirect(cell.covariance());
        const double lambda0 = solver.eigenvalues()[0];
        if (std::abs(lambda0 - threshold) < 1e-12) {
            continue;
        }
        const CellModel expected = lambda0 > threshold ? CellModel::GAUSSIAN : CellModel::PLANE;
        REQUIRE(cell.model() == expected);
        (expected == CellModel::GAUSSIAN ? gaussians : planes) += 1;
    }
    REQUIRE(gaussians > 50);
    REQUIRE(planes > 50);
}

TEST_CASE("Task 85: with quad_n_cls_second a thin cell is a plane only if it is spread along lambda1 too",
          "[map_a_cell][task85]") {
    // Anisotropic blobs thin along one axis (5 mm) whose middle standard deviation straddles
    // sqrt(0.03^2 + 1e-4) ~ 3.16 cm: off, every one is a plane; on, the narrow ones become gaussians with the gaussian
    // information, the wide ones stay planes with the plane information.
    const double sigma = CellModelConfig{}.residual_sigma;
    const double threshold = 0.03 * 0.03 + 1e-4;
    std::mt19937 rng(29);
    std::uniform_real_distribution<double> middle_std(0.02, 0.045);
    std::uniform_real_distribution<double> angle(-3.0, 3.0);
    std::normal_distribution<double> unit(0.0, 1.0);
    std::vector<std::vector<std::vector<Eigen::Vector3d>>> blobs;
    for (int trial = 0; trial < 300; ++trial) {
        const Eigen::Vector3d stds(0.2, middle_std(rng), 0.005);
        const Eigen::Matrix3d rotation = Sophus::SO3d::exp(Eigen::Vector3d(angle(rng), angle(rng), angle(rng))).matrix();
        auto& scans = blobs.emplace_back();
        for (int scan = 0; scan < 6; ++scan) {
            auto& points = scans.emplace_back();
            for (int i = 0; i < 40; ++i) {
                points.push_back(Eigen::Vector3d(0.5, 0.5, 0.5) +
                                 rotation * Eigen::Vector3d(stds[0] * unit(rng), stds[1] * unit(rng), stds[2] * unit(rng)));
            }
        }
    }
    const auto build = [](const std::vector<std::vector<Eigen::Vector3d>>& scans) {
        CovarianceInformedCell cell;
        for (const auto& points : scans) {
            cell.addScanGroup(points);
        }
        return cell;
    };
    for (const auto& scans : blobs) {
        REQUIRE(build(scans).model() == CellModel::PLANE);
    }
    CellModelConfig config;
    config.quad_n_cls_second = 0.03;
    ScopedCellConfig guard(config);
    int gaussians = 0;
    int planes = 0;
    for (const auto& scans : blobs) {
        const auto cell = build(scans);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver;
        solver.computeDirect(cell.covariance());
        const double lambda1 = solver.eigenvalues()[1];
        if (std::abs(lambda1 - threshold) < 1e-12) {
            continue;
        }
        const CellModel expected = lambda1 > threshold ? CellModel::PLANE : CellModel::GAUSSIAN;
        REQUIRE(cell.model() == expected);
        LinearSystem ls;
        const Eigen::Vector3d point(0.6, 0.45, 0.52);
        cell.get_contribution(point, Sophus::SE3d(), ls);
        const Eigen::Matrix3d omega = expectedInformation(cell, sigma);
        const Eigen::Vector3d r = point - cell.mean();
        const double m2 = r.dot(omega * r);
        const double k = CellModelConfig{}.robust_scale;
        const double weight = 1.0 / ((1.0 + m2 / (k * k)) * (1.0 + m2 / (k * k)));
        REQUIRE((std::get<0>(ls).topLeftCorner<3, 3>() - weight * omega).norm() < 1e-8 * (1.0 + omega.norm()));
        (expected == CellModel::GAUSSIAN ? gaussians : planes) += 1;
    }
    REQUIRE(gaussians > 30);
    REQUIRE(planes > 30);
    // A line (narrow in two directions) is a gaussian, a wide plane stays a plane.
    REQUIRE(feedScans(thinPlane, 8, 30).model() == CellModel::PLANE);
}

TEST_CASE("Task 85: with quad_n_ratio a thin cell is a plane only if lambda1 > ratio * lambda0",
          "[map_a_cell][task85]") {
    // Blobs 1 cm thick whose middle standard deviation (3-6 cm) puts lambda1 / lambda0 on both sides of 20: off,
    // every one is a plane (thinner than the absolute 3 cm); on, those with lambda1 <= 20 lambda0 become gaussians.
    std::mt19937 rng(31);
    std::uniform_real_distribution<double> middle_std(0.03, 0.06);
    std::uniform_real_distribution<double> angle(-3.0, 3.0);
    std::normal_distribution<double> unit(0.0, 1.0);
    std::vector<std::vector<std::vector<Eigen::Vector3d>>> blobs;
    for (int trial = 0; trial < 300; ++trial) {
        const Eigen::Vector3d stds(0.2, middle_std(rng), 0.01);
        const Eigen::Matrix3d rotation = Sophus::SO3d::exp(Eigen::Vector3d(angle(rng), angle(rng), angle(rng))).matrix();
        auto& scans = blobs.emplace_back();
        for (int scan = 0; scan < 6; ++scan) {
            auto& points = scans.emplace_back();
            for (int i = 0; i < 40; ++i) {
                points.push_back(Eigen::Vector3d(0.5, 0.5, 0.5) +
                                 rotation * Eigen::Vector3d(stds[0] * unit(rng), stds[1] * unit(rng), stds[2] * unit(rng)));
            }
        }
    }
    const auto build = [](const std::vector<std::vector<Eigen::Vector3d>>& scans) {
        CovarianceInformedCell cell;
        for (const auto& points : scans) {
            cell.addScanGroup(points);
        }
        return cell;
    };
    for (const auto& scans : blobs) {
        REQUIRE(build(scans).model() == CellModel::PLANE);
    }
    CellModelConfig config;
    config.quad_n_ratio = 20.0;
    ScopedCellConfig guard(config);
    int gaussians = 0;
    int planes = 0;
    for (const auto& scans : blobs) {
        const auto cell = build(scans);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver;
        solver.computeDirect(cell.covariance());
        const double lambda0 = std::max(solver.eigenvalues()[0], 0.0);
        const double lambda1 = solver.eigenvalues()[1];
        if (std::abs(lambda1 - 20.0 * lambda0) < 1e-12) {
            continue;
        }
        const CellModel expected = lambda1 > 20.0 * lambda0 ? CellModel::PLANE : CellModel::GAUSSIAN;
        REQUIRE(cell.model() == expected);
        (expected == CellModel::GAUSSIAN ? gaussians : planes) += 1;
    }
    REQUIRE(gaussians > 30);
    REQUIRE(planes > 30);
    // A wide thin plane stays a plane, a volume stays a gaussian.
    REQUIRE(feedScans(thinPlane, 8, 30).model() == CellModel::PLANE);
    REQUIRE(feedScans(volume, 8, 30).model() == CellModel::GAUSSIAN);
}

TEST_CASE("plane and gaussian contributions are J^T Omega J and J^T Omega r", "[map_a_cell]") {
    ScopedCellConfig guard(unweightedConfig());
    const double sigma = CellModelConfig{}.residual_sigma;
    const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.2, 0.3)), Eigen::Vector3d(0.2, 0.1, -0.1));
    const Eigen::Vector3d point_local(0.4, 0.3, 0.7);

    for (const Sampler sampler : {thinPlane, volume}) {
        const auto cell = feedScans(sampler, 8, 40);
        const Eigen::Matrix3d omega = expectedInformation(cell, sigma);
        LinearSystem ls;
        cell.get_contribution(point_local, pose, ls);
        const auto& [H, b, chi] = ls;
        const auto j = pointJacobian(pose, point_local);
        const Eigen::Vector3d r = pose * point_local - cell.mean();
        REQUIRE((H - j.transpose() * omega * j).norm() < 1e-8 * (1.0 + H.norm()));
        REQUIRE((b - j.transpose() * omega * r).norm() < 1e-8 * (1.0 + b.norm()));
        REQUIRE(chi == Catch::Approx(r.squaredNorm()));

        const auto energy = [&](const Sophus::SE3d& p) {
            const Eigen::Vector3d res = p * point_local - cell.mean();
            return 0.5 * res.dot(omega * res);
        };
        REQUIRE((numericGradient(pose, energy) - b).norm() < 1e-5 * (1.0 + b.norm()));
    }
}

TEST_CASE("the Geman-McClure weight scales the contribution by 1 / (1 + m^2 / k^2)^2", "[map_a_cell]") {
    const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.05, 0.02, -0.1)), Eigen::Vector3d(0.03, -0.02, 0.01));
    for (const Sampler sampler : {thinPlane, volume}) {
        CovarianceInformedCell cell;
        LinearSystem plain;
        {
            ScopedCellConfig guard(unweightedConfig());
            cell = feedScans(sampler, 8, 40);
        }
        for (const Eigen::Vector3d& point_local : {Eigen::Vector3d(0.5, 0.45, 0.52), Eigen::Vector3d(0.3, 0.6, 0.9)}) {
            {
                ScopedCellConfig guard(unweightedConfig());
                cell.get_contribution(point_local, pose, plain);
            }
            LinearSystem robust;
            cell.get_contribution(point_local, pose, robust);  // default configuration: k = 3
            const double k = CellModelConfig{}.robust_scale;
            const Eigen::Vector3d r = pose * point_local - cell.mean();
            const double m_sq = r.dot(expectedInformation(cell, CellModelConfig{}.residual_sigma) * r);
            const double weight = std::pow(1.0 / (1.0 + m_sq / (k * k)), 2);
            REQUIRE(weight < 1.0);
            REQUIRE((std::get<0>(robust) - weight * std::get<0>(plain)).norm() < 1e-9 * (1.0 + std::get<0>(plain).norm()));
            REQUIRE((std::get<1>(robust) - weight * std::get<1>(plain)).norm() < 1e-9 * (1.0 + std::get<1>(plain).norm()));
            REQUIRE(std::get<2>(robust) == std::get<2>(plain));
        }
    }
}

TEST_CASE("map update groups a scan's points by voxel, one group per cell", "[map_a_map]") {
    // About 3 km per axis at 0.5 m: 13 key bits per axis, beyond the 32-bit compact key of the radix grouping.
    // Reference: points binned by floor(p / voxel), each bin one cell with the bin's count and mean.
    constexpr double VOXEL = 0.5;
    BonxaiLocalMap<CovarianceInformedCell> map(localMapConfiguration{.voxel_size = VOXEL, .clipping_distance = 1e5});
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> cluster(-1500, 1500);
    std::uniform_real_distribution<double> jitter(0.0, 1.0);
    std::vector<Eigen::Vector3d> scan;
    for (int c = 0; c < 300; ++c) {
        const Eigen::Vector3d center(cluster(rng), cluster(rng), cluster(rng));
        for (int i = 0; i < 20; ++i) {
            scan.push_back(center + Eigen::Vector3d(jitter(rng), jitter(rng), jitter(rng)));
        }
    }
    map.update(scan, Sophus::SE3d());

    std::map<std::tuple<long, long, long>, std::pair<Eigen::Vector3d, int>> bins;
    for (const Eigen::Vector3d& p : scan) {
        auto& [sum, count] = bins[{static_cast<long>(std::floor(p.x() / VOXEL)), static_cast<long>(std::floor(p.y() / VOXEL)),
                                   static_cast<long>(std::floor(p.z() / VOXEL))}];
        if (count == 0) {
            sum.setZero();
        }
        sum += p;
        ++count;
    }
    std::vector<std::pair<Eigen::Vector3d, int>> expected;
    for (const auto& [key, bin] : bins) {
        expected.emplace_back(bin.first / bin.second, bin.second);
    }
    std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) {
        return std::lexicographical_compare(a.first.data(), a.first.data() + 3, b.first.data(), b.first.data() + 3);
    });
    const auto cells = sortedCells(map);
    REQUIRE(cells.size() == expected.size());
    for (std::size_t i = 0; i < cells.size(); ++i) {
        REQUIRE((std::get<0>(cells[i]) - expected[i].first).norm() < 1e-9);
        REQUIRE(std::get<2>(cells[i]) == expected[i].second);
    }
}

TEST_CASE("parallel map update equals the single-thread one", "[map_a_map]") {
    localMapConfiguration config{.voxel_size = 1.0, .clipping_distance = 100.0};
    const auto scans = randomScans(25, 3000, 9);
    const auto build = [&](std::size_t threads) {
        tbb::global_control limit(tbb::global_control::max_allowed_parallelism, threads);
        BonxaiLocalMap<CovarianceInformedCell> map(config);
        for (const auto& scan : scans) {
            map.update(scan, Sophus::SE3d());
        }
        return sortedCells(map);
    };
    const auto serial = build(1);
    const auto parallel = build(4);
    REQUIRE(serial.size() == parallel.size());
    for (std::size_t i = 0; i < serial.size(); ++i) {
        REQUIRE(std::get<0>(serial[i]) == std::get<0>(parallel[i]));
        REQUIRE(std::get<1>(serial[i]) == std::get<1>(parallel[i]));
    }
}

TEST_CASE("far-cell removal skipping whole blocks keeps exactly the cells within the distance", "[map_a_map]") {
    // Cells around a clip origin away from 0, negative coordinates included; reference: the same map without
    // removal, filtered cell by cell on the distance of the mean.
    constexpr double CLIPPING = 37.0;
    const Sophus::SE3d pose(Sophus::SO3d(), Eigen::Vector3d(-20.0, 13.0, 1.0));
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> horizontal(-70.0, 70.0);
    std::uniform_real_distribution<double> vertical(-6.0, 6.0);
    std::vector<Eigen::Vector3d> scan;
    for (int i = 0; i < 60000; ++i) {
        scan.emplace_back(horizontal(rng), horizontal(rng), vertical(rng));
    }
    localMapConfiguration keep_all{.voxel_size = 0.5, .clipping_distance = 1e5};
    localMapConfiguration clipped_config = keep_all;
    clipped_config.clipping_distance = CLIPPING;
    BonxaiLocalMap<CovarianceInformedCell> reference(keep_all);
    BonxaiLocalMap<CovarianceInformedCell> clipped(clipped_config);
    reference.update(scan, pose);
    clipped.update(scan, pose);
    std::vector<visualizeInformation> expected;
    for (const auto& cell : sortedCells(reference)) {
        if ((std::get<0>(cell) - pose.translation()).norm() <= CLIPPING) {
            expected.push_back(cell);
        }
    }
    const auto kept = sortedCells(clipped);
    REQUIRE(expected.size() < sortedCells(reference).size());
    REQUIRE(kept.size() == expected.size());
    for (std::size_t i = 0; i < kept.size(); ++i) {
        REQUIRE(std::get<0>(kept[i]) == std::get<0>(expected[i]));
        REQUIRE(std::get<2>(kept[i]) == std::get<2>(expected[i]));
    }
}

TEST_CASE("far cells are removed from the mean, every clip_every updates", "[map_a_map]") {
    for (const int clip_every : {1, 3}) {
        localMapConfiguration config{.voxel_size = 1.0, .clipping_distance = 10.0, .clip_every = clip_every};
        BonxaiLocalMap<CovarianceInformedCell> map(config);
        const std::vector<Eigen::Vector3d> near{{0.5, 0.5, 0.5}, {1.5, 0.5, 0.5}};
        map.update(near, Sophus::SE3d());
        const Sophus::SE3d far(Sophus::SO3d(), Eigen::Vector3d(50.0, 0.0, 0.0));
        std::vector<Eigen::Vector3d> cloud;
        int updates_with_old_cells = 0;
        for (int k = 0; k < 4; ++k) {
            map.update(near, far);
            map.pointcloud(cloud);
            const bool old_present = std::any_of(cloud.begin(), cloud.end(),
                                                 [](const Eigen::Vector3d& p) { return p.x() < 10.0; });
            updates_with_old_cells += old_present ? 1 : 0;
        }
        // Removal runs on the first update for k = 1, on the second for k = 3 (the first update counted).
        REQUIRE(updates_with_old_cells == (clip_every == 1 ? 0 : 1));
    }
}

// ---- Task 81: the alignment sector, the uncertainty of a scan's alignment carried by its points into the cells ----

using cio_lio::map::AlignmentSector;
using cio_lio::map::CellNormal;
using Matrix6 = Eigen::Matrix<double, 6, 6>;

TEST_CASE("Task 81: a point's alignment sector is J Sigma J^T, the translation's ellipsoid plus the rotation's disc",
          "[alignment_sector]") {
    // Rotation only, pose at the origin: nothing along the line of sight, (range * sigma)^2 across it.
    Matrix6 rotation_covariance = Matrix6::Zero();
    rotation_covariance.bottomRightCorner<3, 3>() = 1e-6 * Eigen::Matrix3d::Identity();
    const AlignmentSector rotation_only(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), rotation_covariance);
    const double range = 40.0;
    const Eigen::Matrix3d disc = rotation_only.at(Eigen::Vector3d(range, 0.0, 0.0));
    REQUIRE(std::abs(disc(0, 0)) < 1e-15);
    REQUIRE(disc(1, 1) == Catch::Approx(range * range * 1e-6));
    REQUIRE(disc(2, 2) == Catch::Approx(range * range * 1e-6));
    REQUIRE(std::abs(disc(1, 2)) < 1e-15);

    // Translation only: the body-frame ellipsoid turned into the world, the same for every point.
    const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.3, -0.2, 0.9)), Eigen::Vector3d(5.0, -3.0, 1.0));
    Matrix6 translation_covariance = Matrix6::Zero();
    translation_covariance.topLeftCorner<3, 3>() = Eigen::Vector3d(4e-6, 1e-6, 9e-6).asDiagonal();
    const AlignmentSector translation_only(pose.rotationMatrix(), pose.translation(), translation_covariance);
    const Eigen::Matrix3d ellipsoid =
        pose.rotationMatrix() * translation_covariance.topLeftCorner<3, 3>() * pose.rotationMatrix().transpose();
    for (const Eigen::Vector3d& point : {Eigen::Vector3d(1.0, 2.0, 3.0), Eigen::Vector3d(-40.0, 7.0, 0.5)}) {
        REQUIRE((translation_only.at(point) - ellipsoid).norm() < 1e-18);
    }

    // Any covariance: J is the derivative of the world point carried by the perturbed pose T Exp(xi).
    std::mt19937 rng(81);
    std::normal_distribution<double> unit(0.0, 1.0);
    Matrix6 factor;
    for (int i = 0; i < 36; ++i) {
        factor.data()[i] = unit(rng);
    }
    const Matrix6 general_covariance = 1e-6 * factor * factor.transpose();
    const AlignmentSector general(pose.rotationMatrix(), pose.translation(), general_covariance);
    const Eigen::Vector3d point(30.0, -14.0, 2.5);
    const Eigen::Vector3d point_local = pose.inverse() * point;
    Eigen::Matrix<double, 3, 6> jacobian;
    constexpr double STEP = 1e-6;
    for (int k = 0; k < 6; ++k) {
        Eigen::Matrix<double, 6, 1> xi = Eigen::Matrix<double, 6, 1>::Zero();
        xi[k] = STEP;
        jacobian.col(k) =
            ((pose * Sophus::SE3d::exp(xi)) * point_local - (pose * Sophus::SE3d::exp(-xi)) * point_local) / (2 * STEP);
    }
    const Eigen::Matrix3d expected = jacobian * general_covariance * jacobian.transpose();
    REQUIRE((general.at(point) - expected).norm() < 1e-6 * expected.norm());

    // The mean over a group of points, from its mean and scatter only, equals the points' sectors one by one; the
    // group spans metres here so that the rotation's spread term is far from negligible.
    std::uniform_real_distribution<double> offset(-5.0, 5.0);
    std::vector<Eigen::Vector3d> group;
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    Eigen::Matrix3d one_by_one = Eigen::Matrix3d::Zero();
    for (int i = 0; i < 25; ++i) {
        group.push_back(point + Eigen::Vector3d(offset(rng), offset(rng), offset(rng)));
        mean += group.back();
        one_by_one += general.at(group.back());
    }
    mean /= static_cast<double>(group.size());
    one_by_one /= static_cast<double>(group.size());
    Eigen::Matrix3d moment = Eigen::Matrix3d::Zero();
    for (const Eigen::Vector3d& p : group) {
        moment += (p - mean) * (p - mean).transpose();
    }
    moment /= static_cast<double>(group.size());
    REQUIRE((general.meanOverPoints(mean, moment) - one_by_one).norm() < 1e-12 * one_by_one.norm());
    REQUIRE((general.at(mean) - one_by_one).norm() > 1e-3 * one_by_one.norm());
}

TEST_CASE("Task 81: the cell keeps the mean of its groups' sectors, which widens only its ICP spread",
          "[alignment_sector]") {
    const double sigma_sq = CellModelConfig{}.residual_sigma * CellModelConfig{}.residual_sigma;
    const Eigen::Matrix3d floor = CellModelConfig{}.information_floor_delta * Eigen::Matrix3d::Identity();
    for (const Sampler sampler : {thinPlane, volume}) {
        std::mt19937 rng(11);
        CovarianceInformedCell plain;
        CovarianceInformedCell widened;
        Eigen::Matrix3d expected_sector = Eigen::Matrix3d::Zero();
        constexpr int SCANS = 8;
        for (int scan = 0; scan < SCANS; ++scan) {
            const auto points = sampler(rng, 40);
            // Scans 20-27 m away, turning: every group brings a different sector (2-3 mm across at that range).
            const Sophus::SE3d pose(Sophus::SO3d::rotZ(0.3 * scan), Eigen::Vector3d(-20.0 - scan, 3.0, -1.5));
            Matrix6 covariance = Matrix6::Zero();
            covariance.diagonal() << 9e-6, 4e-6, 1e-6, 1e-8, 3e-8, 2e-8;
            const AlignmentSector sector(pose.rotationMatrix(), pose.translation(), covariance);
            plain.addScanGroup(points);
            widened.addScanGroupStatistics(points, sector);
            widened.update_information();
            // Every point's own sector, weighted 1/n (map_scan_weight).
            for (const Eigen::Vector3d& p : points) {
                expected_sector += sector.at(p) / static_cast<double>(points.size());
            }
        }
        // Each group weighs 1 (n points of weight 1/n): the mean over the groups.
        expected_sector /= SCANS;
        INFO((plain.model() == CellModel::PLANE ? "plane" : "gaussian"));
        REQUIRE(plain.alignmentSector().isZero());
        REQUIRE((widened.alignmentSector() - expected_sector).norm() < 1e-6 * expected_sector.norm());
        // The shape is untouched: same mean, covariance and model.
        REQUIRE(widened.model() == plain.model());
        REQUIRE(widened.mean() == plain.mean());
        REQUIRE(widened.covariance() == plain.covariance());
        const Eigen::Matrix3d sector = widened.alignmentSector();
        Eigen::Matrix3d expected;
        if (plain.model() == CellModel::PLANE) {
            const CellNormal shape = plain.thinnestDirection();
            const Eigen::Vector3d& n = shape.normal;
            expected = n * n.transpose() / (shape.lambda0 + sigma_sq + n.dot(sector * n)) + floor;
            // The plane's thickness and normal read back from its information without the sector.
            const CellNormal back = widened.thinnestDirection();
            REQUIRE(back.lambda0 == Catch::Approx(shape.lambda0).margin(1e-12));
            REQUIRE(std::abs(back.normal.dot(n)) == Catch::Approx(1.0).margin(1e-12));
        } else {
            expected = (plain.covariance() + sigma_sq * Eigen::Matrix3d::Identity() + sector).inverse() + floor;
        }
        REQUIRE((widened.information() - expected).norm() < 1e-9 * expected.norm());
        REQUIRE(widened.information().trace() < plain.information().trace());
    }
}

TEST_CASE("Task 81: a map update with no or a zero covariance is bit-identical, a covariance lowers the information",
          "[alignment_sector]") {
    ScopedCellConfig guard(unweightedConfig());  // plain J^T Omega J, so a wider spread always means less
    const localMapConfiguration config{.voxel_size = 1.0, .clipping_distance = 100.0};
    const auto scans = randomScans(8, 3000, 13);
    const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.02, -0.01, 0.4)), Eigen::Vector3d(1.0, -2.0, 0.3));
    Matrix6 covariance = Matrix6::Zero();
    covariance.diagonal() << 4e-6, 4e-6, 4e-6, 1e-8, 1e-8, 1e-8;
    BonxaiLocalMap<CovarianceInformedCell> plain(config);
    BonxaiLocalMap<CovarianceInformedCell> zero(config);
    BonxaiLocalMap<CovarianceInformedCell> widened(config);
    for (const auto& scan : scans) {
        plain.update(scan, pose);
        zero.update(scan, pose, Matrix6::Zero());
        widened.update(scan, pose, covariance);
    }
    int compared = 0;
    int lower = 0;
    for (int i = 0; i < 500; ++i) {
        const Eigen::Vector3d& query = scans[0][i];
        LinearSystem a;
        LinearSystem b;
        LinearSystem c;
        double distance = 0.0;
        const bool found = plain.get_closest_neighbor(query, pose, a, distance);
        REQUIRE(zero.get_closest_neighbor(query, pose, b, distance) == found);
        REQUIRE(widened.get_closest_neighbor(query, pose, c, distance) == found);
        if (!found) {
            continue;
        }
        ++compared;
        REQUIRE(std::get<0>(a) == std::get<0>(b));
        REQUIRE(std::get<1>(a) == std::get<1>(b));
        lower += std::get<0>(c).trace() < std::get<0>(a).trace() ? 1 : 0;
    }
    REQUIRE(compared > 100);
    REQUIRE(lower == compared);
}

TEST_CASE("Task 81: the map hands each cell its points' sectors, seen from the scan's pose", "[alignment_sector]") {
    CellModelConfig cell_config;
    cell_config.map_min_scans = 1;
    ScopedCellConfig guard(cell_config);
    BonxaiLocalMap<CovarianceInformedCell> map(localMapConfiguration{.voxel_size = 1.0, .clipping_distance = 1000.0});
    const Sophus::SE3d pose(Sophus::SO3d::rotZ(0.5), Eigen::Vector3d(3.0, -1.0, 0.2));
    // A patch of wall in one world voxel, about 40 m from the sensor, given to the map in the sensor frame.
    std::mt19937 rng(4);
    std::uniform_real_distribution<double> uniform(0.1, 0.9);
    std::vector<Eigen::Vector3d> world;
    std::vector<Eigen::Vector3d> scan;
    for (int i = 0; i < 30; ++i) {
        world.emplace_back(40.5, 20.0 + uniform(rng), uniform(rng));
        scan.push_back(pose.inverse() * world.back());
    }
    // Rotation only: per point sigma^2 (|d|^2 I - d d^T), d from the sensor to the point.
    const double sigma_sq = 1e-8;
    Matrix6 covariance = Matrix6::Zero();
    covariance.bottomRightCorner<3, 3>() = sigma_sq * Eigen::Matrix3d::Identity();
    map.update(scan, pose, covariance);
    auto accessor = map.create_const_accessor();
    double distance = 0.0;
    const CovarianceInformedCell* cell = map.get_closest_cell(accessor, world.front(), distance);
    REQUIRE(cell != nullptr);
    Eigen::Matrix3d expected = Eigen::Matrix3d::Zero();
    for (const Eigen::Vector3d& p : world) {
        const Eigen::Vector3d d = p - pose.translation();
        expected += sigma_sq * (d.squaredNorm() * Eigen::Matrix3d::Identity() - d * d.transpose());
    }
    expected /= static_cast<double>(world.size());
    const Eigen::Matrix3d sector = cell->alignmentSector();
    REQUIRE((sector - expected).norm() < 1e-6 * expected.norm());
    // Next to nothing along the line of sight (a patch 0.8 m wide at 40 m: its rays differ by about 1 degree).
    const Eigen::Vector3d sight = (cell->mean() - pose.translation()).normalized();
    REQUIRE(sight.dot(sector * sight) < 1e-3 * sector.trace());
}
