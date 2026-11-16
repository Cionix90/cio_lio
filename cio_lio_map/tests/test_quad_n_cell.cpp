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
#include "cio_lio_map/quadric_model.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <sophus/se3.hpp>
#include <tbb/global_control.h>
#include <vector>

using cio_lio::map::BonxaiLocalMap;
using cio_lio::map::CellModel;
using cio_lio::map::CellModelConfig;
using cio_lio::map::ClassificationMode;
using cio_lio::map::CovarianceInformedCell;
using cio_lio::map::LinearSystem;
using cio_lio::map::localMapConfiguration;
using cio_lio::map::ResidualType;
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

    CellModelConfig quadConfig(ClassificationMode mode) {
        CellModelConfig config;
        config.residual = ResidualType::QUAD_N;
        config.quad_n_cls_mode = mode;
        config.map_scan_weight = true;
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

    const Eigen::Vector3d SPHERE_CENTER{0.5, 0.5, -0.2};
    constexpr double SPHERE_RADIUS = 0.6;

    std::vector<Eigen::Vector3d> sphereCap(std::mt19937& rng, int count) {
        std::uniform_real_distribution<double> uniform(-0.35, 0.35);
        std::normal_distribution<double> noise(0.0, 0.002);
        std::vector<Eigen::Vector3d> points;
        for (int i = 0; i < count; ++i) {
            const double dx = uniform(rng);
            const double dy = uniform(rng);
            const Eigen::Vector3d on_surface =
                SPHERE_CENTER + Eigen::Vector3d(dx, dy, std::sqrt(SPHERE_RADIUS * SPHERE_RADIUS - dx * dx - dy * dy));
            const Eigen::Vector3d radial = (on_surface - SPHERE_CENTER).normalized();
            points.push_back(on_surface + noise(rng) * radial);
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

TEST_CASE("weighted covariance uses reliability weights", "[quad_n_cell]") {
    ScopedCellConfig guard(quadConfig(ClassificationMode::PLANE_OR_GAUSSIAN_ABSOLUTE));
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
    REQUIRE((cell.covariance() - expected).norm() < 1e-12);
}

TEST_CASE("per-scan group statistics stay accurate far from the origin over many scans", "[quad_n_cell]") {
    // Task 58: a scan's group is merged as a whole (group mean and scatter, then a weighted Chan merge); compare
    // with a two-pass reference on a thin cell 600 m from the origin fed by 400 scans.
    ScopedCellConfig guard(quadConfig(ClassificationMode::PLANE_OR_GAUSSIAN_ABSOLUTE));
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
    REQUIRE((cell.get_aggregate().mean - mean.cast<double>()).norm() < 1e-9);
    REQUIRE((cell.covariance() - expected).norm() < 1e-10 * expected.norm());
}

TEST_CASE("p2d grouped insertion equals point by point insertion", "[quad_n_cell]") {
    std::mt19937 rng(11);
    const auto points = volume(rng, 50);
    CovarianceInformedCell grouped;
    grouped.addScanGroup(points);
    CovarianceInformedCell sequential(points.front());
    for (std::size_t i = 1; i < points.size(); ++i) {
        sequential.add_point(points[i]);
    }
    sequential.update_information();
    const auto a = grouped.get_aggregate();
    const auto b = sequential.get_aggregate();
    REQUIRE(a.mean == b.mean);
    REQUIRE(a.covariance_sum == b.covariance_sum);
    REQUIRE(a.count == b.count);
}

TEST_CASE("cells are inactive before map_min_scans", "[quad_n_cell]") {
    ScopedCellConfig guard(quadConfig(ClassificationMode::PLANE_OR_GAUSSIAN_ABSOLUTE));
    const auto young = feedScans(thinPlane, 4, 30);
    REQUIRE(young.model() == CellModel::INACTIVE);
    REQUIRE_FALSE(young.isActive());
    const auto mature = feedScans(thinPlane, 5, 30);
    REQUIRE(mature.model() == CellModel::PLANE);
    REQUIRE(mature.isActive());
}

TEST_CASE("version A rules: plane or gaussian, no moments", "[quad_n_cell]") {
    {
        ScopedCellConfig guard(quadConfig(ClassificationMode::PLANE_OR_GAUSSIAN_ABSOLUTE));
        const auto plane = feedScans(thinPlane, 8, 30);
        const auto cube = feedScans(volume, 8, 30);
        REQUIRE(plane.model() == CellModel::PLANE);
        REQUIRE(cube.model() == CellModel::GAUSSIAN);
        REQUIRE_FALSE(plane.hasQuadricMoments());
        REQUIRE_FALSE(cube.hasQuadricMoments());
    }
    {
        ScopedCellConfig guard(quadConfig(ClassificationMode::PLANE_OR_GAUSSIAN_RELATIVE));
        REQUIRE(feedScans(thinPlane, 8, 30).model() == CellModel::PLANE);
        REQUIRE(feedScans(volume, 8, 30).model() == CellModel::GAUSSIAN);
        REQUIRE_FALSE(feedScans(volume, 8, 30).hasQuadricMoments());
    }
}

TEST_CASE("version B rule: thickness, then quadric must beat the plane", "[quad_n_cell]") {
    ScopedCellConfig guard(quadConfig(ClassificationMode::THICKNESS_WITH_QUADRIC));
    REQUIRE(feedScans(thinPlane, 25, 30).model() == CellModel::PLANE);
    REQUIRE(feedScans(volume, 25, 30).model() == CellModel::GAUSSIAN);
    // A curved cap is thicker than tau but not a volume: plane until weight 20, then quadric.
    REQUIRE(feedScans(sphereCap, 19, 30).model() == CellModel::PLANE);
    const auto cap = feedScans(sphereCap, 25, 30);
    REQUIRE(cap.model() == CellModel::QUADRIC);
    REQUIRE(cap.quadricFit() != nullptr);
    REQUIRE(cap.quadricFit()->error < 1e-4);
    // Thin cells never get fitted (§6.1 #6).
    REQUIRE(feedScans(thinPlane, 25, 30).quadricFit() == nullptr);
}

TEST_CASE("version C rules: quadric from weight 5 (mode 5) or 20 (mode 6)", "[quad_n_cell]") {
    {
        ScopedCellConfig guard(quadConfig(ClassificationMode::QUADRIC_OR_GAUSSIAN));
        REQUIRE(feedScans(sphereCap, 6, 30).model() == CellModel::QUADRIC);
        REQUIRE(feedScans(thinPlane, 6, 30).model() == CellModel::QUADRIC);
        REQUIRE(feedScans(volume, 6, 30).model() == CellModel::GAUSSIAN);
    }
    {
        ScopedCellConfig guard(quadConfig(ClassificationMode::QUADRIC_OR_GAUSSIAN_MATURE));
        REQUIRE(feedScans(sphereCap, 10, 30).model() == CellModel::PLANE);
        REQUIRE(feedScans(sphereCap, 22, 30).model() == CellModel::QUADRIC);
    }
}

TEST_CASE("mode 3 picks the gaussian without eigendecomposition exactly when lambda0 exceeds the threshold",
          "[quad_n_cell]") {
    // Task 58: anisotropic blobs whose smallest standard deviation straddles sqrt(tau^2 + 1e-4) ~ 3.16 cm, so the
    // shortcut (sigma - c I positive definite) is exercised on both sides of the threshold.
    ScopedCellConfig guard(quadConfig(ClassificationMode::PLANE_OR_GAUSSIAN_ABSOLUTE));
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

TEST_CASE("plane and gaussian information matrices follow §2.1", "[quad_n_cell]") {
    ScopedCellConfig guard(quadConfig(ClassificationMode::PLANE_OR_GAUSSIAN_ABSOLUTE));
    const double sigma_sq = 0.05 * 0.05;
    const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.2, 0.3)), Eigen::Vector3d(0.2, 0.1, -0.1));
    const Eigen::Vector3d point_local(0.4, 0.3, 0.7);

    for (const Sampler sampler : {thinPlane, volume}) {
        const auto cell = feedScans(sampler, 8, 40);
        const Eigen::Matrix3d sigma = cell.covariance();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(sigma);
        const Eigen::Vector3d n = solver.eigenvectors().col(0);
        const Eigen::Matrix3d omega = cell.model() == CellModel::PLANE
            ? Eigen::Matrix3d(n * n.transpose() / (solver.eigenvalues()[0] + sigma_sq) + 1e-3 * Eigen::Matrix3d::Identity())
            : Eigen::Matrix3d((sigma + sigma_sq * Eigen::Matrix3d::Identity()).inverse() + 1e-3 * Eigen::Matrix3d::Identity());
        visualizeInformation info;
        cell.get_information(info);
        const Eigen::Vector3d mean = std::get<0>(info);

        LinearSystem ls;
        cell.get_contribution(point_local, pose, ls);
        const auto& [H, b, chi] = ls;
        const auto j = pointJacobian(pose, point_local);
        const Eigen::Vector3d r = pose * point_local - mean;
        REQUIRE((H - j.transpose() * omega * j).norm() < 1e-8 * (1.0 + H.norm()));
        REQUIRE((b - j.transpose() * omega * r).norm() < 1e-8 * (1.0 + b.norm()));

        const auto energy = [&](const Sophus::SE3d& p) {
            const Eigen::Vector3d res = p * point_local - mean;
            return 0.5 * res.dot(omega * res);
        };
        REQUIRE((numericGradient(pose, energy) - b).norm() < 1e-5 * (1.0 + b.norm()));
    }
}

TEST_CASE("quadric fit recovers a sphere and the foot gives the euclidean distance", "[quad_n_cell]") {
    std::mt19937 rng(5);
    std::vector<Eigen::Vector3d> points;
    for (int s = 0; s < 30; ++s) {
        for (const auto& p : sphereCap(rng, 40)) {
            points.push_back(p);
        }
    }
    cio_lio::map::quadric::QuadricMoments moments;
    moments.origin = points.front();
    for (const auto& p : points) {
        cio_lio::map::quadric::addPoint(moments, p, 1.0, 1.0);
    }
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const auto& p : points) {
        mean += p;
    }
    mean /= static_cast<double>(points.size());
    Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero();
    for (const auto& p : points) {
        scatter += (p - mean) * (p - mean).transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(scatter);
    const auto fit = cio_lio::map::quadric::fitConstrained(moments, static_cast<double>(points.size()), mean,
                                                           solver.eigenvectors().col(0), {1.0, 0.01, 0.5});
    REQUIRE(fit.has_value());
    REQUIRE(fit->error < 2.0 * 0.002 * 0.002);

    for (const double offset : {-0.04, -0.01, 0.0, 0.015, 0.05}) {
        for (const Eigen::Vector3d& direction :
             {Eigen::Vector3d(0.0, 0.0, 1.0), Eigen::Vector3d(0.3, -0.2, 1.0).normalized(),
              Eigen::Vector3d(-0.25, 0.3, 1.0).normalized()}) {
            const Eigen::Vector3d query = SPHERE_CENTER + (SPHERE_RADIUS + offset) * direction;
            const double truth = std::abs(offset);
            const auto exact = cio_lio::map::quadric::foot(*fit, query - moments.origin, 30);
            const auto sampson = cio_lio::map::quadric::foot(*fit, query - moments.origin, 1);
            REQUIRE(std::abs(std::abs(exact.distance) - truth) < 2e-3);
            REQUIRE(std::abs(std::abs(sampson.distance) - truth) < 4e-3);
            REQUIRE(std::abs(exact.normal.dot(direction)) > 0.99);
        }
    }
}

TEST_CASE("quadric contribution matches a numeric gradient", "[quad_n_cell]") {
    ScopedCellConfig guard(quadConfig(ClassificationMode::QUADRIC_OR_GAUSSIAN));
    const auto cell = feedScans(sphereCap, 10, 60);
    REQUIRE(cell.model() == CellModel::QUADRIC);
    visualizeInformation info;
    cell.get_information(info);
    const Eigen::Vector3d mean = std::get<0>(info);
    const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.02, -0.01, 0.03)), Eigen::Vector3d(0.01, 0.0, 0.0));
    // Close to the centroid (alpha = 1) and 2 cm off the surface.
    const Eigen::Vector3d world = mean + Eigen::Vector3d(0.03, -0.02, 0.02);
    const Eigen::Vector3d point_local = pose.inverse() * world;

    LinearSystem ls;
    cell.get_contribution(point_local, pose, ls);
    const auto& [H, b, chi] = ls;
    const auto half_chi = [&](const Sophus::SE3d& p) {
        LinearSystem other;
        cell.get_contribution(point_local, p, other);
        return 0.5 * std::get<2>(other);
    };
    const Eigen::Matrix<double, 6, 1> gradient = numericGradient(pose, half_chi);
    // b = w J' r, gradient of chi/2 = J' r: same direction, ratio = weight.
    REQUIRE(gradient.norm() > 1e-6);
    REQUIRE(b.normalized().dot(gradient.normalized()) > 0.999);
    const double weight = b.norm() / gradient.norm();
    REQUIRE(weight > 0.0);
    REQUIRE((H - weight * (b / weight) * (b / weight).transpose() / (2.0 * std::get<2>(ls) / 2.0)).norm() <
            1e-6 * (1.0 + H.norm()));
}

TEST_CASE("moment cap leaves the covariance untouched", "[quad_n_cell]") {
    auto config = quadConfig(ClassificationMode::THICKNESS_WITH_QUADRIC);
    CovarianceInformedCell capped;
    CovarianceInformedCell full;
    {
        config.quad_n_mom_cap = 8;
        ScopedCellConfig guard(config);
        capped = feedScans(sphereCap, 25, 40);
    }
    {
        config.quad_n_mom_cap = 0;
        ScopedCellConfig guard(config);
        full = feedScans(sphereCap, 25, 40);
    }
    REQUIRE(capped.get_aggregate().mean == full.get_aggregate().mean);
    REQUIRE(capped.get_aggregate().covariance_sum == full.get_aggregate().covariance_sum);
    REQUIRE(capped.quadricFit() != nullptr);
    REQUIRE(capped.quadricFit()->theta != full.quadricFit()->theta);
}

TEST_CASE("grouped map update equals the point-by-point map (p2d)", "[quad_n_map]") {
    localMapConfiguration legacy_config{.voxel_size = 1.0, .clipping_distance = 100.0};
    localMapConfiguration grouped_config = legacy_config;
    grouped_config.grouped_update = true;
    BonxaiLocalMap<CovarianceInformedCell> legacy(legacy_config);
    BonxaiLocalMap<CovarianceInformedCell> grouped(grouped_config);
    const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.4)), Eigen::Vector3d(1.0, 2.0, 0.0));
    for (const auto& scan : randomScans(6, 2000, 21)) {
        legacy.update(scan, pose);
        grouped.update(scan, pose);
    }
    const auto a = sortedCells(legacy);
    const auto b = sortedCells(grouped);
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(std::get<0>(a[i]) == std::get<0>(b[i]));
        REQUIRE(std::get<1>(a[i]) == std::get<1>(b[i]));
        REQUIRE(std::get<2>(a[i]) == std::get<2>(b[i]));
    }
}

TEST_CASE("parallel grouped update equals the single-thread one", "[quad_n_map]") {
    ScopedCellConfig guard(quadConfig(ClassificationMode::THICKNESS_WITH_QUADRIC));
    localMapConfiguration config{.voxel_size = 1.0, .clipping_distance = 100.0, .grouped_update = true};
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

TEST_CASE("grouped update over a wide extent (64-bit keys) equals the point-by-point map", "[quad_n_map]") {
    // About 3 km per axis at 0.5 m: 13 key bits per axis, beyond the 32-bit compact key.
    localMapConfiguration legacy_config{.voxel_size = 0.5, .clipping_distance = 1e5};
    localMapConfiguration grouped_config = legacy_config;
    grouped_config.grouped_update = true;
    BonxaiLocalMap<CovarianceInformedCell> legacy(legacy_config);
    BonxaiLocalMap<CovarianceInformedCell> grouped(grouped_config);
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
    legacy.update(scan, Sophus::SE3d());
    grouped.update(scan, Sophus::SE3d());
    const auto a = sortedCells(legacy);
    const auto b = sortedCells(grouped);
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(std::get<0>(a[i]) == std::get<0>(b[i]));
        REQUIRE(std::get<1>(a[i]) == std::get<1>(b[i]));
        REQUIRE(std::get<2>(a[i]) == std::get<2>(b[i]));
    }
}

TEST_CASE("far-cell removal skipping whole blocks keeps exactly the cells within the distance", "[quad_n_map]") {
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
    localMapConfiguration keep_all{.voxel_size = 0.5, .clipping_distance = 1e5, .grouped_update = true};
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

TEST_CASE("far cells are removed from the mean, every clip_every updates", "[quad_n_map]") {
    for (const int clip_every : {1, 3}) {
        localMapConfiguration config{.voxel_size = 1.0, .clipping_distance = 10.0, .grouped_update = true,
                                     .clip_every = clip_every};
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
