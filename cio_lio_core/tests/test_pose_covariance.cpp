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

// Pose covariance, level L0 (TASK.md Task 65): registration information H0 and Sigma_reg = inv_cap(H0); L1 (Task 66):
// IMU errors propagated by the deskew; L2a, L2b (Tasks 67, 68): the coherence terms between the scan and each cell;
// L3 (Task 70): the sector sandwich.

#include "cio_lio_core/lio.hpp"
#include "cio_lio_core/pose_covariance.hpp"
#include "synthetic_clouds.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <random>
#include <tuple>
#include <vector>

using cio_lio::core::computePoseCovariance;
using cio_lio::core::GRAVITY_MAG;
using cio_lio::core::ImuControl;
using cio_lio::core::invertCapped;
using cio_lio::core::LIO;
using cio_lio::core::Nsec;
using cio_lio::core::PoseCovarianceConfig;
using cio_lio::core::ScanImuStatistics;
using cio_lio::core::TimestampVector;
using cio_lio::core::Vector3dVector;
using cio_lio::map::square;
using cio_lio::map::BonxaiLocalMap;
using cio_lio::map::CellModelConfig;
using cio_lio::map::CovarianceInformedCell;
using cio_lio::map::localMapConfiguration;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

    constexpr double VOXEL = 0.5;
    constexpr double CAP = 100.0;

    // Restores the process-wide cell model configuration at the end of a test.
    class ScopedCellConfig
    {
        public:
            explicit ScopedCellConfig(const CellModelConfig& config):
            m_previous{CovarianceInformedCell::modelConfig()}
            {
                CovarianceInformedCell::setModelConfig(config);
            }
            ~ScopedCellConfig() { CovarianceInformedCell::setModelConfig(m_previous); }
            ScopedCellConfig(const ScopedCellConfig&) = delete;
            ScopedCellConfig& operator=(const ScopedCellConfig&) = delete;
        private:
            CellModelConfig m_previous;
    };

    CellModelConfig testCellConfig(double residual_sigma) {
        CellModelConfig config;
        config.map_min_scans = 1;
        config.robust_scale = 0.0;
        config.residual_sigma = residual_sigma;
        return config;
    }

    BonxaiLocalMap<CovarianceInformedCell> makeMap() {
        return BonxaiLocalMap<CovarianceInformedCell>(localMapConfiguration{
            .voxel_size = VOXEL, .clipping_distance = 1000.0, .single_cell_search = true, .clip_every = 1});
    }

    // Square patch of the plane {p : p[axis] = offset}, the other two coordinates in [lo, hi], step apart.
    Vector3dVector planePatch(int axis, double offset, double lo, double hi, double step) {
        Vector3dVector points;
        const int count = static_cast<int>(std::round((hi - lo) / step)) + 1;
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < count; ++j) {
                Eigen::Vector3d point;
                point[axis] = offset;
                point[(axis + 1) % 3] = lo + i * step;
                point[(axis + 2) % 3] = lo + j * step;
                points.push_back(point);
            }
        }
        return points;
    }

    // Three planes away from voxel borders that never share a cell: x = 5.2, y = 6.2 and z = -2.8.
    struct Box
    {
        Vector3dVector dense;      // map points
        Vector3dVector keypoints;  // scan points
        std::vector<Eigen::Vector3d> normals;  // normal of each keypoint's plane
    };

    Box makeBox() {
        Box box;
        const std::array<std::pair<int, double>, 3> planes{{{0, 5.2}, {1, 6.2}, {2, -2.8}}};
        for (const auto& [axis, offset] : planes) {
            const double lo = axis == 2 ? -4.0 : -2.0;
            const Vector3dVector dense = planePatch(axis, offset, lo, 4.0, 0.05);
            box.dense.insert(box.dense.end(), dense.begin(), dense.end());
            // Keypoints at cell centres, 0.25 m inside the dense patch.
            const Vector3dVector sparse = planePatch(axis, offset, lo + 0.25, 3.75, 0.5);
            box.keypoints.insert(box.keypoints.end(), sparse.begin(), sparse.end());
            box.normals.insert(box.normals.end(), sparse.size(), Eigen::Vector3d::Unit(axis));
        }
        return box;
    }

    // J^T n = [R^T n; p x R^T n] at the identity pose.
    Eigen::Vector6d projectedNormal(const Eigen::Vector3d& point, const Eigen::Vector3d& normal) {
        Eigen::Vector6d projected;
        projected << normal, point.cross(normal);
        return projected;
    }

    bool isSymmetricPsd(const Eigen::Matrix6d& matrix) {
        if (!matrix.isApprox(matrix.transpose(), 1e-12)) {
            return false;
        }
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix6d> solver(matrix);
        return solver.eigenvalues().minCoeff() >= -1e-12 * solver.eigenvalues().cwiseAbs().maxCoeff();
    }

    // Gauss-Newton point-to-plane registration with the cells' own contributions, from the identity.
    Sophus::SE3d registerScan(const BonxaiLocalMap<CovarianceInformedCell>& map, const Vector3dVector& scan) {
        Sophus::SE3d pose;
        for (int iteration = 0; iteration < 8; ++iteration) {
            Eigen::Matrix6d hessian = Eigen::Matrix6d::Zero();
            Eigen::Vector6d gradient = Eigen::Vector6d::Zero();
            for (const Eigen::Vector3d& point : scan) {
                cio_lio::map::LinearSystem system;
                double distance = 0.0;
                if (map.get_closest_neighbor(point, pose, system, distance) && distance < VOXEL) {
                    hessian += std::get<0>(system);
                    gradient += std::get<1>(system);
                }
            }
            pose = pose * Sophus::SE3d::exp(hessian.ldlt().solve(-gradient));
        }
        return pose;
    }

    Nsec seconds(double s) { return Nsec(static_cast<int64_t>(std::llround(s * 1e9))); }

} // namespace

TEST_CASE("invertCapped inverts the observed directions and caps the others", "[pose_covariance]") {
    Eigen::Matrix6d information = Eigen::Matrix6d::Zero();
    information.diagonal() << 4.0, 1e4, 0.0, 1e-6, 2.0, -1.0;
    const Eigen::Matrix6d covariance = invertCapped(information, CAP);
    Eigen::Vector6d expected;
    expected << 0.25, 1e-4, CAP, CAP, 0.5, CAP;
    REQUIRE(covariance.diagonal().isApprox(expected, 1e-12));
    REQUIRE((covariance - Eigen::Matrix6d(covariance.diagonal().asDiagonal())).norm() < 1e-12);
}

TEST_CASE("Box of three planes: H0 is the analytic point-to-plane information", "[pose_covariance]") {
    const double sigma = 0.05;
    const ScopedCellConfig scoped(testCellConfig(0.01));
    auto map = makeMap();
    const Box box = makeBox();
    map.update(box.dense, Sophus::SE3d());

    const auto terms = computePoseCovariance(box.keypoints, {}, ScanImuStatistics{}, map, Sophus::SE3d(),
                                             PoseCovarianceConfig{.sigma = sigma, .variance_cap = CAP,
                                                                  .max_correspondence_distance = VOXEL});
    REQUIRE(terms.valid);
    REQUIRE(terms.correspondences == static_cast<int>(box.keypoints.size()));
    REQUIRE(terms.planes == terms.correspondences);

    Eigen::Matrix6d expected = Eigen::Matrix6d::Zero();
    for (std::size_t i = 0; i < box.keypoints.size(); ++i) {
        const Eigen::Vector6d projected = projectedNormal(box.keypoints[i], box.normals[i]);
        expected += projected * projected.transpose() / (sigma * sigma);
    }
    REQUIRE(terms.information.isApprox(expected, 1e-9));
    REQUIRE(isSymmetricPsd(terms.registration));
    REQUIRE((terms.registration * expected).isApprox(Eigen::Matrix6d::Identity(), 1e-6));
    REQUIRE(terms.total.isApprox(terms.registration));
    // No robust kernel: both versions coincide.
    REQUIRE(terms.registration_unweighted.isApprox(terms.registration, 1e-12));
    // The ICP's own rigidity, summed with Omega = n n^T / residual_sigma^2 + delta I, is much stiffer.
    REQUIRE(terms.rigidity(0, 0) > 10.0 * terms.information(0, 0));
}

TEST_CASE("A single plane leaves three directions at the cap", "[pose_covariance]") {
    const double sigma = 0.05;
    const ScopedCellConfig scoped(testCellConfig(0.01));
    auto map = makeMap();
    map.update(planePatch(2, -2.8, -5.0, 5.0, 0.05), Sophus::SE3d());
    // Keypoints symmetric about the origin in x and y, so that z, roll and pitch decouple.
    const Vector3dVector keypoints = planePatch(2, -2.8, -4.25, 4.25, 0.5);

    const auto terms = computePoseCovariance(keypoints, {}, ScanImuStatistics{}, map, Sophus::SE3d(),
                                             PoseCovarianceConfig{.sigma = sigma, .variance_cap = CAP,
                                                                  .max_correspondence_distance = VOXEL});
    REQUIRE(terms.valid);
    const Eigen::Matrix6d& covariance = terms.registration;
    REQUIRE(isSymmetricPsd(covariance));
    // x, y, yaw are not observed by a horizontal plane.
    REQUIRE_THAT(covariance(0, 0), WithinRel(CAP, 1e-9));
    REQUIRE_THAT(covariance(1, 1), WithinRel(CAP, 1e-9));
    REQUIRE_THAT(covariance(5, 5), WithinRel(CAP, 1e-9));
    // z: sigma^2 / N.
    REQUIRE_THAT(covariance(2, 2), WithinRel(sigma * sigma / static_cast<double>(keypoints.size()), 1e-6));
    REQUIRE(covariance(3, 3) < 1e-4);
    REQUIRE(covariance(4, 4) < 1e-4);
}

TEST_CASE("Monte Carlo: the scatter of the registered pose matches Sigma_reg", "[pose_covariance]") {
    // Point noise sigma_n on the scan; the ICP and H0 both use it. Without robust kernel and with exact planes,
    // the point-to-plane estimate has covariance (sum J^T n n^T J / sigma_n^2)^-1 = Sigma_reg.
    const double sigma_n = 0.02;
    const ScopedCellConfig scoped(testCellConfig(sigma_n));
    auto map = makeMap();
    const Box box = makeBox();
    map.update(box.dense, Sophus::SE3d());
    const auto terms = computePoseCovariance(box.keypoints, {}, ScanImuStatistics{}, map, Sophus::SE3d(),
                                             PoseCovarianceConfig{.sigma = sigma_n, .variance_cap = CAP,
                                                                  .max_correspondence_distance = VOXEL});
    const Eigen::Matrix6d predicted = terms.registration;
    const Eigen::Matrix6d predicted_inverse = predicted.inverse();

    std::mt19937 rng(65);
    std::normal_distribution<double> noise(0.0, sigma_n);
    constexpr int DRAWS = 300;
    Eigen::Matrix6d scatter = Eigen::Matrix6d::Zero();
    double nees_sum = 0.0;
    for (int draw = 0; draw < DRAWS; ++draw) {
        Vector3dVector scan = box.keypoints;
        for (Eigen::Vector3d& point : scan) {
            point += Eigen::Vector3d(noise(rng), noise(rng), noise(rng));
        }
        const Eigen::Vector6d error = registerScan(map, scan).log();
        scatter += error * error.transpose();
        nees_sum += error.dot(predicted_inverse * error);
    }
    scatter /= DRAWS;
    for (int axis = 0; axis < 6; ++axis) {
        const double ratio = scatter(axis, axis) / predicted(axis, axis);
        INFO("axis " << axis << " empirical/predicted variance " << ratio);
        REQUIRE(ratio > 0.7);
        REQUIRE(ratio < 1.4);
    }
    const double mean_nees = nees_sum / DRAWS;
    INFO("mean NEES " << mean_nees);
    REQUIRE(mean_nees > 5.0);
    REQUIRE(mean_nees < 7.0);
}

TEST_CASE("pose_cov does not change the trajectory and gives a valid covariance", "[pose_covariance]") {
    // Levels: 0 off, 1 L0, 2 L0 + L1 + L2a + L2b + L3 (L2 also makes the cells track their scan means).
    const auto run = [](int level) {
        LIO::Config config;
        config.voxel_size = VOXEL;
        config.scan_voxel_size = VOXEL;
        config.map_min_scans = 1;
        // The map needs several points per cell for a plane; keypoints alone give one per cell.
        config.map_all_points = true;
        config.max_num_threads = 1;
        config.pose_cov = level >= 1;
        config.pose_cov_imu = level >= 2;
        config.pose_cov_real = level >= 2;
        config.pose_cov_map = level >= 2;
        config.pose_cov_scan = level >= 2;
        config.pose_cov_sandwich = level >= 2;
        config.pose_cov_windows = level >= 2;
        LIO lio(config);
        // Faces at mid-cell (5.25 m with 0.5 m voxels): on a voxel border the ICP of this toy scene runs away.
        const Vector3dVector cloud = cio_lio::tests::make_hollow_cube(0.1, 5.25);
        std::vector<Sophus::SE3d> poses;
        std::vector<Eigen::Matrix6d> covariances;
        std::vector<Eigen::Matrix6d> drifts;
        for (int scan = 0; scan < 4; ++scan) {
            const double time = 0.1 * (scan + 1);
            for (int sample = 0; sample < 10; ++sample) {
                ImuControl imu;
                imu.time = seconds(time - 0.1 + 0.01 * (sample + 1) - 0.005);
                imu.acceleration = Eigen::Vector3d(0.0, 0.0, GRAVITY_MAG);
                lio.add_imu_measurement(imu);
            }
            const Sophus::SE3d motion(Sophus::SO3d::rotZ(0.005 * scan), Eigen::Vector3d(0.03 * scan, 0.01 * scan, 0.0));
            Vector3dVector moved;
            for (const Eigen::Vector3d& point : cloud) {
                moved.push_back(motion.inverse() * point);
            }
            lio.register_scan(moved, TimestampVector(moved.size(), seconds(time)));
            poses.push_back(lio.lidar_state.pose);
            covariances.push_back(lio.lidar_state.pose_covariance);
            drifts.push_back(lio.last_pose_cov.drift_short);
        }
        return std::make_tuple(poses, covariances, drifts);
    };
    const auto [poses_off, covariances_off, drifts_off] = run(0);
    const auto [poses_on, covariances_on, drifts_on] = run(1);
    const auto [poses_all, covariances_all, drifts_all] = run(2);
    // The cell model configuration is process-wide: leave the default for the other tests.
    CovarianceInformedCell::setModelConfig(CellModelConfig{});
    for (std::size_t i = 0; i < poses_off.size(); ++i) {
        REQUIRE(poses_on[i].matrix() == poses_off[i].matrix());
        REQUIRE(poses_all[i].matrix() == poses_off[i].matrix());
        REQUIRE(covariances_off[i].isZero(0.0));
    }
    // From the second scan on, the scan is registered against the map: a valid, PSD covariance well below the cap.
    for (std::size_t i = 1; i < poses_on.size(); ++i) {
        REQUIRE(isSymmetricPsd(covariances_on[i]));
        REQUIRE(covariances_on[i].diagonal().maxCoeff() < 1e-2);
        REQUIRE(covariances_on[i].diagonal().minCoeff() > 0.0);
        REQUIRE(isSymmetricPsd(covariances_all[i]));
        REQUIRE(covariances_all[i].diagonal().maxCoeff() < 1e-2);
        // L5: the short window (D = 10) holds every registered scan so far; the first one only seeds the map.
        REQUIRE(drifts_on[i].isZero(0.0));
        Eigen::Matrix6d drift = Eigen::Matrix6d::Zero();
        for (std::size_t m = 1; m <= i; ++m) {
            const Eigen::Matrix6d adjoint = (poses_all[i].inverse() * poses_all[m]).Adj();
            drift += adjoint * covariances_all[m] * adjoint.transpose();
        }
        REQUIRE(drifts_all[i].isApprox(drift, 1e-12));
    }
}

// ---------------------------------------------------------------- level L1 (TASK.md Task 66)

TEST_CASE("scanImuStatistics: angular-rate slope and mean specific force inside the scan", "[pose_covariance]") {
    const Eigen::Vector3d rate(0.1, -0.2, 0.3);
    const Eigen::Vector3d slope(0.5, 1.0, -2.0);
    const Eigen::Vector3d force(0.2, 0.1, 9.8);
    std::vector<ImuControl> samples;
    // 250 Hz from -0.04 s to 0.156 s; inside [0, 0.1] s: 26 samples, the force alternating +-0.01 around its mean.
    for (int k = -10; k < 40; ++k) {
        ImuControl sample;
        sample.time = seconds(0.004 * k);
        sample.angular_velocity = rate + slope * (0.004 * k);
        sample.acceleration = force + (k % 2 == 0 ? -0.01 : 0.01) * Eigen::Vector3d::Ones();
        samples.push_back(sample);
    }
    const Eigen::Vector3d bias(0.01, 0.02, 0.03);
    const auto statistics = cio_lio::core::scanImuStatistics(samples, seconds(0.0), seconds(0.1), bias);
    REQUIRE(statistics.valid);
    REQUIRE_THAT(statistics.duration, WithinRel(0.1, 1e-12));
    REQUIRE(statistics.angular_rate_slope.isApprox(slope, 1e-9));
    REQUIRE(statistics.mean_specific_force.isApprox(force, 1e-12));
    REQUIRE(statistics.accelerometer_bias == bias);
    REQUIRE(statistics.gravity.isApprox(Eigen::Vector3d(0.0, 0.0, -GRAVITY_MAG)));
    // Fewer than three samples inside the scan: not valid.
    REQUIRE_FALSE(cio_lio::core::scanImuStatistics(samples, seconds(0.0), seconds(0.006), bias).valid);
}

TEST_CASE("L1: M_v and M_w predict how the registered pose moves with a deskew error", "[pose_covariance]") {
    const double sigma_n = 0.02;
    const ScopedCellConfig scoped(testCellConfig(sigma_n));
    auto map = makeMap();
    const Box box = makeBox();
    map.update(box.dense, Sophus::SE3d());
    // Point times spread over a 0.1 s scan, t_i <= 0 relative to its end.
    std::vector<double> times;
    for (std::size_t i = 0; i < box.keypoints.size(); ++i) {
        times.push_back(-0.1 * static_cast<double>(i % 101) / 100.0);
    }
    ScanImuStatistics imu;
    imu.valid = true;
    imu.duration = 0.1;
    imu.angular_rate_slope = Eigen::Vector3d(0.3, -0.1, 0.8);
    imu.mean_specific_force = Eigen::Vector3d(1.0, 0.5, GRAVITY_MAG);
    imu.gravity = Eigen::Vector3d(0.0, 0.0, -GRAVITY_MAG);
    const PoseCovarianceConfig config{.sigma = sigma_n, .variance_cap = CAP, .max_correspondence_distance = VOXEL,
                                      .deskew_imu = true};
    const auto terms = computePoseCovariance(box.keypoints, times, imu, map, Sophus::SE3d(), config);
    REQUIRE(terms.valid);

    const Eigen::Vector6d reference = registerScan(map, box.keypoints).log();
    // A velocity error dv of the deskew moves point i by t_i dv; an angular velocity error dw by t_i dw x p_i.
    // Gauss-Newton gives the pose shift -H^-1 B dv = -M dv.
    const Eigen::Vector3d dv(0.05, -0.03, 0.02);
    Vector3dVector moved = box.keypoints;
    for (std::size_t i = 0; i < moved.size(); ++i) {
        moved[i] += times[i] * dv;
    }
    const Eigen::Vector6d predicted_v = -terms.velocity_sensitivity * dv;
    const Eigen::Vector6d shift_v = registerScan(map, moved).log() - reference;
    INFO("velocity: shift " << shift_v.transpose() << " predicted " << predicted_v.transpose());
    REQUIRE((shift_v - predicted_v).norm() < 0.05 * predicted_v.norm());

    const Eigen::Vector3d dw(0.02, -0.01, 0.03);
    for (std::size_t i = 0; i < moved.size(); ++i) {
        moved[i] = box.keypoints[i] + times[i] * dw.cross(box.keypoints[i]);
    }
    const Eigen::Vector6d predicted_w = -terms.angular_velocity_sensitivity * dw;
    const Eigen::Vector6d shift_w = registerScan(map, moved).log() - reference;
    INFO("angular velocity: shift " << shift_w.transpose() << " predicted " << predicted_w.transpose());
    REQUIRE((shift_w - predicted_w).norm() < 0.05 * predicted_w.norm());

    // Sigma_IMU = M_v Q_v M_v^T + M_w Q_w M_w^T with a = mean specific force - b_a + R^T g, and total adds it.
    const Eigen::Vector3d acceleration(1.0, 0.5, 0.0);
    REQUIRE(terms.acceleration.isApprox(acceleration, 1e-12));
    const auto& noise = config.deskew_noise;
    const Eigen::Matrix6d expected =
        terms.velocity_sensitivity * cio_lio::core::velocityNoise(noise, acceleration, 0.1) *
            terms.velocity_sensitivity.transpose() +
        terms.angular_velocity_sensitivity * cio_lio::core::angularVelocityNoise(noise, imu.angular_rate_slope, 0.1) *
            terms.angular_velocity_sensitivity.transpose();
    REQUIRE(terms.deskew_imu.isApprox(expected, 1e-9));
    REQUIRE(isSymmetricPsd(terms.deskew_imu));
    REQUIRE(terms.total.isApprox(terms.registration + terms.deskew_imu, 1e-12));
    // Q_v and Q_w of [doc] §2.5.
    const Eigen::Matrix3d q_v = cio_lio::core::velocityNoise(noise, acceleration, 0.1);
    REQUIRE_THAT(q_v(0, 0), WithinRel(square(noise.velocity_sigma) + square(noise.acc_noise_density) * 0.1 +
                                          square(noise.time_offset_sigma), 1e-12));
    const Eigen::Matrix3d q_w = cio_lio::core::angularVelocityNoise(noise, imu.angular_rate_slope, 0.1);
    REQUIRE_THAT(q_w(2, 2), WithinRel(square(noise.gyro_noise_density) / 0.1 + square(noise.gyro_bias_sigma) +
                                          square(noise.time_offset_sigma * 0.8), 1e-12));
}

// ---------------------------------------------------------------- level L2a (TASK.md Task 67)

TEST_CASE("positivePart keeps the positive eigen-directions only", "[pose_covariance]") {
    std::mt19937 rng(67);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (int draw = 0; draw < 200; ++draw) {
        Eigen::Matrix3d random;
        for (int k = 0; k < 9; ++k) {
            random(k / 3, k % 3) = normal(rng);
        }
        const Eigen::Matrix3d symmetric = random + random.transpose();
        const Eigen::Matrix3d positive = cio_lio::core::positivePart(symmetric);
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> kept(positive);
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> dropped(symmetric - positive);
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> original(symmetric);
        REQUIRE(positive.isApprox(positive.transpose(), 1e-12));
        REQUIRE(kept.eigenvalues().minCoeff() > -1e-12);    // [A]_+ is PSD
        REQUIRE(dropped.eigenvalues().maxCoeff() < 1e-12);  // A - [A]_+ is NSD
        REQUIRE_THAT(positive.trace(), WithinAbs(original.eigenvalues().cwiseMax(0.0).sum(), 1e-10));
    }
    // d d^T - C with C positive definite: zero when d^T C^-1 d <= 1, rank one with eigenvalue > 0 otherwise.
    const Eigen::Matrix3d expected = Eigen::Vector3d(4e-4, 1e-4, 2.5e-5).asDiagonal();
    const Eigen::Vector3d inside(0.01, 0.005, 0.0);  // d^T C^-1 d = 0.25 + 0.25
    REQUIRE(cio_lio::core::positivePart(inside * inside.transpose() - expected).norm() < 1e-15);
    const Eigen::Vector3d outside(0.0, 0.0, 0.02);   // d^T C^-1 d = 16
    const Eigen::Matrix3d excess = cio_lio::core::positivePart(outside * outside.transpose() - expected);
    REQUIRE_THAT(excess(2, 2), WithinRel(4e-4 - 2.5e-5, 1e-9));
    REQUIRE(std::abs(excess(0, 0)) + std::abs(excess(1, 1)) < 1e-15);
}

TEST_CASE("L2a: M_c = H^-1 G_c predicts how the pose moves when a cell's mean shifts", "[pose_covariance]") {
    const double sigma_n = 0.02;
    const ScopedCellConfig scoped(testCellConfig(sigma_n));
    auto map = makeMap();
    const Box box = makeBox();
    map.update(box.dense, Sophus::SE3d());
    // Four keypoints in the cell of keypoint 40 (on the plane x = 5.2): its own plus three more inside the voxel.
    Vector3dVector keypoints = box.keypoints;
    const Eigen::Vector3d anchor = box.keypoints[40];
    REQUIRE(anchor.x() == 5.2);
    const std::array<Eigen::Vector3d, 3> extra{Eigen::Vector3d(0.0, 0.1, 0.05), Eigen::Vector3d(0.0, -0.08, 0.1),
                                               Eigen::Vector3d(0.0, 0.02, -0.12)};
    for (const Eigen::Vector3d& offset : extra) {
        keypoints.push_back(anchor + offset);
    }
    const std::vector<std::size_t> in_cell{40, keypoints.size() - 3, keypoints.size() - 2, keypoints.size() - 1};

    const auto terms = computePoseCovariance(keypoints, {}, ScanImuStatistics{}, map, Sophus::SE3d(),
                                             PoseCovarianceConfig{.sigma = sigma_n, .variance_cap = CAP,
                                                                  .max_correspondence_distance = VOXEL});
    REQUIRE(terms.valid);
    auto accessor = map.create_const_accessor();
    double distance = 0.0;
    const CovarianceInformedCell* cell = map.get_closest_cell(accessor, anchor, distance);
    REQUIRE(cell != nullptr);
    Eigen::Vector3d point_sum = Eigen::Vector3d::Zero();
    for (const std::size_t i : in_cell) {
        REQUIRE(map.get_closest_cell(accessor, keypoints[i], distance) == cell);
        point_sum += keypoints[i];
    }
    // No robust kernel: every weight is 1.
    const Eigen::Matrix<double, 6, 3> sensitivity = cio_lio::core::cellPoseSensitivity(
        Eigen::Matrix3d::Identity(), cell->information(), static_cast<double>(in_cell.size()), point_sum);
    const Eigen::Matrix<double, 6, 3> pose_per_mean = terms.rigidity.ldlt().solve(sensitivity);

    // The cell's mean moving by +delta is its keypoints moving by -delta (at the identity pose).
    const Eigen::Vector6d reference = registerScan(map, keypoints).log();
    const Eigen::Vector3d delta(0.004, -0.003, 0.002);
    Vector3dVector moved = keypoints;
    for (const std::size_t i : in_cell) {
        moved[i] -= delta;
    }
    const Eigen::Vector6d shift = registerScan(map, moved).log() - reference;
    const Eigen::Vector6d predicted = pose_per_mean * delta;
    INFO("shift " << shift.transpose() << "\npredicted " << predicted.transpose());
    REQUIRE(predicted.norm() > 1e-5);
    REQUIRE((shift - predicted).norm() < 0.05 * predicted.norm());
}

TEST_CASE("L2a, L2b: Sigma_real, Sigma_map and Sigma_scan equal a direct per-cell computation", "[pose_covariance]") {
    // sigma = 1 cm, so that a 2 cm offset along a plane's normal is an excess for a single keypoint, and the 3 mm
    // scatter of the scan means along the normals exceeds the noise of their ~100 points.
    const double sigma = 0.01;
    CellModelConfig cell_config = testCellConfig(0.01);
    cell_config.robust_scale = 3.0;  // exercise the robust weights
    cell_config.track_coherence = true;
    const ScopedCellConfig scoped(cell_config);
    auto map = makeMap();
    const Box box = makeBox();
    // 12 scans of the box, each offset as a whole by ~3 mm and with 2 mm point noise: every cell is mature
    // (K >= 10) and has a scatter B_c of its scan means.
    std::mt19937 rng(167);
    std::normal_distribution<double> offset(0.0, 0.003);
    std::normal_distribution<double> noise(0.0, 0.002);
    for (int scan = 0; scan < 12; ++scan) {
        const Eigen::Vector3d shift(offset(rng), offset(rng), offset(rng));
        Vector3dVector points = box.dense;
        for (Eigen::Vector3d& point : points) {
            point += shift + Eigen::Vector3d(noise(rng), noise(rng), noise(rng));
        }
        map.update(points, Sophus::SE3d());
    }
    // The scan: the box keypoints, every 7th moved 2 cm along its normal (an excess), every 5th doubled 0.1 m away
    // in its plane (two keypoints in one cell), seen from a pose away from the identity.
    Vector3dVector world;
    for (std::size_t i = 0; i < box.keypoints.size(); ++i) {
        world.push_back(box.keypoints[i] + (i % 7 == 0 ? 0.02 : 0.0) * box.normals[i]);
        if (i % 5 == 0) {
            world.push_back(world.back() + 0.1 * box.normals[i].unitOrthogonal());
        }
    }
    const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.01, -0.02, 0.03)), Eigen::Vector3d(0.1, -0.05, 0.02));
    Vector3dVector keypoints;
    for (const Eigen::Vector3d& point : world) {
        keypoints.push_back(pose.inverse() * point);
    }
    // The registration keeps the doc's 5 cm; only the coherence terms use sigma.
    const PoseCovarianceConfig config{.sigma = 0.05, .variance_cap = CAP, .max_correspondence_distance = VOXEL,
                                      .coherence_real = true, .coherence_map = true, .coherence_scan = true,
                                      .coherence_sigma = sigma};
    const auto terms = computePoseCovariance(keypoints, {}, ScanImuStatistics{}, map, pose, config);
    REQUIRE(terms.valid);

    // Direct: dense J_i = [R, -R hat(p_i)], grouped with a std::map, no shortcut for cells without excess.
    struct Direct
    {
        Eigen::Matrix<double, 6, 3> sensitivity{Eigen::Matrix<double, 6, 3>::Zero()};
        Eigen::Vector3d world_sum{Eigen::Vector3d::Zero()};
        int points{0};
    };
    const Eigen::Matrix3d rotation = pose.rotationMatrix();
    std::map<const CovarianceInformedCell*, Direct> cells;
    Eigen::Matrix6d rigidity = Eigen::Matrix6d::Zero();
    auto accessor = map.create_const_accessor();
    for (const Eigen::Vector3d& point : keypoints) {
        double distance = 0.0;
        const Eigen::Vector3d x = pose * point;
        const CovarianceInformedCell* cell = map.get_closest_cell(accessor, x, distance);
        if (cell == nullptr || !(distance < VOXEL)) {
            continue;
        }
        Eigen::Matrix<double, 3, 6> jacobian;
        jacobian << rotation, -rotation * Sophus::SO3d::hat(point);
        const double weight = cell->icpWeight(x - cell->mean());
        rigidity += weight * jacobian.transpose() * cell->information() * jacobian;
        Direct& direct = cells[cell];
        direct.sensitivity += weight * jacobian.transpose() * cell->information();
        direct.world_sum += x;
        ++direct.points;
    }
    REQUIRE(rigidity.isApprox(terms.rigidity, 1e-9));
    std::vector<double> dispersions;
    for (const auto& [cell, direct] : cells) {
        const auto* stats = cell->coherence();
        REQUIRE(stats != nullptr);
        REQUIRE(stats->scans == 12);
        const Eigen::Matrix3d b = stats->scatterAbout(cell->mean());
        const Eigen::Vector3d n = cell->thinnestDirection().normal;
        dispersions.push_back(cell->model() == cio_lio::map::CellModel::PLANE ? n.dot(b * n) / 11.0
                                                                               : b.trace() / 33.0);
    }
    std::sort(dispersions.begin(), dispersions.end());
    const double prior = dispersions[dispersions.size() / 2];
    REQUIRE_THAT(terms.coherence_prior, WithinRel(prior, 1e-12));
    Eigen::Matrix6d spread = Eigen::Matrix6d::Zero();
    Eigen::Matrix6d spread_map = Eigen::Matrix6d::Zero();
    Eigen::Matrix6d spread_scan = Eigen::Matrix6d::Zero();
    int excess = 0;
    int scan_excess = 0;
    for (const auto& [cell, direct] : cells) {
        const auto* stats = cell->coherence();
        const Eigen::Matrix3d dispersion_hat =
            (stats->scatterAbout(cell->mean()) + 2.0 * prior * Eigen::Matrix3d::Identity()) / 13.0;
        const Eigen::Vector3d d = direct.world_sum / direct.points - cell->mean();
        const Eigen::Matrix3d variance = cio_lio::core::positivePart(
            d * d.transpose() - (cell->covariance() + sigma * sigma * Eigen::Matrix3d::Identity()) / direct.points -
            dispersion_hat / 12.0);
        excess += variance.trace() > 0.0 ? 1 : 0;
        spread += direct.sensitivity * variance * direct.sensitivity.transpose();
        // Map: V_hat_c / K. Scan: [V_hat_c - (N_c + sigma^2 sum 1/m_s I) / K]_+.
        spread_map += direct.sensitivity * (dispersion_hat / 12.0) * direct.sensitivity.transpose();
        const Eigen::Matrix3d scan_variance = cio_lio::core::positivePart(
            dispersion_hat - (stats->sampling + sigma * sigma * stats->inverse_points * Eigen::Matrix3d::Identity()) / 12.0);
        scan_excess += scan_variance.trace() > 0.0 ? 1 : 0;
        spread_scan += direct.sensitivity * scan_variance * direct.sensitivity.transpose();
    }
    const Eigen::Matrix6d inverse = rigidity.inverse();
    const Eigen::Matrix6d expected = inverse * spread * inverse;
    INFO("excess cells " << excess << ", scan excess " << scan_excess << " of " << cells.size());
    REQUIRE(excess > 5);
    REQUIRE(scan_excess > 5);
    REQUIRE(terms.coherence_cells == static_cast<int>(cells.size()));
    REQUIRE(terms.coherence_mature == static_cast<int>(cells.size()));
    REQUIRE(terms.coherence_excess == excess);
    REQUIRE(terms.coherence_scan_excess == scan_excess);
    REQUIRE(terms.coherence_real.isApprox(expected, 1e-8));
    REQUIRE(terms.coherence_map.isApprox(inverse * spread_map * inverse, 1e-8));
    REQUIRE(terms.coherence_scan.isApprox(inverse * spread_scan * inverse, 1e-8));
    REQUIRE(isSymmetricPsd(terms.coherence_real));
    REQUIRE(isSymmetricPsd(terms.coherence_map));
    REQUIRE(isSymmetricPsd(terms.coherence_scan));
    REQUIRE(terms.total.isApprox(terms.registration + terms.coherence_real + terms.coherence_map +
                                 terms.coherence_scan, 1e-12));
    // With the doc's 5 cm in the expected scatter, the 2 cm offsets are mostly explained: a smaller term.
    PoseCovarianceConfig doc_config = config;
    doc_config.coherence_sigma = 0.05;
    const auto doc_terms = computePoseCovariance(keypoints, {}, ScanImuStatistics{}, map, pose, doc_config);
    REQUIRE(terms.coherence_real.trace() > 0.0);
    REQUIRE(doc_terms.coherence_excess < terms.coherence_excess);
    REQUIRE(doc_terms.coherence_real.trace() < terms.coherence_real.trace());
}

// ---------------------------------------------------------------- level L3 (TASK.md Task 70)

TEST_CASE("azimuthSector: nested sectors of the body-frame azimuth", "[pose_covariance]") {
    using cio_lio::core::azimuthSector;
    REQUIRE(azimuthSector(Eigen::Vector3d(1.0, 0.0, 0.0), 16) == 8);   // azimuth 0
    REQUIRE(azimuthSector(Eigen::Vector3d(0.0, 1.0, 5.0), 16) == 12);  // pi/2, z ignored
    REQUIRE(azimuthSector(Eigen::Vector3d(-1.0, -1e-9, 0.0), 16) == 0);
    REQUIRE(azimuthSector(Eigen::Vector3d(-1.0, 0.0, 0.0), 16) == 15);  // atan2 = pi: the last sector
    REQUIRE(azimuthSector(Eigen::Vector3d(1.0, 0.0, 0.0), 1) == 0);
    std::mt19937 rng(70);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (int draw = 0; draw < 10000; ++draw) {
        const Eigen::Vector3d point(normal(rng), normal(rng), normal(rng));
        const int fine = azimuthSector(point, 32);
        REQUIRE(fine >= 0);
        REQUIRE(fine < 32);
        REQUIRE(azimuthSector(point, 16) == fine / 2);
        REQUIRE(azimuthSector(point, 8) == fine / 4);
    }
}

namespace {

    // Direct L3 scores: dense J_i = [R, -R hat(p_i)], O_i = n n^T / (lambda0 + sigma^2), g_i = w_i J_i^T O_i r_i.
    struct DirectScores
    {
        Eigen::Matrix<double, 6, Eigen::Dynamic> sectors;
        Eigen::Matrix6d point_outer{Eigen::Matrix6d::Zero()};
    };

    DirectScores directScores(const BonxaiLocalMap<CovarianceInformedCell>& map, const Vector3dVector& keypoints,
                              const Sophus::SE3d& pose, double sigma, int sectors) {
        DirectScores scores{.sectors = Eigen::Matrix<double, 6, Eigen::Dynamic>::Zero(6, sectors)};
        const Eigen::Matrix3d rotation = pose.rotationMatrix();
        auto accessor = map.create_const_accessor();
        for (const Eigen::Vector3d& point : keypoints) {
            const Eigen::Vector3d x = pose * point;
            double distance = 0.0;
            const CovarianceInformedCell* cell = map.get_closest_cell(accessor, x, distance);
            if (cell == nullptr || !(distance < VOXEL)) {
                continue;
            }
            Eigen::Matrix<double, 3, 6> jacobian;
            jacobian << rotation, -rotation * Sophus::SO3d::hat(point);
            const auto thinnest = cell->thinnestDirection();
            const Eigen::Matrix3d information =
                thinnest.normal * thinnest.normal.transpose() / (thinnest.lambda0 + sigma * sigma);
            const Eigen::Vector6d score =
                cell->icpWeight(x - cell->mean()) * jacobian.transpose() * information * (x - cell->mean());
            scores.sectors.col(cio_lio::core::azimuthSector(point, sectors)) += score;
            scores.point_outer += score * score.transpose();
        }
        return scores;
    }

} // namespace

TEST_CASE("L3: Sigma_sand equals the direct sector sandwich", "[pose_covariance]") {
    CellModelConfig cell_config = testCellConfig(0.02);
    cell_config.robust_scale = 3.0;  // exercise the robust weights
    const ScopedCellConfig scoped(cell_config);
    auto map = makeMap();
    const Box box = makeBox();
    map.update(box.dense, Sophus::SE3d());
    // The box keypoints with 2 cm noise, seen from a pose away from the identity. H0 with sigma = 1 cm: residuals
    // larger than its model, so that M_sec exceeds H0 and the positive part is not empty.
    std::mt19937 rng(170);
    std::normal_distribution<double> noise(0.0, 0.02);
    const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.01, -0.02, 0.03)), Eigen::Vector3d(0.1, -0.05, 0.02));
    Vector3dVector keypoints;
    for (const Eigen::Vector3d& point : box.keypoints) {
        keypoints.push_back(pose.inverse() * (point + Eigen::Vector3d(noise(rng), noise(rng), noise(rng))));
    }
    PoseCovarianceConfig config{.sigma = 0.01, .variance_cap = CAP, .max_correspondence_distance = VOXEL};
    config.sandwich = true;
    config.sectors = 16;
    const auto terms = computePoseCovariance(keypoints, {}, ScanImuStatistics{}, map, pose, config);
    REQUIRE(terms.valid);
    const DirectScores direct = directScores(map, keypoints, pose, config.sigma, 16);
    REQUIRE(terms.sector_scores.cols() == 16);
    REQUIRE(terms.sector_scores.isApprox(direct.sectors, 1e-9));
    const Eigen::Matrix6d sector_outer = direct.sectors * direct.sectors.transpose();
    REQUIRE(terms.sector_outer.isApprox(sector_outer, 1e-9));
    REQUIRE(terms.point_outer.isApprox(direct.point_outer, 1e-9));
    int used = 0;
    for (int s = 0; s < 16; ++s) {
        used += direct.sectors.col(s).isZero(0.0) ? 0 : 1;
    }
    REQUIRE(terms.sectors_used == used);

    // [Sigma_reg M_sec Sigma_reg - Sigma_reg]_+ by an independent decomposition.
    const Eigen::Matrix6d excess = terms.registration * sector_outer * terms.registration - terms.registration;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix6d> solver(0.5 * (excess + excess.transpose()));
    const Eigen::Matrix6d expected = solver.eigenvectors() * solver.eigenvalues().cwiseMax(0.0).asDiagonal() *
                                     solver.eigenvectors().transpose();
    INFO("Sigma_sand trace " << terms.sandwich.trace() << ", Sigma_reg trace " << terms.registration.trace());
    REQUIRE(expected.trace() > 0.0);
    REQUIRE(terms.sandwich.isApprox(expected, 1e-9));
    REQUIRE(isSymmetricPsd(terms.sandwich));
    REQUIRE(terms.total.isApprox(terms.registration + terms.sandwich, 1e-12));

    // 32 sectors merged pairwise give the 16; one sector gives M_sec = g g^T with g the sum of all scores.
    config.sectors = 32;
    const auto fine = computePoseCovariance(keypoints, {}, ScanImuStatistics{}, map, pose, config);
    Eigen::Matrix<double, 6, 16> merged;
    for (int s = 0; s < 16; ++s) {
        merged.col(s) = fine.sector_scores.col(2 * s) + fine.sector_scores.col(2 * s + 1);
    }
    REQUIRE(merged.isApprox(terms.sector_scores, 1e-12));
    config.sectors = 1;
    const auto single = computePoseCovariance(keypoints, {}, ScanImuStatistics{}, map, pose, config);
    const Eigen::Vector6d total_score = direct.sectors.rowwise().sum();
    REQUIRE(single.sector_outer.isApprox(total_score * total_score.transpose(), 1e-9));
    // Off: nothing of L3, and the other terms unchanged (up to the order of the multi-threaded reduction; the
    // bit-for-bit check is the single-threaded trajectory test).
    config.sandwich = false;
    const auto off = computePoseCovariance(keypoints, {}, ScanImuStatistics{}, map, pose, config);
    REQUIRE(off.sandwich.isZero(0.0));
    REQUIRE(off.sector_scores.size() == 0);
    REQUIRE(off.registration.isApprox(terms.registration, 1e-12));
    REQUIRE(off.total == off.registration);
}

TEST_CASE("L3 Monte Carlo: white noise gives M_sec = H0, a per-sector bias the scatter of the pose",
          "[pose_covariance]") {
    // Point noise sigma_n on the scan, the ICP and H0 using it as in the L0 Monte Carlo. With a bias b_s ~ N(0,
    // sigma_b^2 I) shared by the keypoints of each of the 16 sectors, the registered pose scatters well beyond
    // Sigma_reg; E[Sigma_reg M_sec Sigma_reg] at the true pose is that scatter.
    const double sigma_n = 0.02;
    const ScopedCellConfig scoped(testCellConfig(sigma_n));
    auto map = makeMap();
    const Box box = makeBox();
    map.update(box.dense, Sophus::SE3d());
    PoseCovarianceConfig config{.sigma = sigma_n, .variance_cap = CAP, .max_correspondence_distance = VOXEL};
    config.sandwich = true;
    config.sectors = 16;
    std::vector<int> sector_of;
    for (const Eigen::Vector3d& point : box.keypoints) {
        sector_of.push_back(cio_lio::core::azimuthSector(point, 16));
    }

    struct Moments
    {
        Eigen::Matrix6d scatter{Eigen::Matrix6d::Zero()};          // E[xi xi^T] of the registered pose
        Eigen::Matrix6d predicted{Eigen::Matrix6d::Zero()};        // E[Sigma_reg M_sec Sigma_reg]
        Eigen::Matrix6d at_estimate{Eigen::Matrix6d::Zero()};      // the same at the registered pose
        Eigen::Matrix6d sector_outer{Eigen::Matrix6d::Zero()};     // E[M_sec]
        Eigen::Matrix6d information{Eigen::Matrix6d::Zero()};      // E[H0]
        Eigen::Matrix6d registration{Eigen::Matrix6d::Zero()};     // E[Sigma_reg]
        double excess{0.0};                                        // E[tr(H0 Delta Sigma_sand)] / 6
    };
    const auto simulate = [&](double sigma_b, unsigned seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> noise(0.0, sigma_n);
        std::normal_distribution<double> bias(0.0, sigma_b);
        constexpr int DRAWS = 300;
        Moments moments;
        for (int draw = 0; draw < DRAWS; ++draw) {
            std::array<Eigen::Vector3d, 16> offsets;
            for (Eigen::Vector3d& offset : offsets) {
                offset = Eigen::Vector3d(bias(rng), bias(rng), bias(rng));
            }
            Vector3dVector scan = box.keypoints;
            for (std::size_t i = 0; i < scan.size(); ++i) {
                scan[i] += offsets[sector_of[i]] + Eigen::Vector3d(noise(rng), noise(rng), noise(rng));
            }
            const Sophus::SE3d registered = registerScan(map, scan);
            const Eigen::Vector6d error = registered.log();
            const auto terms = computePoseCovariance(scan, {}, ScanImuStatistics{}, map, Sophus::SE3d(), config);
            const auto estimate = computePoseCovariance(scan, {}, ScanImuStatistics{}, map, registered, config);
            moments.scatter += error * error.transpose() / DRAWS;
            moments.predicted += terms.registration * terms.sector_outer * terms.registration / DRAWS;
            moments.at_estimate += estimate.registration * estimate.sector_outer * estimate.registration / DRAWS;
            moments.sector_outer += terms.sector_outer / DRAWS;
            moments.information += terms.information / DRAWS;
            moments.registration += terms.registration / DRAWS;
            moments.excess += (terms.information * terms.sandwich).trace() / (6.0 * DRAWS);
        }
        return moments;
    };

    const Moments white = simulate(0.0, 71);
    for (int axis = 0; axis < 6; ++axis) {
        const double ratio = white.sector_outer(axis, axis) / white.information(axis, axis);
        INFO("white noise, axis " << axis << ": E[M_sec] / H0 " << ratio);
        REQUIRE(ratio > 0.85);
        REQUIRE(ratio < 1.15);
    }
    const Moments biased = simulate(0.01, 72);
    bool underpredicted = false;
    for (int axis = 0; axis < 6; ++axis) {
        const double ratio = biased.scatter(axis, axis) / biased.predicted(axis, axis);
        const double ratio_reg = biased.scatter(axis, axis) / biased.registration(axis, axis);
        const double ratio_estimate = biased.scatter(axis, axis) / biased.at_estimate(axis, axis);
        INFO("biased, axis " << axis << ": scatter / E[Sigma M Sigma] " << ratio << ", at the estimate "
                             << ratio_estimate << ", scatter / Sigma_reg " << ratio_reg);
        REQUIRE(ratio > 0.7);
        REQUIRE(ratio < 1.4);
        underpredicted = underpredicted || ratio_reg > 3.0;
        // At the registered pose (as in the LIO) the scores sum to ~0, which takes away part of their spread
        // when few sectors observe a direction: here x, y and yaw are seen by 3 of 16 sectors, and the
        // sandwich falls short of the scatter by 1.3-2.5x (small-cluster bias of the estimator).
        REQUIRE(ratio_estimate > 0.95 * ratio);
    }
    REQUIRE(underpredicted);
    // The positive part of a noisy estimate is not zero under white noise, but far smaller than with the bias.
    INFO("normalised excess tr(H0 Delta Sigma_sand) / 6: white " << white.excess << ", biased " << biased.excess);
    REQUIRE(white.excess < 1.0);
    REQUIRE(biased.excess > 5.0 * white.excess);
}

// ---------------------------------------------------------------- level L5 (TASK.md Task 72)

TEST_CASE("L5: PoseCovWindow equals the direct sum over the last D + 1 scans", "[pose_covariance]") {
    // A car-like random walk of 500 poses (about 1 m and a few degrees per scan), random covariances of a few mm and
    // mdeg, and now and then a scan that was not registered (pose_cov_cap I), whose departure from the window
    // would cancel digits in the decrement.
    std::mt19937 rng(72);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> scale(-6.0, -4.0);
    constexpr int SCANS = 500;
    std::vector<Sophus::SE3d> poses;
    std::vector<Eigen::Matrix6d> covariances;
    Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.2, 2.0)), Eigen::Vector3d(120.0, -40.0, 3.0));
    for (int k = 0; k < SCANS; ++k) {
        pose = pose * Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.01 * normal(rng), 0.01 * normal(rng),
                                                                     0.05 * normal(rng))),
                                   Eigen::Vector3d(1.0 + 0.2 * normal(rng), 0.1 * normal(rng), 0.05 * normal(rng)));
        poses.push_back(pose);
        if (k % 97 == 50) {
            covariances.push_back(CAP * Eigen::Matrix6d::Identity());
            continue;
        }
        Eigen::Matrix6d random;
        for (int e = 0; e < 36; ++e) {
            random(e / 6, e % 6) = normal(rng);
        }
        covariances.push_back(std::pow(10.0, scale(rng)) * (random * random.transpose() + 0.1 * Eigen::Matrix6d::Identity()));
    }
    for (const int scans : {1, 10, 50}) {
        cio_lio::core::PoseCovWindow window(scans);
        REQUIRE(window.scans() == scans);
        double worst = 0.0;
        for (int k = 0; k < SCANS; ++k) {
            window.add(poses[k], covariances[k]);
            Eigen::Matrix6d direct = Eigen::Matrix6d::Zero();
            for (int m = std::max(0, k - scans); m <= k; ++m) {
                const Eigen::Matrix6d adjoint = (poses[k].inverse() * poses[m]).Adj();
                direct += adjoint * covariances[m] * adjoint.transpose();
            }
            REQUIRE(window.size() == std::min(k, scans) + 1);
            worst = std::max(worst, (window.covariance() - direct).norm() / direct.norm());
            REQUIRE(window.covariance() == window.covariance().transpose());
        }
        INFO("D = " << scans << ": worst relative difference " << worst);
        REQUIRE(worst < 1e-9);
    }
    // D = 1 is the covariance of the relative pose of two consecutive scans, Sigma_k + Ad Sigma_{k-1} Ad^T.
    cio_lio::core::PoseCovWindow pair(1);
    pair.add(poses[0], covariances[0]);
    pair.add(poses[1], covariances[1]);
    const Eigen::Matrix6d adjoint = (poses[0].inverse() * poses[1]).inverse().Adj();
    REQUIRE(pair.covariance().isApprox(covariances[1] + adjoint * covariances[0] * adjoint.transpose(), 1e-12));
    // D <= 0: off.
    cio_lio::core::PoseCovWindow off(0);
    off.add(poses[0], covariances[0]);
    REQUIRE(off.size() == 0);
    REQUIRE(off.covariance().isZero(0.0));
}
