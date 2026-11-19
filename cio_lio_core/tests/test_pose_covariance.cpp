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
// IMU errors propagated by the deskew; L5 (Task 72): the drift windows; the production pass without diagnostics
// (Task 73). The L2 coherence terms (Tasks 67-68) and the L3 sector sandwich (Task 70) were removed in Task 73.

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

    // Diagnostics on, for H0 without the robust weight.
    const auto terms = computePoseCovariance(box.keypoints, {}, ScanImuStatistics{}, map, Sophus::SE3d(),
                                             PoseCovarianceConfig{.sigma = sigma, .variance_cap = CAP,
                                                                  .max_correspondence_distance = VOXEL,
                                                                  .diagnostics = true});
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
    // Levels: 0 off, 1 L0, 2 L0 + L1 + L5 with the diagnostics, 3 the same reusing the ICP's associations (I3),
    // 4 level 2 with the windows' systematic drift (Task 75).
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
        config.pose_cov_windows = level >= 2;
        config.pose_cov_debug = level >= 2;
        config.pose_cov_icp_associations = level == 3;
        if (level >= 4) {
            config.pose_cov_drift_trans = 1e-3;
            config.pose_cov_drift_pitch = 2.6e-5;
        }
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
    const auto [poses_reuse, covariances_reuse, drifts_reuse] = run(3);
    const auto [poses_bias, covariances_bias, drifts_bias] = run(4);
    // The cell model configuration is process-wide: leave the default for the other tests.
    CovarianceInformedCell::setModelConfig(CellModelConfig{});
    for (std::size_t i = 0; i < poses_off.size(); ++i) {
        REQUIRE(poses_on[i].matrix() == poses_off[i].matrix());
        REQUIRE(poses_all[i].matrix() == poses_off[i].matrix());
        REQUIRE(poses_reuse[i].matrix() == poses_off[i].matrix());
        // Task 75: the drift term only enters the windows.
        REQUIRE(poses_bias[i].matrix() == poses_off[i].matrix());
        REQUIRE(covariances_bias[i].isApprox(covariances_all[i], 1e-12));
        REQUIRE(covariances_off[i].isZero(0.0));
        // I3: the last ICP step is far below a cell, so the ICP's cells are the final pose's: the same covariance.
        REQUIRE(covariances_reuse[i].isApprox(covariances_all[i], 1e-12));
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
        // Level 4: plus G Sigma_b G^T, G over the increments into scans 2..i (scan 1 anchors the window).
        Eigen::Matrix6d gain = Eigen::Matrix6d::Zero();
        for (std::size_t m = 2; m <= i; ++m) {
            const double step = (poses_bias[m].translation() - poses_bias[m - 1].translation()).norm();
            gain += step * (poses_bias[i].inverse() * poses_bias[m]).Adj();
        }
        Eigen::Vector6d variances;
        variances << 1e-6, 1e-6, 1e-6, 0.0, 2.6e-5 * 2.6e-5, 0.0;
        const Eigen::Matrix6d expected = drift + gain * variances.asDiagonal() * gain.transpose();
        REQUIRE(drifts_bias[i].isApprox(expected, 1e-12));
        if (i >= 2) {
            REQUIRE(drifts_bias[i](4, 4) > drifts_all[i](4, 4));
        }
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

// ---------------------------------------------------------------- L5 systematic drift (TASK.md Task 75)

TEST_CASE("L5 drift: the window adds G Sigma_b G^T over the last D increments", "[pose_covariance]") {
    // The random walk of the L5 test, with its unregistered scans; drift rates of the order of the Odyssey ones.
    std::mt19937 rng(75);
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
    Eigen::Vector6d rates;
    rates << 1e-3, 1e-3, 1e-3, 1e-5, 2.6e-5, 5e-6;
    for (const int scans : {1, 10, 50}) {
        cio_lio::core::PoseCovWindow plain(scans);
        cio_lio::core::PoseCovWindow zero(scans, Eigen::Vector6d::Zero());
        cio_lio::core::PoseCovWindow window(scans, rates);
        double worst = 0.0;
        double worst_gain = 0.0;
        for (int k = 0; k < SCANS; ++k) {
            plain.add(poses[k], covariances[k]);
            zero.add(poses[k], covariances[k]);
            window.add(poses[k], covariances[k]);
            // Zero rates are the window of Task 72, and the independent part of the drift window is too, bit for bit.
            REQUIRE(zero.covariance() == plain.covariance());
            REQUIRE(zero.driftGain().isZero(0.0));
            REQUIRE(window.increments() == plain.covariance());
            Eigen::Matrix6d gain = Eigen::Matrix6d::Zero();
            for (int m = std::max(0, k - scans) + 1; m <= k; ++m) {
                const double step = (poses[m].translation() - poses[m - 1].translation()).norm();
                gain += step * (poses[k].inverse() * poses[m]).Adj();
            }
            const Eigen::Matrix6d direct =
                plain.covariance() + gain * rates.cwiseAbs2().asDiagonal() * gain.transpose();
            if (k > 0) {
                worst_gain = std::max(worst_gain, (window.driftGain() - gain).norm() / gain.norm());
            }
            worst = std::max(worst, (window.covariance() - direct).norm() / direct.norm());
            REQUIRE(window.covariance() == window.covariance().transpose());
            REQUIRE(isSymmetricPsd(window.covariance() - plain.covariance()));
        }
        INFO("D = " << scans << ": worst relative difference " << worst << ", of G " << worst_gain);
        REQUIRE(worst < 1e-9);
        REQUIRE(worst_gain < 1e-9);
    }
}

TEST_CASE("L5 drift: straight line, the pitch bias grows with the distance and couples into z", "[pose_covariance]") {
    // Poses every s metres along x, no rotation, no independent covariance, a pitch bias sigma per metre. Over the
    // D increments into scan k: G's pitch column has s D in pitch and -s^2 D (D - 1) / 2 in z (each increment m
    // tilts the path from m to k, (k - m) s long).
    constexpr double STEP = 1.2;
    constexpr double SIGMA = 2.6e-5;
    Eigen::Vector6d rates = Eigen::Vector6d::Zero();
    rates(4) = SIGMA;
    for (const int scans : {1, 5, 10, 50}) {
        cio_lio::core::PoseCovWindow window(scans, rates);
        for (int k = 0; k < 3 * scans + 7; ++k) {
            window.add(Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(STEP * k, 0.0, 0.0)), Eigen::Matrix6d::Zero());
        }
        const double d = scans;
        const double pitch = SIGMA * STEP * d;
        const double z = -SIGMA * STEP * STEP * d * (d - 1.0) / 2.0;
        Eigen::Matrix6d expected = Eigen::Matrix6d::Zero();
        expected(4, 4) = pitch * pitch;
        expected(2, 2) = z * z;
        expected(2, 4) = expected(4, 2) = z * pitch;
        INFO("D = " << scans << "\n" << window.covariance());
        REQUIRE((window.covariance() - expected).norm() <= 1e-12 * expected.norm());
    }
}

// ---------------------------------------------------------------- production pass (TASK.md Task 73)

TEST_CASE("I4: the diagnostics do not change the covariance, and are empty when off", "[pose_covariance]") {
    CellModelConfig cell_config = testCellConfig(0.02);
    cell_config.robust_scale = 3.0;
    const ScopedCellConfig scoped(cell_config);
    auto map = makeMap();
    const Box box = makeBox();
    map.update(box.dense, Sophus::SE3d());
    std::mt19937 rng(73);
    std::normal_distribution<double> noise(0.0, 0.02);
    Vector3dVector keypoints;
    std::vector<double> times;
    for (std::size_t i = 0; i < box.keypoints.size(); ++i) {
        keypoints.push_back(box.keypoints[i] + Eigen::Vector3d(noise(rng), noise(rng), noise(rng)));
        times.push_back(-0.1 * static_cast<double>(i % 101) / 100.0);
    }
    ScanImuStatistics imu;
    imu.valid = true;
    imu.duration = 0.1;
    imu.angular_rate_slope = Eigen::Vector3d(0.3, -0.1, 0.8);
    imu.mean_specific_force = Eigen::Vector3d(1.0, 0.5, GRAVITY_MAG);
    imu.gravity = Eigen::Vector3d(0.0, 0.0, -GRAVITY_MAG);
    // The per-scan terms of the final level, L0 + L1 (L5 works on their sum across scans).
    PoseCovarianceConfig config{.sigma = 0.01, .variance_cap = CAP, .max_correspondence_distance = VOXEL,
                                .deskew_imu = true};
    const auto production = computePoseCovariance(keypoints, times, imu, map, Sophus::SE3d(), config);
    config.diagnostics = true;
    const auto diagnostic = computePoseCovariance(keypoints, times, imu, map, Sophus::SE3d(), config);
    REQUIRE(production.valid);
    // Same covariance and terms (up to the order of the multi-threaded reduction).
    REQUIRE(production.total.isApprox(diagnostic.total, 1e-12));
    REQUIRE(production.registration.isApprox(diagnostic.registration, 1e-12));
    REQUIRE(production.deskew_imu.isApprox(diagnostic.deskew_imu, 1e-12));
    REQUIRE(production.total.isApprox(production.registration + production.deskew_imu, 1e-12));
    // Off, the diagnostics stay empty; on, they are filled.
    REQUIRE(production.registration_unweighted.isZero(0.0));
    REQUIRE_FALSE(diagnostic.registration_unweighted.isZero(0.0));
    // H is the ICP's own w J^T Omega J, as get_contribution() builds it.
    Eigen::Matrix6d rigidity = Eigen::Matrix6d::Zero();
    auto accessor = map.create_const_accessor();
    for (const Eigen::Vector3d& point : keypoints) {
        double distance = 0.0;
        const CovarianceInformedCell* cell = map.get_closest_cell(accessor, point, distance);
        if (cell == nullptr || !(distance < VOXEL)) {
            continue;
        }
        cio_lio::map::LinearSystem system;
        cell->get_contribution(point, Sophus::SE3d(), system);
        rigidity += std::get<0>(system);
    }
    REQUIRE(production.rigidity.isApprox(rigidity, 1e-12));
}

TEST_CASE("I3: the ICP's associations give the covariance of the search they come from", "[pose_covariance]") {
    const ScopedCellConfig scoped(testCellConfig(0.02));
    auto map = makeMap();
    const Box box = makeBox();
    map.update(box.dense, Sophus::SE3d());
    const Sophus::SE3d pose(Sophus::SO3d::exp(Eigen::Vector3d(0.002, -0.001, 0.003)), Eigen::Vector3d(0.01, 0.0, -0.02));
    Vector3dVector keypoints;
    for (const Eigen::Vector3d& point : box.keypoints) {
        keypoints.push_back(pose.inverse() * point);
    }
    // The cells a search at the final pose finds, with the ICP's gate, as the ICP would hand them over.
    std::vector<const CovarianceInformedCell*> cells;
    auto accessor = map.create_const_accessor();
    for (const Eigen::Vector3d& point : keypoints) {
        double distance = 0.0;
        const CovarianceInformedCell* cell = map.get_closest_cell(accessor, pose * point, distance);
        cells.push_back(distance < VOXEL ? cell : nullptr);
    }
    const PoseCovarianceConfig config{.sigma = 0.05, .variance_cap = CAP, .max_correspondence_distance = VOXEL};
    const auto searched = computePoseCovariance(keypoints, {}, ScanImuStatistics{}, map, pose, config);
    const auto reused = computePoseCovariance(keypoints, {}, ScanImuStatistics{}, map, pose, config, &cells);
    REQUIRE(reused.valid);
    REQUIRE(reused.correspondences == searched.correspondences);
    REQUIRE(reused.total.isApprox(searched.total, 1e-12));
    REQUIRE(reused.rigidity.isApprox(searched.rigidity, 1e-12));
    // A keypoint without a cell is left out; a list of the wrong size falls back to the search.
    cells[0] = nullptr;
    REQUIRE(computePoseCovariance(keypoints, {}, ScanImuStatistics{}, map, pose, config, &cells).correspondences ==
            searched.correspondences - 1);
    cells.pop_back();
    REQUIRE(computePoseCovariance(keypoints, {}, ScanImuStatistics{}, map, pose, config, &cells).correspondences ==
            searched.correspondences);
}
