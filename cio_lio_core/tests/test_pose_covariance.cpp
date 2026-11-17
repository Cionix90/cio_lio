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

// Pose covariance, level L0 (TASK.md Task 65): registration information H0 and Sigma_reg = inv_cap(H0).

#include "cio_lio_core/lio.hpp"
#include "cio_lio_core/pose_covariance.hpp"
#include "synthetic_clouds.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <random>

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
    const auto run = [](bool pose_cov) {
        LIO::Config config;
        config.voxel_size = VOXEL;
        config.scan_voxel_size = VOXEL;
        config.map_min_scans = 1;
        // The map needs several points per cell for a plane; keypoints alone give one per cell.
        config.map_all_points = true;
        config.max_num_threads = 1;
        config.pose_cov = pose_cov;
        LIO lio(config);
        // Faces at mid-cell (5.25 m with 0.5 m voxels): on a voxel border the ICP of this toy scene runs away.
        const Vector3dVector cloud = cio_lio::tests::make_hollow_cube(0.1, 5.25);
        std::vector<Sophus::SE3d> poses;
        std::vector<Eigen::Matrix6d> covariances;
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
        }
        return std::make_pair(poses, covariances);
    };
    const auto [poses_off, covariances_off] = run(false);
    const auto [poses_on, covariances_on] = run(true);
    for (std::size_t i = 0; i < poses_off.size(); ++i) {
        REQUIRE(poses_on[i].matrix() == poses_off[i].matrix());
        REQUIRE(covariances_off[i].isZero(0.0));
    }
    // From the second scan on, the scan is registered against the map: a valid, PSD covariance well below the cap.
    for (std::size_t i = 1; i < poses_on.size(); ++i) {
        REQUIRE(isSymmetricPsd(covariances_on[i]));
        REQUIRE(covariances_on[i].diagonal().maxCoeff() < 1e-2);
        REQUIRE(covariances_on[i].diagonal().minCoeff() > 0.0);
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
