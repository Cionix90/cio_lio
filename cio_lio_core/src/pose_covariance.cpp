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

#include "cio_lio_core/pose_covariance.hpp"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <tbb/blocked_range.h>
#include <tbb/parallel_reduce.h>

#include <algorithm>
#include <chrono>
#include <vector>

namespace cio_lio::core {

    namespace {
        using cio_lio::map::CellModel;
        using cio_lio::map::CellNormal;
        using cio_lio::map::CovarianceInformedCell;
        using Clock = std::chrono::steady_clock;

        double elapsedMs(const Clock::time_point& start)
        {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

        // J^T Omega J for J = R [I, -P], P = hat(p), from W = R^T Omega R: [[W, -W P], [P W, -P W P]], the block form
        // of CovarianceInformedCell::get_contribution() without its gradient (Task 73).
        Eigen::Matrix6d icpHessian(const Eigen::Matrix3d& weighted, const Eigen::Vector3d& point)
        {
            Eigen::Matrix3d weighted_hat;  // W P: row i is W_i x p
            for (int row = 0; row < 3; ++row) {
                weighted_hat.row(row) = weighted.row(row).transpose().cross(point).transpose();
            }
            Eigen::Matrix6d hessian;
            hessian.topLeftCorner<3, 3>() = weighted;
            hessian.topRightCorner<3, 3>() = -weighted_hat;
            hessian.bottomLeftCorner<3, 3>() = -weighted_hat.transpose();
            for (int col = 0; col < 3; ++col) {
                hessian.block<3, 1>(3, 3 + col) = -point.cross(weighted_hat.col(col));
            }
            return hessian;
        }

        // Sums of one TBB range, merged by parallel_reduce.
        struct Accumulators
        {
            Eigen::Matrix6d rigidity{Eigen::Matrix6d::Zero()};
            Eigen::Matrix6d information{Eigen::Matrix6d::Zero()};
            // L1: B_v and B_w of [doc] §2.5.
            Eigen::Matrix<double, 6, 3> velocity{Eigen::Matrix<double, 6, 3>::Zero()};
            Eigen::Matrix<double, 6, 3> angular_velocity{Eigen::Matrix<double, 6, 3>::Zero()};
            // Diagnostics only (PoseCovarianceConfig::diagnostics): H0 without the robust weight.
            Eigen::Matrix6d information_unweighted{Eigen::Matrix6d::Zero()};
            int correspondences{0};
            int planes{0};
            int gaussians{0};

            void merge(const Accumulators& other)
            {
                rigidity += other.rigidity;
                information += other.information;
                velocity += other.velocity;
                angular_velocity += other.angular_velocity;
                information_unweighted += other.information_unweighted;
                correspondences += other.correspondences;
                planes += other.planes;
                gaussians += other.gaussians;
            }
        };
    } // namespace

    Eigen::Matrix6d invertCapped(const Eigen::Matrix6d& information, double variance_cap)
    {
        const Eigen::Matrix6d symmetric = 0.5 * (information + information.transpose());
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix6d> solver(symmetric);
        Eigen::Vector6d variances;
        for (int j = 0; j < 6; ++j) {
            const double eigenvalue = solver.eigenvalues()[j];
            variances[j] = eigenvalue > 1.0 / variance_cap ? 1.0 / eigenvalue : variance_cap;
        }
        return solver.eigenvectors() * variances.asDiagonal() * solver.eigenvectors().transpose();
    }

    ScanImuStatistics scanImuStatistics(const std::vector<cio_lio::map::ImuControl>& samples,
                                        cio_lio::map::Nsec scan_start, cio_lio::map::Nsec scan_end,
                                        const Eigen::Vector3d& accelerometer_bias)
    {
        ScanImuStatistics statistics;
        statistics.duration = cio_lio::map::to_seconds(scan_end - scan_start);
        statistics.accelerometer_bias = accelerometer_bias;
        statistics.gravity = cio_lio::map::gravity();
        std::vector<double> times;
        Eigen::Vector3d rate_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d force_sum = Eigen::Vector3d::Zero();
        for (const auto& sample : samples) {
            if (sample.time >= scan_start && sample.time <= scan_end) {
                times.push_back(cio_lio::map::to_seconds(sample.time - scan_start));
                rate_sum += sample.angular_velocity;
                force_sum += sample.acceleration;
            }
        }
        if (times.size() < 3) {
            return statistics;
        }
        const double count = static_cast<double>(times.size());
        double time_mean = 0.0;
        for (const double t : times) {
            time_mean += t / count;
        }
        const Eigen::Vector3d rate_mean = rate_sum / count;
        Eigen::Vector3d covariance = Eigen::Vector3d::Zero();
        double variance = 0.0;
        std::size_t k = 0;
        for (const auto& sample : samples) {
            if (sample.time >= scan_start && sample.time <= scan_end) {
                const double centred = times[k++] - time_mean;
                covariance += centred * (sample.angular_velocity - rate_mean);
                variance += centred * centred;
            }
        }
        if (!(variance > 0.0)) {
            return statistics;
        }
        statistics.valid = true;
        statistics.angular_rate_slope = covariance / variance;
        statistics.mean_specific_force = force_sum / count;
        return statistics;
    }

    Eigen::Matrix3d velocityNoise(const DeskewNoise& noise, const Eigen::Vector3d& acceleration, double duration)
    {
        // Q_v = (sigma_v^2 + N_a^2 T) I + sigma_dt^2 a a^T: start velocity, accelerometer white noise integrated over
        // the scan, and the velocity a time offset dt would shift (a dt).
        return (noise.velocity_sigma * noise.velocity_sigma +
                noise.acc_noise_density * noise.acc_noise_density * duration) * Eigen::Matrix3d::Identity() +
               noise.time_offset_sigma * noise.time_offset_sigma * acceleration * acceleration.transpose();
    }

    Eigen::Matrix3d angularVelocityNoise(const DeskewNoise& noise, const Eigen::Vector3d& angular_rate_slope,
                                         double duration)
    {
        // Q_w = (N_g^2 / T + sigma_bg^2) I + sigma_dt^2 alpha alpha^T: gyroscope white noise averaged over the scan,
        // its bias, and the angular velocity a time offset dt would shift (alpha dt).
        return (noise.gyro_noise_density * noise.gyro_noise_density / duration +
                noise.gyro_bias_sigma * noise.gyro_bias_sigma) * Eigen::Matrix3d::Identity() +
               noise.time_offset_sigma * noise.time_offset_sigma * angular_rate_slope * angular_rate_slope.transpose();
    }

    PoseCovWindow::PoseCovWindow(int scans, const Eigen::Vector6d& drift_rates):
    m_scans{std::max(scans, 0)},
    m_drift_variances{drift_rates.cwiseAbs2()},
    m_drift{m_scans > 0 && (drift_rates.array() != 0.0).any()},
    m_poses(static_cast<std::size_t>(m_scans + 1)),
    m_covariances(static_cast<std::size_t>(m_scans + 1), Eigen::Matrix6d::Zero()),
    m_steps(static_cast<std::size_t>(m_scans + 1), 0.0)
    {
    }

    void PoseCovWindow::add(const Sophus::SE3d& pose, const Eigen::Matrix6d& covariance)
    {
        if (m_scans <= 0) {
            return;
        }
        const int capacity = m_scans + 1;
        const Sophus::SE3d inverse = pose.inverse();
        // Ad(T_mk^-1) = Ad(T_k^-1 T_m): Sophus' Adj() has the [rho; phi] order of the covariances.
        Eigen::Matrix6d window = covariance;
        bool leaving_dominates = false;
        double step_length = 0.0;
        Eigen::Matrix6d gain = Eigen::Matrix6d::Zero();
        if (m_size > 0) {
            const Eigen::Matrix6d step = (inverse * m_poses[m_newest]).Adj();
            window.noalias() += step * m_increments * step.transpose();
            if (m_drift) {
                step_length = (pose.translation() - m_poses[m_newest].translation()).norm();
                gain.noalias() = step * m_drift_gain;
                gain.diagonal().array() += step_length;
            }
        }
        const int slot = (m_newest + 1) % capacity;
        if (m_size == capacity) {
            // The slot holds scan k - D - 1, which leaves the window.
            const Eigen::Matrix6d leaving = (inverse * m_poses[slot]).Adj();
            const Eigen::Matrix6d removed = leaving * m_covariances[slot] * leaving.transpose();
            window -= removed;
            leaving_dominates = removed.trace() > window.trace();
            if (m_drift) {
                // Scan k - D, next in the ring, becomes the oldest: its increment leaves G.
                const int oldest = (slot + 1) % capacity;
                gain.noalias() -= m_steps[oldest] * (inverse * m_poses[oldest]).Adj();
            }
        } else {
            ++m_size;
        }
        m_poses[slot] = pose;
        m_covariances[slot] = covariance;
        m_steps[slot] = step_length;
        m_newest = slot;
        if (++m_since_recompute >= m_scans || leaving_dominates) {
            recompute();
        } else {
            m_increments = 0.5 * (window + window.transpose());
            m_drift_gain = gain;
        }
        combine();
    }

    void PoseCovWindow::recompute()
    {
        const int capacity = m_scans + 1;
        const Sophus::SE3d inverse = m_poses[m_newest].inverse();
        Eigen::Matrix6d window = Eigen::Matrix6d::Zero();
        Eigen::Matrix6d gain = Eigen::Matrix6d::Zero();
        // Oldest to newest; the oldest scan's own increment is outside the window.
        for (int age = m_size - 1; age >= 0; --age) {
            const int slot = (m_newest - age + capacity) % capacity;
            const Eigen::Matrix6d adjoint = (inverse * m_poses[slot]).Adj();
            window.noalias() += adjoint * m_covariances[slot] * adjoint.transpose();
            if (m_drift && age < m_size - 1) {
                gain.noalias() += m_steps[slot] * adjoint;
            }
        }
        m_increments = 0.5 * (window + window.transpose());
        m_drift_gain = gain;
        m_since_recompute = 0;
    }

    void PoseCovWindow::combine()
    {
        if (!m_drift) {
            m_window = m_increments;
            return;
        }
        const Eigen::Matrix6d window =
            m_increments + m_drift_gain * m_drift_variances.asDiagonal() * m_drift_gain.transpose();
        m_window = 0.5 * (window + window.transpose());
    }

    PoseCovarianceTerms computePoseCovariance(
        const cio_lio::map::Vector3dVector& keypoints,
        const std::vector<double>& keypoint_times,
        const ScanImuStatistics& imu,
        const cio_lio::map::BonxaiLocalMap<CovarianceInformedCell>& map,
        const Sophus::SE3d& pose,
        const PoseCovarianceConfig& config,
        const std::vector<const CovarianceInformedCell*>* cells)
    {
        const auto start = Clock::now();
        // I3: the ICP's own associations, when they cover every keypoint.
        const bool reuse = cells != nullptr && cells->size() == keypoints.size();
        const Eigen::Matrix3d rotation = pose.rotationMatrix();
        const Eigen::Vector3d translation = pose.translation();
        const double sigma_sq = config.sigma * config.sigma;
        const bool deskew_imu = config.deskew_imu && keypoint_times.size() == keypoints.size();
        const bool diagnostics = config.diagnostics;

        const Accumulators sums = tbb::parallel_reduce(
            tbb::blocked_range<std::size_t>{0, keypoints.size()},
            Accumulators{},
            [&](const tbb::blocked_range<std::size_t>& range, Accumulators local) {
                auto accessor = map.create_const_accessor();
                for (std::size_t i = range.begin(); i != range.end(); ++i) {
                    const Eigen::Vector3d& point = keypoints[i];
                    const CovarianceInformedCell* cell = nullptr;
                    if (reuse) {
                        cell = (*cells)[i];
                    } else {
                        double distance = 0.0;
                        cell = map.get_closest_cell(accessor, pose * point, distance);
                        if (!(distance < config.max_correspondence_distance)) {
                            cell = nullptr;
                        }
                    }
                    if (cell == nullptr) {
                        continue;
                    }
                    // One residual, one robust weight and one W = R^T Omega R per correspondence, shared by every
                    // term (Task 73, I4).
                    const Eigen::Vector3d residual = rotation * point + translation - cell->mean();
                    const double weight = cell->icpWeight(residual, map.cellConfig());
                    const Eigen::Matrix3d weighted = rotation.transpose() * cell->information() * rotation;
                    // H: the ICP's own w J^T Omega J.
                    local.rigidity.noalias() += weight * icpHessian(weighted, point);

                    // Planes: O_full = n n^T / (lambda0 + sigma^2). Gaussians: O_min, the same expression along
                    // their thinnest direction ([doc] §2.1). J^T n n^T J is the outer product of
                    // J^T n = [R^T n; p x R^T n].
                    const CellNormal thinnest = cell->thinnestDirection(map.cellConfig());
                    const Eigen::Vector3d body_normal = rotation.transpose() * thinnest.normal;
                    Eigen::Vector6d projected;
                    projected << body_normal, point.cross(body_normal);
                    const Eigen::Matrix6d outer = projected * projected.transpose() / (thinnest.lambda0 + sigma_sq);
                    local.information.noalias() += weight * outer;
                    if (diagnostics) {
                        local.information_unweighted += outer;
                    }
                    if (deskew_imu) {
                        // J^T Omega R = [W; P W] with P = hat(p): the residual moves by R t_i dv for a velocity error
                        // dv, and by R (-P) t_i dw for an angular velocity error dw.
                        const Eigen::Matrix3d hat = Sophus::SO3d::hat(point);
                        Eigen::Matrix<double, 6, 3> sensitivity;
                        sensitivity.topRows<3>() = weighted;
                        sensitivity.bottomRows<3>() = hat * weighted;
                        const double scale = weight * keypoint_times[i];
                        local.velocity.noalias() += scale * sensitivity;
                        local.angular_velocity.noalias() -= scale * (sensitivity * hat);
                    }
                    ++local.correspondences;
                    if (cell->model() == CellModel::PLANE) {
                        ++local.planes;
                    } else {
                        ++local.gaussians;
                    }
                }
                return local;
            },
            [](Accumulators lhs, const Accumulators& rhs) {
                lhs.merge(rhs);
                return lhs;
            });

        PoseCovarianceTerms terms;
        terms.correspondences = sums.correspondences;
        terms.planes = sums.planes;
        terms.gaussians = sums.gaussians;
        terms.rigidity = sums.rigidity;
        terms.information = sums.information;
        terms.valid = sums.correspondences > 0;
        terms.registration = invertCapped(sums.information, config.variance_cap);
        if (diagnostics) {
            terms.registration_unweighted = invertCapped(sums.information_unweighted, config.variance_cap);
        }
        terms.total = terms.registration;
        if (terms.valid && deskew_imu) {
            // M = H^-1 B: how much the registered pose moves per unit error of the deskew's velocity / rate.
            const Eigen::LDLT<Eigen::Matrix6d> rigidity(sums.rigidity);
            terms.velocity_sensitivity = rigidity.solve(sums.velocity);
            terms.angular_velocity_sensitivity = rigidity.solve(sums.angular_velocity);
            terms.scan_duration = std::max(imu.duration, 1e-3);
            terms.angular_rate_slope = imu.valid ? imu.angular_rate_slope : Eigen::Vector3d::Zero();
            terms.acceleration = imu.valid ? Eigen::Vector3d(imu.mean_specific_force - imu.accelerometer_bias +
                                                             rotation.transpose() * imu.gravity)
                                           : Eigen::Vector3d::Zero();
            const Eigen::Matrix3d q_velocity =
                velocityNoise(config.deskew_noise, terms.acceleration, terms.scan_duration);
            const Eigen::Matrix3d q_angular =
                angularVelocityNoise(config.deskew_noise, terms.angular_rate_slope, terms.scan_duration);
            terms.deskew_imu =
                terms.velocity_sensitivity * q_velocity * terms.velocity_sensitivity.transpose() +
                terms.angular_velocity_sensitivity * q_angular * terms.angular_velocity_sensitivity.transpose();
            terms.deskew_imu = 0.5 * (terms.deskew_imu + terms.deskew_imu.transpose());
            terms.total += terms.deskew_imu;
        }
        terms.time_ms = elapsedMs(start);
        return terms;
    }

} // namespace cio_lio::core
