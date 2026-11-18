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
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numbers>
#include <utility>
#include <vector>

namespace cio_lio::core {

    namespace {
        using cio_lio::map::CellModel;
        using cio_lio::map::CellNormal;
        using cio_lio::map::CoherenceStats;
        using cio_lio::map::CovarianceInformedCell;
        using Clock = std::chrono::steady_clock;

        double elapsedMs(const Clock::time_point& start)
        {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

        // The cell a keypoint was associated with and its ICP robust weight (L2 terms).
        struct Association
        {
            const CovarianceInformedCell* cell{nullptr};
            double weight{0.0};
        };

        // The keypoints of one scan that fell in one cell with statistics.
        struct CellGroup
        {
            const CovarianceInformedCell* cell{nullptr};
            const CoherenceStats* stats{nullptr};
            int points{0};
            Eigen::Vector3d point_sum{Eigen::Vector3d::Zero()};           // sum p_i, body frame
            double weight_sum{0.0};                                        // sum w_i
            Eigen::Vector3d weighted_point_sum{Eigen::Vector3d::Zero()};  // sum w_i p_i, body frame
            Eigen::Matrix3d dispersion{Eigen::Matrix3d::Zero()};          // B_c about the cell's mean
        };

        // Groups the associated keypoints by cell: one CellGroup per cell with CoherenceStats.
        std::vector<CellGroup> groupByCell(const cio_lio::map::Vector3dVector& keypoints,
                                           const std::vector<Association>& associations)
        {
            std::vector<std::pair<const CovarianceInformedCell*, std::uint32_t>> order;
            order.reserve(associations.size());
            for (std::size_t i = 0; i < associations.size(); ++i) {
                const CovarianceInformedCell* cell = associations[i].cell;
                if (cell != nullptr && cell->coherence() != nullptr) {
                    order.emplace_back(cell, static_cast<std::uint32_t>(i));
                }
            }
            // std::less gives the total order over pointers that the built-in < does not guarantee.
            std::sort(order.begin(), order.end(), [](const auto& lhs, const auto& rhs) {
                return std::less<const CovarianceInformedCell*>{}(lhs.first, rhs.first) ||
                       (lhs.first == rhs.first && lhs.second < rhs.second);
            });
            std::vector<CellGroup> groups;
            for (const auto& [cell, index] : order) {
                if (groups.empty() || groups.back().cell != cell) {
                    groups.push_back(CellGroup{.cell = cell, .stats = cell->coherence()});
                }
                CellGroup& group = groups.back();
                const Eigen::Vector3d& point = keypoints[index];
                const double weight = associations[index].weight;
                ++group.points;
                group.point_sum += point;
                group.weight_sum += weight;
                group.weighted_point_sum += weight * point;
            }
            return groups;
        }

        // V0 of [doc] §2.4: median over the mature cells of n^T B_c n / (K - 1) (planes) or tr B_c / (3 (K - 1))
        // (gaussians); fills each group's B_c on the way. 0 without mature cells.
        double coherencePrior(std::vector<CellGroup>& groups, int mature_scans, int& mature)
        {
            std::vector<double> candidates;
            for (CellGroup& group : groups) {
                group.dispersion = group.stats->scatterAbout(group.cell->mean());
                const int scans = group.stats->scans;
                if (scans < std::max(mature_scans, 2)) {
                    continue;
                }
                const double dof = static_cast<double>(scans - 1);
                if (group.cell->model() == CellModel::PLANE) {
                    const Eigen::Vector3d normal = group.cell->thinnestDirection().normal;
                    candidates.push_back(normal.dot(group.dispersion * normal) / dof);
                } else {
                    candidates.push_back(group.dispersion.trace() / (3.0 * dof));
                }
            }
            mature = static_cast<int>(candidates.size());
            if (candidates.empty()) {
                return 0.0;
            }
            // Upper median for an even count.
            const auto middle = candidates.begin() + static_cast<std::ptrdiff_t>(candidates.size() / 2);
            std::nth_element(candidates.begin(), middle, candidates.end());
            return *middle;
        }

        // Sums of one TBB range, merged by parallel_reduce.
        struct Accumulators
        {
            Eigen::Matrix6d rigidity{Eigen::Matrix6d::Zero()};
            Eigen::Matrix6d information{Eigen::Matrix6d::Zero()};
            Eigen::Matrix6d information_unweighted{Eigen::Matrix6d::Zero()};
            // L1: B_v and B_w of [doc] §2.5.
            Eigen::Matrix<double, 6, 3> velocity{Eigen::Matrix<double, 6, 3>::Zero()};
            Eigen::Matrix<double, 6, 3> angular_velocity{Eigen::Matrix<double, 6, 3>::Zero()};
            // L3: g_s per sector (fixed size, so that the copies of a range allocate nothing) and M_pt.
            Eigen::Matrix<double, 6, MAX_SECTORS> sector_scores{Eigen::Matrix<double, 6, MAX_SECTORS>::Zero()};
            Eigen::Matrix6d point_outer{Eigen::Matrix6d::Zero()};
            std::array<int, MAX_SECTORS> sector_points{};
            int correspondences{0};
            int planes{0};
            int gaussians{0};

            void merge(const Accumulators& other)
            {
                rigidity += other.rigidity;
                information += other.information;
                information_unweighted += other.information_unweighted;
                velocity += other.velocity;
                angular_velocity += other.angular_velocity;
                sector_scores += other.sector_scores;
                point_outer += other.point_outer;
                for (int s = 0; s < MAX_SECTORS; ++s) {
                    sector_points[s] += other.sector_points[s];
                }
                correspondences += other.correspondences;
                planes += other.planes;
                gaussians += other.gaussians;
            }
        };

        // [A]_+ of a symmetric 6x6 A.
        Eigen::Matrix6d positivePart6(const Eigen::Matrix6d& symmetric)
        {
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix6d> solver(symmetric);
            const Eigen::Vector6d clamped = solver.eigenvalues().cwiseMax(0.0);
            const Eigen::Matrix6d positive = solver.eigenvectors() * clamped.asDiagonal() * solver.eigenvectors().transpose();
            return 0.5 * (positive + positive.transpose());
        }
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

    Eigen::Matrix3d positivePart(const Eigen::Matrix3d& symmetric)
    {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver;
        solver.computeDirect(symmetric);
        const Eigen::Vector3d clamped = solver.eigenvalues().cwiseMax(0.0);
        return solver.eigenvectors() * clamped.asDiagonal() * solver.eigenvectors().transpose();
    }

    Eigen::Matrix<double, 6, 3> cellPoseSensitivity(const Eigen::Matrix3d& rotation, const Eigen::Matrix3d& information,
                                                    double weight_sum, const Eigen::Vector3d& weighted_point_sum)
    {
        // J_i^T Omega = [R^T Omega; hat(p_i) R^T Omega] = [W; hat(p_i) W] R^T, linear in p_i.
        const Eigen::Matrix3d weighted = rotation.transpose() * information * rotation;
        Eigen::Matrix<double, 6, 3> sensitivity;
        sensitivity.topRows<3>() = weight_sum * weighted;
        sensitivity.bottomRows<3>() = Sophus::SO3d::hat(weighted_point_sum) * weighted;
        return sensitivity * rotation.transpose();
    }

    int azimuthSector(const Eigen::Vector3d& point, int sectors)
    {
        // u in [0, 1]; scaling by a power of two is exact, so the sectors of k S and of S nest exactly for k = 2^j.
        const double u = (std::atan2(point.y(), point.x()) + std::numbers::pi) / (2.0 * std::numbers::pi);
        const int sector = static_cast<int>(std::floor(u * static_cast<double>(sectors)));
        return std::clamp(sector, 0, sectors - 1);
    }

    Eigen::Matrix6d sandwichExcess(const Eigen::Matrix6d& registration, const Eigen::Matrix6d& score_outer)
    {
        const Eigen::Matrix6d sandwich = registration * score_outer * registration - registration;
        return positivePart6(0.5 * (sandwich + sandwich.transpose()));
    }

    PoseCovWindow::PoseCovWindow(int scans):
    m_scans{std::max(scans, 0)},
    m_poses(static_cast<std::size_t>(m_scans + 1)),
    m_covariances(static_cast<std::size_t>(m_scans + 1), Eigen::Matrix6d::Zero())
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
        if (m_size > 0) {
            const Eigen::Matrix6d step = (inverse * m_poses[m_newest]).Adj();
            window.noalias() += step * m_window * step.transpose();
        }
        const int slot = (m_newest + 1) % capacity;
        if (m_size == capacity) {
            // The slot holds scan k - D - 1, which leaves the window.
            const Eigen::Matrix6d leaving = (inverse * m_poses[slot]).Adj();
            const Eigen::Matrix6d removed = leaving * m_covariances[slot] * leaving.transpose();
            window -= removed;
            leaving_dominates = removed.trace() > window.trace();
        } else {
            ++m_size;
        }
        m_poses[slot] = pose;
        m_covariances[slot] = covariance;
        m_newest = slot;
        if (++m_since_recompute >= m_scans || leaving_dominates) {
            recompute();
        } else {
            m_window = 0.5 * (window + window.transpose());
        }
    }

    void PoseCovWindow::recompute()
    {
        const int capacity = m_scans + 1;
        const Sophus::SE3d inverse = m_poses[m_newest].inverse();
        Eigen::Matrix6d window = Eigen::Matrix6d::Zero();
        // Oldest to newest.
        for (int age = m_size - 1; age >= 0; --age) {
            const int slot = (m_newest - age + capacity) % capacity;
            const Eigen::Matrix6d adjoint = (inverse * m_poses[slot]).Adj();
            window.noalias() += adjoint * m_covariances[slot] * adjoint.transpose();
        }
        m_window = 0.5 * (window + window.transpose());
        m_since_recompute = 0;
    }

    PoseCovarianceTerms computePoseCovariance(
        const cio_lio::map::Vector3dVector& keypoints,
        const std::vector<double>& keypoint_times,
        const ScanImuStatistics& imu,
        const cio_lio::map::BonxaiLocalMap<CovarianceInformedCell>& map,
        const Sophus::SE3d& pose,
        const PoseCovarianceConfig& config)
    {
        const auto start = Clock::now();
        const Eigen::Matrix3d rotation = pose.rotationMatrix();
        const double sigma_sq = config.sigma * config.sigma;
        const bool deskew_imu = config.deskew_imu && keypoint_times.size() == keypoints.size();
        const bool coherence = config.coherence_real || config.coherence_map || config.coherence_scan;
        const bool sandwich = config.sandwich;
        const int sectors = std::clamp(config.sectors, 1, MAX_SECTORS);
        // Written by index from the parallel pass, so no two ranges touch the same entry.
        std::vector<Association> associations(coherence ? keypoints.size() : 0);

        const Accumulators sums = tbb::parallel_reduce(
            tbb::blocked_range<std::size_t>{0, keypoints.size()},
            Accumulators{},
            [&](const tbb::blocked_range<std::size_t>& range, Accumulators local) {
                auto accessor = map.create_const_accessor();
                for (std::size_t i = range.begin(); i != range.end(); ++i) {
                    const Eigen::Vector3d& point = keypoints[i];
                    const Eigen::Vector3d world = pose * point;
                    double distance = 0.0;
                    const CovarianceInformedCell* cell = map.get_closest_cell(accessor, world, distance);
                    if (cell == nullptr || !(distance < config.max_correspondence_distance)) {
                        continue;
                    }
                    // The ICP's own contribution: w J^T Omega J, in the block form of get_contribution().
                    cio_lio::map::LinearSystem system;
                    cell->get_contribution(point, pose, system);
                    local.rigidity += std::get<0>(system);
                    const double weight = cell->icpWeight(world - cell->mean());

                    // Planes: O_full = n n^T / (lambda0 + sigma^2). Gaussians: O_min, the same expression along
                    // their thinnest direction ([doc] §2.1). J^T n n^T J is the outer product of
                    // J^T n = [R^T n; p x R^T n].
                    const CellNormal thinnest = cell->thinnestDirection();
                    const Eigen::Vector3d body_normal = rotation.transpose() * thinnest.normal;
                    Eigen::Vector6d projected;
                    projected << body_normal, point.cross(body_normal);
                    const Eigen::Matrix6d outer = projected * projected.transpose() / (thinnest.lambda0 + sigma_sq);
                    local.information.noalias() += weight * outer;
                    local.information_unweighted += outer;
                    if (sandwich) {
                        // g_i = w J^T O r = w (J^T n) (n^T r) / (lambda0 + sigma^2), with the O of H0.
                        const double normal_residual = thinnest.normal.dot(world - cell->mean());
                        const Eigen::Vector6d score =
                            (weight * normal_residual / (thinnest.lambda0 + sigma_sq)) * projected;
                        const int sector = azimuthSector(point, sectors);
                        local.sector_scores.col(sector) += score;
                        ++local.sector_points[sector];
                        local.point_outer.noalias() += score * score.transpose();
                    }

                    if (deskew_imu) {
                        // J^T Omega R = [W; P W] with W = R^T Omega R and P = hat(p): the residual moves by R t_i dv
                        // for a velocity error dv, and by R (-P) t_i dw for an angular velocity error dw.
                        const Eigen::Matrix3d weighted = rotation.transpose() * cell->information() * rotation;
                        const Eigen::Matrix3d hat = Sophus::SO3d::hat(point);
                        Eigen::Matrix<double, 6, 3> sensitivity;
                        sensitivity.topRows<3>() = weighted;
                        sensitivity.bottomRows<3>() = hat * weighted;
                        const double scale = weight * keypoint_times[i];
                        local.velocity.noalias() += scale * sensitivity;
                        local.angular_velocity.noalias() -= scale * (sensitivity * hat);
                    }
                    if (coherence) {
                        associations[i] = Association{.cell = cell, .weight = weight};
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
        terms.registration_unweighted = invertCapped(sums.information_unweighted, config.variance_cap);
        terms.total = terms.registration;
        if (sandwich && terms.valid) {
            const auto sandwich_start = Clock::now();
            terms.sector_scores = sums.sector_scores.leftCols(sectors);
            terms.sector_outer = terms.sector_scores * terms.sector_scores.transpose();
            terms.point_outer = sums.point_outer;
            terms.sectors_used = static_cast<int>(std::count_if(
                sums.sector_points.begin(), sums.sector_points.begin() + sectors, [](int points) { return points > 0; }));
            terms.sandwich = sandwichExcess(terms.registration, terms.sector_outer);
            terms.total += terms.sandwich;
            terms.sandwich_time_ms = elapsedMs(sandwich_start);
        }
        if (!terms.valid || !(deskew_imu || coherence)) {
            terms.time_ms = elapsedMs(start);
            return terms;
        }
        // H, which propagates the L1 and L2 terms to the pose.
        const Eigen::LDLT<Eigen::Matrix6d> rigidity(sums.rigidity);
        if (deskew_imu) {
            // M = H^-1 B: how much the registered pose moves per unit error of the deskew's velocity / rate.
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
        if (coherence) {
            const auto coherence_start = Clock::now();
            std::vector<CellGroup> groups = groupByCell(keypoints, associations);
            terms.coherence_cells = static_cast<int>(groups.size());
            terms.coherence_prior = coherencePrior(groups, config.coherence_mature_scans, terms.coherence_mature);
            const double nu = config.coherence_prior_weight;
            const Eigen::Matrix3d prior = nu * terms.coherence_prior * Eigen::Matrix3d::Identity();
            const double coherence_sigma_sq = config.coherence_sigma * config.coherence_sigma;
            // sum_c G_c V_c G_c^T of each term.
            Eigen::Matrix6d spread_real = Eigen::Matrix6d::Zero();
            Eigen::Matrix6d spread_map = Eigen::Matrix6d::Zero();
            Eigen::Matrix6d spread_scan = Eigen::Matrix6d::Zero();
            for (const CellGroup& group : groups) {
                const double scans = static_cast<double>(group.stats->scans);
                const double points = static_cast<double>(group.points);
                const Eigen::Matrix3d dispersion_hat = (group.dispersion + prior) / (scans - 1.0 + nu);
                // G_c, computed once and only for a cell with a non-zero term.
                Eigen::Matrix<double, 6, 3> sensitivity;
                bool have_sensitivity = false;
                const auto cellSensitivity = [&]() -> const Eigen::Matrix<double, 6, 3>& {
                    if (!have_sensitivity) {
                        sensitivity = cellPoseSensitivity(rotation, group.cell->information(), group.weight_sum,
                                                          group.weighted_point_sum);
                        have_sensitivity = true;
                    }
                    return sensitivity;
                };
                if (config.coherence_real) {
                    // Expected scatter of d: the mean of m points of the cell plus the uncertainty of its mean.
                    const Eigen::Matrix3d expected =
                        (group.cell->covariance() + coherence_sigma_sq * Eigen::Matrix3d::Identity()) / points +
                        dispersion_hat / scans;
                    const Eigen::Vector3d offset =
                        rotation * (group.point_sum / points) + pose.translation() - group.cell->mean();
                    // d d^T - C, C positive definite, has a positive eigenvalue only if d^T C^-1 d > 1: most cells
                    // skip the decomposition.
                    if (offset.dot(expected.llt().solve(offset)) > 1.0) {
                        const Eigen::Matrix3d variance = positivePart(offset * offset.transpose() - expected);
                        const auto& g = cellSensitivity();
                        spread_real.noalias() += g * variance * g.transpose();
                        ++terms.coherence_excess;
                    }
                }
                if (config.coherence_map) {
                    // V_map = V_hat_c / K: the uncertainty of the cell's mean.
                    const auto& g = cellSensitivity();
                    spread_map.noalias() += g * (dispersion_hat / scans) * g.transpose();
                }
                if (config.coherence_scan) {
                    // V_scan = [V_hat_c - (N_c + sigma^2 sum_s 1/m_s I) / K]_+: the scatter between the scan means
                    // that the spread and the noise of their own points do not explain.
                    const Eigen::Matrix3d excess =
                        dispersion_hat - (group.stats->sampling +
                                          coherence_sigma_sq * group.stats->inverse_points * Eigen::Matrix3d::Identity()) /
                                             scans;
                    // [A]_+ = 0 when -A is positive definite: one Cholesky instead of a decomposition for those cells.
                    const Eigen::LLT<Eigen::Matrix3d> negative(-excess);
                    if (negative.info() != Eigen::Success) {
                        const Eigen::Matrix3d variance = positivePart(excess);
                        const auto& g = cellSensitivity();
                        spread_scan.noalias() += g * variance * g.transpose();
                        ++terms.coherence_scan_excess;
                    }
                }
            }
            // H^-1 S H^-1.
            const auto propagate = [&rigidity](const Eigen::Matrix6d& spread) {
                const Eigen::Matrix6d half = rigidity.solve(spread);
                const Eigen::Matrix6d covariance = rigidity.solve(half.transpose());
                return Eigen::Matrix6d(0.5 * (covariance + covariance.transpose()));
            };
            if (config.coherence_real) {
                terms.coherence_real = propagate(spread_real);
                terms.total += terms.coherence_real;
            }
            if (config.coherence_map) {
                terms.coherence_map = propagate(spread_map);
                terms.total += terms.coherence_map;
            }
            if (config.coherence_scan) {
                terms.coherence_scan = propagate(spread_scan);
                terms.total += terms.coherence_scan;
            }
            terms.coherence_time_ms = elapsedMs(coherence_start);
        }
        terms.time_ms = elapsedMs(start);
        return terms;
    }

} // namespace cio_lio::core
