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

namespace cio_lio::core {

    namespace {
        using cio_lio::map::CellModel;
        using cio_lio::map::CellNormal;
        using cio_lio::map::CovarianceInformedCell;

        // Sums of one TBB range, merged by parallel_reduce.
        struct Accumulators
        {
            Eigen::Matrix6d rigidity{Eigen::Matrix6d::Zero()};
            Eigen::Matrix6d information{Eigen::Matrix6d::Zero()};
            Eigen::Matrix6d information_unweighted{Eigen::Matrix6d::Zero()};
            int correspondences{0};
            int planes{0};
            int gaussians{0};

            void merge(const Accumulators& other)
            {
                rigidity += other.rigidity;
                information += other.information;
                information_unweighted += other.information_unweighted;
                correspondences += other.correspondences;
                planes += other.planes;
                gaussians += other.gaussians;
            }
        };

        // J = [R, -R hat(p)]: derivative of the world-frame residual R p + t - mean w.r.t. xi in T Exp(xi).
        Eigen::Matrix3_6d residualJacobian(const Eigen::Matrix3d& rotation, const Eigen::Vector3d& point)
        {
            Eigen::Matrix3_6d jacobian;
            jacobian.leftCols<3>() = rotation;
            jacobian.rightCols<3>() = -rotation * Sophus::SO3d::hat(point);
            return jacobian;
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

    PoseCovarianceTerms computePoseCovariance(
        const cio_lio::map::Vector3dVector& keypoints,
        const cio_lio::map::BonxaiLocalMap<CovarianceInformedCell>& map,
        const Sophus::SE3d& pose,
        const PoseCovarianceConfig& config)
    {
        const auto start = std::chrono::steady_clock::now();
        const Eigen::Matrix3d rotation = pose.rotationMatrix();
        const double sigma_sq = config.sigma * config.sigma;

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
                    const Eigen::Vector3d residual = world - cell->mean();
                    const double weight = cell->icpWeight(residual);
                    const Eigen::Matrix3_6d jacobian = residualJacobian(rotation, point);
                    local.rigidity.noalias() += weight * (jacobian.transpose() * cell->information() * jacobian);

                    // Planes: O_full = n n^T / (lambda0 + sigma^2). Gaussians: O_min, the same expression along
                    // their thinnest direction ([doc] §2.1). J^T n n^T J is the outer product of J^T n.
                    const CellNormal thinnest = cell->thinnestDirection();
                    const Eigen::Vector6d projected = jacobian.transpose() * thinnest.normal;
                    const Eigen::Matrix6d outer = projected * projected.transpose() / (thinnest.lambda0 + sigma_sq);
                    local.information.noalias() += weight * outer;
                    local.information_unweighted += outer;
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
        terms.time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return terms;
    }

} // namespace cio_lio::core
