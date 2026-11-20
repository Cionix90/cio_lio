#pragma once

#include <Eigen/Core>
#include <sophus/so3.hpp>

namespace cio_lio::map {

    /** TASK.md Task 81: the uncertainty of a scan's alignment, carried into the map with its points. Built from the
     *  pose the scan enters the map at (rotation R, origin t) and its 6x6 covariance Sigma in the body frame (right
     *  perturbation, Sophus order [rho; phi]); the world-frame blocks are computed once per scan. */
    class AlignmentSector
    {
        public:
            AlignmentSector(const Eigen::Matrix3d& rotation, const Eigen::Vector3d& origin,
                            const Eigen::Matrix<double, 6, 6>& covariance)
                : m_origin{origin},
                  m_translation{rotation * covariance.topLeftCorner<3, 3>() * rotation.transpose()},
                  m_coupling{rotation * covariance.topRightCorner<3, 3>() * rotation.transpose()},
                  m_rotation{rotation * covariance.bottomRightCorner<3, 3>() * rotation.transpose()}
            {}

            /** World-frame covariance of a point entered at this pose: J Sigma J^T with J = [R, -hat(d) R], d = point -
             *  t, since R (p + rho + phi x p) + t = point + R rho - hat(d) R phi to first order. The translation's
             *  ellipsoid plus the rotation's sector, a disc across the line of sight of radius |d| sigma_phi, flat
             *  along it. */
            Eigen::Matrix3d at(const Eigen::Vector3d& point) const
            {
                return meanOverPoints(point, Eigen::Matrix3d::Zero());
            }

            /** Mean of at() over points with this mean and second central moment M (mean of (p - mean)(p - mean)^T):
             *  every point's sector, propagated one by one, at the cost of one. With A = R Sigma R^T by blocks and
             *  d = mean - t,
             *    J Sigma J^T = A_rr + A_rp hat(d) + (A_rp hat(d))^T + hat(d) A_pp hat(d)^T,
             *  the cross terms are linear in the point and the last one quadratic, so its mean over the points is
             *  E[hat(q) A_pp hat(q)^T] with Q = E[q q^T] = M + d d^T, q = p - t; for symmetric A and Q that is
             *    (tr A tr Q - tr AQ) I - tr Q A - tr A Q + AQ + (AQ)^T. */
            Eigen::Matrix3d meanOverPoints(const Eigen::Vector3d& mean, const Eigen::Matrix3d& second_moment) const
            {
                const Eigen::Vector3d d = mean - m_origin;
                const Eigen::Matrix3d coupling = m_coupling * Sophus::SO3d::hat(d);
                const Eigen::Matrix3d moment = second_moment + d * d.transpose();
                const Eigen::Matrix3d product = m_rotation * moment;
                const double trace_rotation = m_rotation.trace();
                const double trace_moment = moment.trace();
                Eigen::Matrix3d spread = product + product.transpose() - trace_moment * m_rotation -
                                         trace_rotation * moment;
                spread.diagonal().array() += trace_rotation * trace_moment - product.trace();
                return m_translation + coupling + coupling.transpose() + spread;
            }

        private:
            Eigen::Vector3d m_origin;
            Eigen::Matrix3d m_translation;  // R Sigma_rho_rho R^T
            Eigen::Matrix3d m_coupling;     // R Sigma_rho_phi R^T
            Eigen::Matrix3d m_rotation;     // R Sigma_phi_phi R^T
    };
}
