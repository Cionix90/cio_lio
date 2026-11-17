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

#pragma once

#include "cio_lio_map/bonxai_local_map.hpp"
#include "cio_lio_map/covariance_informed_cell.hpp"
#include "cio_lio_map/util.hpp"

#include <Eigen/Core>
#include <sophus/se3.hpp>

// Per-scan covariance of the registered pose (TASK.md, Tasks 65-73; the math is in
// benchmark/covariance/Covarianza_livelli_e_piano.md, "[doc]" below). The pose is perturbed on the right,
// T Exp(xi) with xi = [rho; phi] (Sophus order), so every covariance here is in the body frame of the scan.
namespace cio_lio::core {

    struct PoseCovarianceConfig
    {
        /** Point noise sigma [m] of the registration model H0 ([doc] §2.1). Separate from the ICP's residual_sigma:
         *  the ICP's information shapes the cost, this one states how much a correspondence actually tells. */
        double sigma{0.05};
        /** Variance given to the directions H0 does not observe, instead of an infinite one ([doc] §2.2). */
        double variance_cap{100.0};
        /** Correspondence gate, the ICP's own. */
        double max_correspondence_distance{1.0};
    };

    /** Each term is kept apart so that the levels of [doc] §3 can be rebuilt and compared offline. */
    struct PoseCovarianceTerms
    {
        /** False when the scan was not registered (empty map, rejected ICP) or had no correspondence. */
        bool valid{false};
        /** H = sum_i w_i J_i^T Omega_i J_i, with the ICP's information and robust weight, summed rather than
         *  averaged and without damping, at the converged pose: the rigidity that propagates the later terms. */
        Eigen::Matrix6d rigidity{Eigen::Matrix6d::Zero()};
        /** H0 = sum_i w_i (J_i^T n_i)(J_i^T n_i)^T / (lambda0_i + sigma^2): planes with their full information,
         *  gaussians only along their normal, since their in-plane information comes from the pull towards the
         *  centroid ([doc] §2.1). */
        Eigen::Matrix6d information{Eigen::Matrix6d::Zero()};
        /** inv_cap(H0) ([doc] §2.2). */
        Eigen::Matrix6d registration{Eigen::Matrix6d::Zero()};
        /** inv_cap(H0) without the robust weight w_i, to measure whether the weight belongs in H0. */
        Eigen::Matrix6d registration_unweighted{Eigen::Matrix6d::Zero()};
        /** The scan's covariance: the sum of the enabled terms. */
        Eigen::Matrix6d total{Eigen::Matrix6d::Zero()};
        int correspondences{0};
        int planes{0};
        int gaussians{0};
        /** Wall-clock time of computePoseCovariance() [ms]. */
        double time_ms{0.0};
    };

    /** U diag(min(1 / lambda_j, variance_cap)) U^T for the symmetric information = U diag(lambda_j) U^T;
     *  non-positive eigenvalues get variance_cap. */
    Eigen::Matrix6d invertCapped(const Eigen::Matrix6d& information, double variance_cap);

    /** One pass over the keypoints (body frame, deskewed) at the converged pose, with the ICP's correspondence
     *  search, against the map before it receives the scan. */
    PoseCovarianceTerms computePoseCovariance(
        const cio_lio::map::Vector3dVector& keypoints,
        const cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& map,
        const Sophus::SE3d& pose,
        const PoseCovarianceConfig& config);

} // namespace cio_lio::core
