#pragma once

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <optional>

namespace cio_lio::map::quadric {

    // Monomials of degree <= 4 in (x, y, z): the 35 moments M and D are built from (§2.1.1).
    inline constexpr std::size_t NUM_MOMENTS = 35;
    // m = (1, x, y, z, x^2, xy, xz, y^2, yz, z^2).
    inline constexpr std::size_t NUM_MONOMIALS = 10;

    using MomentArray = std::array<double, NUM_MOMENTS>;
    using Vector10d = Eigen::Matrix<double, 10, 1>;
    using Matrix10d = Eigen::Matrix<double, 10, 10>;

    // Weighted moments in the cell frame x~ = (x - origin) / scale.
    struct QuadricMoments {
        Eigen::Vector3d origin{Eigen::Vector3d::Zero()};
        MomentArray sums{};
    };

    struct QuadricFit {
        Vector10d theta{Vector10d::Zero()};
        // e_q in m^2: mean squared algebraic residual after |grad F|^2 normalization.
        double error{0.0};
        double fit_weight{0.0};
        // F(x~) = x~' A x~ + b' x~ + c, A = frame * diag(eigenvalues) * frame'.
        Eigen::Matrix3d frame{Eigen::Matrix3d::Identity()};
        Eigen::Vector3d eigenvalues{Eigen::Vector3d::Zero()};
        Eigen::Vector3d linear{Eigen::Vector3d::Zero()};
        double constant{0.0};
    };

    struct FitParameters {
        double scale{1.0};
        double prior_sigma_x{0.01};
        double prior_tau_q{0.5};
    };

    struct FootResult {
        // Signed distance in x~ units along normal (normal = unit gradient at the foot).
        double distance{0.0};
        Eigen::Vector3d normal{Eigen::Vector3d::UnitZ()};
    };

    void addPoint(QuadricMoments& moments, const Eigen::Vector3d& point, double weight, double scale);

    Matrix10d momentMatrix(const MomentArray& sums);
    Matrix10d gradientMomentMatrix(const MomentArray& sums);
    // G(x~): 10x3 Jacobian of m at x~.
    Eigen::Matrix<double, 10, 3> monomialGradient(const Eigen::Vector3d& x);
    double evaluate(const QuadricFit& fit, const Eigen::Vector3d& x);
    Eigen::Vector3d gradient(const QuadricFit& fit, const Eigen::Vector3d& x);

    // Constrained fit (quad_n_fit=2): theta = (M+L)^-1 a / a'(M+L)^-1 a, a = G(mu~)' n.
    std::optional<QuadricFit> fitConstrained(const QuadricMoments& moments, double total_weight,
                                             const Eigen::Vector3d& mean, const Eigen::Vector3d& normal,
                                             const FitParameters& params);

    // Closest point on F = 0 via Newton with bracketing on the Lagrange multiplier, in the principal
    // frame of A. max_iterations = 1 is the Sampson distance F / |grad F|.
    FootResult foot(const QuadricFit& fit, const Eigen::Vector3d& query, int max_iterations);
}
