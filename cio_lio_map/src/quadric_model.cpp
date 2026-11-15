#include "cio_lio_map/quadric_model.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <vector>

namespace cio_lio::map::quadric {

    namespace {

        using Exponent = std::array<int, 3>;

        struct MonomialTables {
            std::array<Exponent, NUM_MOMENTS> exponents{};
            // index_of[a][b][c] for a + b + c <= 4.
            std::array<std::array<std::array<int, 5>, 5>, 5> index_of{};
            // Degree-by-degree evaluation: value[i] = value[parent[i]] * x[variable[i]] (34 products).
            std::array<int, NUM_MOMENTS> parent{};
            std::array<int, NUM_MOMENTS> variable{};
            std::array<std::array<int, NUM_MONOMIALS>, NUM_MONOMIALS> m_index{};
            struct GradientTerm {
                int row;
                int col;
                double coefficient;
                int moment;
            };
            std::vector<GradientTerm> d_terms;
        };

        MonomialTables buildTables() {
            MonomialTables tables;
            for (auto& plane : tables.index_of) {
                for (auto& line : plane) {
                    line.fill(-1);
                }
            }
            int count = 0;
            for (int degree = 0; degree <= 4; ++degree) {
                for (int a = degree; a >= 0; --a) {
                    for (int b = degree - a; b >= 0; --b) {
                        const int c = degree - a - b;
                        tables.exponents[count] = {a, b, c};
                        tables.index_of[a][b][c] = count;
                        ++count;
                    }
                }
            }
            tables.parent[0] = -1;
            tables.variable[0] = -1;
            for (std::size_t i = 1; i < NUM_MOMENTS; ++i) {
                Exponent e = tables.exponents[i];
                const int k = e[0] > 0 ? 0 : (e[1] > 0 ? 1 : 2);
                e[k] -= 1;
                tables.parent[i] = tables.index_of[e[0]][e[1]][e[2]];
                tables.variable[i] = k;
            }
            // The 10 monomials of m are the first 10 entries (degree <= 2) in the same ordering.
            for (std::size_t i = 0; i < NUM_MONOMIALS; ++i) {
                for (std::size_t j = 0; j < NUM_MONOMIALS; ++j) {
                    const Exponent& ei = tables.exponents[i];
                    const Exponent& ej = tables.exponents[j];
                    tables.m_index[i][j] = tables.index_of[ei[0] + ej[0]][ei[1] + ej[1]][ei[2] + ej[2]];
                    for (int k = 0; k < 3; ++k) {
                        if (ei[k] == 0 || ej[k] == 0) {
                            continue;
                        }
                        Exponent sum{ei[0] + ej[0], ei[1] + ej[1], ei[2] + ej[2]};
                        sum[k] -= 2;
                        tables.d_terms.push_back({static_cast<int>(i), static_cast<int>(j),
                                                  static_cast<double>(ei[k] * ej[k]),
                                                  tables.index_of[sum[0]][sum[1]][sum[2]]});
                    }
                }
            }
            return tables;
        }

        const MonomialTables& tables() {
            static const MonomialTables instance = buildTables();
            return instance;
        }

        Vector10d monomials(const Eigen::Vector3d& x) {
            const MonomialTables& t = tables();
            Vector10d m;
            m[0] = 1.0;
            for (std::size_t i = 1; i < NUM_MONOMIALS; ++i) {
                m[i] = m[t.parent[i]] * x[t.variable[i]];
            }
            return m;
        }

        Eigen::Matrix3d quadraticPart(const Vector10d& theta) {
            Eigen::Matrix3d a;
            a << theta[4], 0.5 * theta[5], 0.5 * theta[6],
                 0.5 * theta[5], theta[7], 0.5 * theta[8],
                 0.5 * theta[6], 0.5 * theta[8], theta[9];
            return a;
        }
    } // namespace

    void addPoint(QuadricMoments& moments, const Eigen::Vector3d& point, double weight, double scale) {
        const MonomialTables& t = tables();
        const Eigen::Vector3d x = (point - moments.origin) / scale;
        std::array<double, NUM_MOMENTS> values{};
        values[0] = 1.0;
        for (std::size_t i = 1; i < NUM_MOMENTS; ++i) {
            values[i] = values[t.parent[i]] * x[t.variable[i]];
        }
        for (std::size_t i = 0; i < NUM_MOMENTS; ++i) {
            moments.sums[i] += weight * values[i];
        }
    }

    Matrix10d momentMatrix(const MomentArray& sums) {
        const MonomialTables& t = tables();
        Matrix10d m;
        for (std::size_t i = 0; i < NUM_MONOMIALS; ++i) {
            for (std::size_t j = 0; j < NUM_MONOMIALS; ++j) {
                m(i, j) = sums[t.m_index[i][j]];
            }
        }
        return m;
    }

    Matrix10d gradientMomentMatrix(const MomentArray& sums) {
        Matrix10d d = Matrix10d::Zero();
        for (const auto& term : tables().d_terms) {
            d(term.row, term.col) += term.coefficient * sums[term.moment];
        }
        return d;
    }

    Eigen::Matrix<double, 10, 3> monomialGradient(const Eigen::Vector3d& x) {
        Eigen::Matrix<double, 10, 3> g = Eigen::Matrix<double, 10, 3>::Zero();
        g(1, 0) = 1.0;
        g(2, 1) = 1.0;
        g(3, 2) = 1.0;
        g(4, 0) = 2.0 * x[0];
        g(5, 0) = x[1];
        g(5, 1) = x[0];
        g(6, 0) = x[2];
        g(6, 2) = x[0];
        g(7, 1) = 2.0 * x[1];
        g(8, 1) = x[2];
        g(8, 2) = x[1];
        g(9, 2) = 2.0 * x[2];
        return g;
    }

    double evaluate(const QuadricFit& fit, const Eigen::Vector3d& x) {
        return fit.theta.dot(monomials(x));
    }

    Eigen::Vector3d gradient(const QuadricFit& fit, const Eigen::Vector3d& x) {
        return monomialGradient(x).transpose() * fit.theta;
    }

    std::optional<QuadricFit> fitConstrained(const QuadricMoments& moments, double total_weight,
                                             const Eigen::Vector3d& mean, const Eigen::Vector3d& normal,
                                             const FitParameters& params) {
        if (total_weight <= 0.0) {
            return std::nullopt;
        }
        const Matrix10d m = momentMatrix(moments.sums);
        Matrix10d regularized = m;
        const double prior = std::pow(params.prior_sigma_x / (params.scale * params.prior_tau_q), 2);
        for (int i = 4; i < 10; ++i) {
            regularized(i, i) += prior;
        }
        // Guards rank deficiency on the constant/linear block (e.g. all points exactly coplanar).
        regularized.diagonal().array() += 1e-12 * std::max(1.0, regularized.trace());

        const Eigen::Vector3d mean_local = (mean - moments.origin) / params.scale;
        const Vector10d a = monomialGradient(mean_local) * normal;
        const Eigen::LDLT<Matrix10d> ldlt(regularized);
        if (ldlt.info() != Eigen::Success) {
            return std::nullopt;
        }
        const Vector10d z = ldlt.solve(a);
        const double denominator = a.dot(z);
        if (!(std::abs(denominator) > std::numeric_limits<double>::min())) {
            return std::nullopt;
        }
        Vector10d theta = z / denominator;

        const double mean_gradient_sq = theta.dot(gradientMomentMatrix(moments.sums) * theta) / total_weight;
        if (!(mean_gradient_sq > 0.0) || !std::isfinite(mean_gradient_sq)) {
            return std::nullopt;
        }
        theta /= std::sqrt(mean_gradient_sq);

        QuadricFit fit;
        fit.theta = theta;
        fit.error = params.scale * params.scale * std::max(0.0, theta.dot(m * theta)) / total_weight;
        fit.fit_weight = total_weight;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver;
        solver.computeDirect(quadraticPart(theta));
        fit.frame = solver.eigenvectors();
        fit.eigenvalues = solver.eigenvalues();
        fit.linear = theta.segment<3>(1);
        fit.constant = theta[0];
        return fit;
    }

    FootResult foot(const QuadricFit& fit, const Eigen::Vector3d& query, int max_iterations) {
        FootResult result;
        const double f_query = evaluate(fit, query);
        const Eigen::Vector3d grad_query = gradient(fit, query);
        const double grad_norm = grad_query.norm();

        if (max_iterations <= 1) {
            if (grad_norm < 1e-12) {
                result.distance = 0.0;
                return result;
            }
            result.distance = f_query / grad_norm;
            result.normal = grad_query / grad_norm;
            return result;
        }

        // Principal frame: y_i(t) = (q_i - t b_i) / (1 + 2 t l_i) solves the Lagrange stationarity of
        // min |y - q|^2 s.t. F(y) = 0; g(t) = F(y(t)) is strictly decreasing on the interval where
        // every 1 + 2 t l_i > 0, which contains the closest foot.
        const Eigen::Vector3d q = fit.frame.transpose() * query;
        const Eigen::Vector3d b = fit.frame.transpose() * fit.linear;
        const Eigen::Vector3d& l = fit.eigenvalues;

        double lower = -std::numeric_limits<double>::infinity();
        double upper = std::numeric_limits<double>::infinity();
        for (int i = 0; i < 3; ++i) {
            if (l[i] > 0.0) {
                lower = std::max(lower, -0.5 / l[i]);
            } else if (l[i] < 0.0) {
                upper = std::min(upper, -0.5 / l[i]);
            }
        }

        auto evaluate_along = [&](double t, Eigen::Vector3d& y, double& g, double& dg) {
            g = fit.constant;
            dg = 0.0;
            for (int i = 0; i < 3; ++i) {
                const double denom = 1.0 + 2.0 * t * l[i];
                y[i] = (q[i] - t * b[i]) / denom;
                const double dy = -(b[i] + 2.0 * l[i] * q[i]) / (denom * denom);
                g += l[i] * y[i] * y[i] + b[i] * y[i];
                dg += (2.0 * l[i] * y[i] + b[i]) * dy;
            }
        };

        // g(0) = F(q): the root lies at t > 0 if F(q) > 0, else at t < 0.
        double lo = f_query > 0.0 ? 0.0 : lower;
        double hi = f_query > 0.0 ? upper : 0.0;
        double t = 0.0;
        Eigen::Vector3d y = q;
        for (int iteration = 0; iteration < max_iterations; ++iteration) {
            double g = 0.0;
            double dg = 0.0;
            evaluate_along(t, y, g, dg);
            if (std::abs(g) < 1e-14) {
                break;
            }
            if (g > 0.0) {
                lo = t;
            } else {
                hi = t;
            }
            double next = (dg < 0.0) ? t - g / dg : std::numeric_limits<double>::quiet_NaN();
            if (!(next > lo && next < hi)) {
                if (std::isfinite(lo) && std::isfinite(hi)) {
                    next = 0.5 * (lo + hi);
                } else if (std::isfinite(lo)) {
                    next = lo + std::max(1.0, std::abs(lo));
                } else {
                    next = hi - std::max(1.0, std::abs(hi));
                }
            }
            if (std::abs(next - t) <= 1e-12 * (1.0 + std::abs(t))) {
                t = next;
                double g_final = 0.0;
                double dg_final = 0.0;
                evaluate_along(t, y, g_final, dg_final);
                break;
            }
            t = next;
        }

        const Eigen::Vector3d foot_point = fit.frame * y;
        const Eigen::Vector3d grad_foot = gradient(fit, foot_point);
        const double grad_foot_norm = grad_foot.norm();
        if (grad_foot_norm < 1e-12) {
            result.distance = grad_norm > 1e-12 ? f_query / grad_norm : 0.0;
            result.normal = grad_norm > 1e-12 ? Eigen::Vector3d(grad_query / grad_norm) : result.normal;
            return result;
        }
        result.normal = grad_foot / grad_foot_norm;
        result.distance = result.normal.dot(query - foot_point);
        return result;
    }
}
