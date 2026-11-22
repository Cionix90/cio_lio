#include "cio_lio_map/covariance_informed_cell.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

namespace cio_lio::map  {

    namespace {
        constexpr double THICKNESS_EPSILON = 1e-4;

        // Whether the smallest eigenvalue of the symmetric matrix exceeds c, i.e. sigma - c I is positive definite
        // (Sylvester: all leading principal minors positive). Lower triangle, as SelfAdjointEigenSolver reads it.
        bool smallestEigenvalueExceeds(const Eigen::Matrix3d& sigma, double c) {
            const double a = sigma(0, 0) - c;
            const double d = sigma(1, 1) - c;
            const double f = sigma(2, 2) - c;
            const double b = sigma(1, 0);
            const double g = sigma(2, 0);
            const double e = sigma(2, 1);
            if (!(a > 0.0)) {
                return false;
            }
            if (!(a * d - b * b > 0.0)) {
                return false;
            }
            const double determinant = a * (d * f - e * e) - b * (b * f - e * g) + g * (b * e - d * g);
            return determinant > 0.0;
        }
    } // namespace

    CellModelConfig CovarianceInformedCell::s_config{};

    void CovarianceInformedCell::setModelConfig(const CellModelConfig& config) { s_config = config; }

    const CellModelConfig& CovarianceInformedCell::modelConfig() { return s_config; }

    CovarianceInformedCell::CovarianceInformedCell():
    m_accumulated_points{0},
    m_sector_sum{},
    m_weight_sum{0.0},
    m_weight_sq_sum{0.0},
    m_mean{Eigen::Vector3d::Zero()},
    m_covariance_sum{Eigen::Matrix3d::Zero()},
    m_information_matrix{Eigen::Matrix3d::Identity()},
    m_scan_count{0},
    m_model{CellModel::INACTIVE},
    m_dirty{false}
    {}

    void CovarianceInformedCell::addGroupStatistics(std::span<const Eigen::Vector3d> points, double weight,
                                                    const AlignmentSector* sector)
    {
        // Task 58: every point of a scan's group has the same weight w, so the group is reduced on its own (mean,
        // then the 6 distinct entries of the scatter about it) and merged once with the weighted Chan formula:
        //   W' = W + n w,  mean' = mean + (n w / W') d,  S' = S + w S_g + (W n w / W') d d^T,  d = mean_g - mean.
        // Same result as n weighted Welford steps up to rounding, without a division and a dependency chain per point.
        const auto count = static_cast<double>(points.size());
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        for (const Eigen::Vector3d& point : points) {
            sum += point;
        }
        const Eigen::Vector3d group_mean = sum / count;
        double xx = 0.0, xy = 0.0, xz = 0.0, yy = 0.0, yz = 0.0, zz = 0.0;
        for (const Eigen::Vector3d& point : points) {
            const Eigen::Vector3d d = point - group_mean;
            xx += d.x() * d.x();
            xy += d.x() * d.y();
            xz += d.x() * d.z();
            yy += d.y() * d.y();
            yz += d.y() * d.z();
            zz += d.z() * d.z();
        }
        Eigen::Matrix3d group_scatter;
        group_scatter << xx, xy, xz, xy, yy, yz, xz, yz, zz;

        const double group_weight = weight * count;
        if (sector != nullptr) {
            // Task 81: every point's sector, propagated one by one, summed with the points' weights: the group's
            // weight times the mean of the sectors over its points, exact from the group's mean and scatter.
            const Eigen::Matrix3d spread = sector->meanOverPoints(group_mean, group_scatter / count);
            m_sector_sum[0] += static_cast<float>(group_weight * spread(0, 0));
            m_sector_sum[1] += static_cast<float>(group_weight * spread(0, 1));
            m_sector_sum[2] += static_cast<float>(group_weight * spread(0, 2));
            m_sector_sum[3] += static_cast<float>(group_weight * spread(1, 1));
            m_sector_sum[4] += static_cast<float>(group_weight * spread(1, 2));
            m_sector_sum[5] += static_cast<float>(group_weight * spread(2, 2));
        }
        const double total_weight = m_weight_sum + group_weight;
        const Eigen::Vector3d delta = group_mean - m_mean;
        m_mean += (group_weight / total_weight) * delta;
        m_covariance_sum += weight * group_scatter + (m_weight_sum * group_weight / total_weight) * delta * delta.transpose();
        m_weight_sum = total_weight;
        m_weight_sq_sum += count * weight * weight;
        m_accumulated_points += static_cast<int>(points.size());
    }

    void CovarianceInformedCell::addScanGroup(std::span<const Eigen::Vector3d> points)
    {
        addScanGroupStatistics(points);
        update_information();
    }

    void CovarianceInformedCell::addScanGroupStatistics(std::span<const Eigen::Vector3d> points)
    {
        accumulateScanGroup(points, nullptr);
    }

    void CovarianceInformedCell::addScanGroupStatistics(std::span<const Eigen::Vector3d> points,
                                                        const AlignmentSector& sector)
    {
        accumulateScanGroup(points, &sector);
    }

    void CovarianceInformedCell::accumulateScanGroup(std::span<const Eigen::Vector3d> points,
                                                     const AlignmentSector* sector)
    {
        if (points.empty()) {
            return;
        }
        const double weight = s_config.map_scan_weight
            ? std::min(1.0, 1.0 / static_cast<double>(points.size()))
            : 1.0;
        addGroupStatistics(points, weight, sector);
        ++m_scan_count;
        m_dirty = true;
    }

    Eigen::Matrix3d CovarianceInformedCell::covariance() const
    {
        // Reliability-weight normalization: equals S / (n - 1) for unit weights.
        const double denominator = m_weight_sum - m_weight_sq_sum / m_weight_sum;
        if (!(m_weight_sum > 0.0) || !(denominator > 0.0)) {
            return Eigen::Matrix3d::Zero();
        }
        return m_covariance_sum / denominator;
    }

    bool CovarianceInformedCell::hasAlignmentSector() const
    {
        // The sectors are positive semi-definite: a zero trace means that no group brought one.
        return m_sector_sum[0] + m_sector_sum[3] + m_sector_sum[5] > 0.0f;
    }

    Eigen::Matrix3d CovarianceInformedCell::alignmentSector() const
    {
        if (!hasAlignmentSector() || !(m_weight_sum > 0.0)) {
            return Eigen::Matrix3d::Zero();
        }
        Eigen::Matrix3d sector;
        sector << m_sector_sum[0], m_sector_sum[1], m_sector_sum[2],
                  m_sector_sum[1], m_sector_sum[3], m_sector_sum[4],
                  m_sector_sum[2], m_sector_sum[4], m_sector_sum[5];
        return sector / m_weight_sum;
    }

    void CovarianceInformedCell::update_information()
    {
        if (!m_dirty) {
            return;
        }
        m_dirty = false;
        updateInformationModel();
    }

    // Model selection: inactive below map_min_scans, then gaussian if lambda0 - eps > tau^2, else plane (Task 85:
    // with quad_n_cls_second, a plane also needs lambda1 - eps > quad_n_cls_second^2, with quad_n_ratio
    // lambda1 > quad_n_ratio * lambda0, else gaussian).
    void CovarianceInformedCell::updateInformationModel()
    {
        if (m_scan_count < s_config.map_min_scans) {
            m_model = CellModel::INACTIVE;
            return;
        }
        const Eigen::Matrix3d sigma = covariance();
        const double sigma_sq = s_config.residual_sigma * s_config.residual_sigma;
        const Eigen::Matrix3d floor = s_config.information_floor_delta * Eigen::Matrix3d::Identity();
        const double tau_sq = s_config.quad_n_cls * s_config.quad_n_cls;
        // Task 81: the alignment sector widens the spread the information inverts, not the shape that selects the
        // model (a plane stays a plane however uncertain its position).
        const bool sector = hasAlignmentSector();
        const auto set_gaussian = [&]() {
            m_model = CellModel::GAUSSIAN;
            if (sector) {
                m_information_matrix =
                    (sigma + sigma_sq * Eigen::Matrix3d::Identity() + alignmentSector()).inverse() + floor;
            } else {
                m_information_matrix = (sigma + sigma_sq * Eigen::Matrix3d::Identity()).inverse() + floor;
            }
        };
        // Task 58: lambda0 > tau^2 + eps is a positive-definiteness test of sigma - c I, decided without the
        // eigendecomposition, which only planes need (for their normal). Undecided cells take the full path below.
        if (smallestEigenvalueExceeds(sigma, tau_sq + THICKNESS_EPSILON)) {
            set_gaussian();
            return;
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver;
        solver.computeDirect(sigma);
        const double lambda0 = std::max(solver.eigenvalues()[0], 0.0);
        if (lambda0 - THICKNESS_EPSILON > tau_sq) {
            set_gaussian();
            return;
        }
        // Task 85: a plane must be thin in one direction and spread in the other two, the normal being then well
        // defined; a cell narrow along lambda1 too is a gaussian.
        if (s_config.quad_n_cls_second > 0.0 &&
            solver.eigenvalues()[1] - THICKNESS_EPSILON <= s_config.quad_n_cls_second * s_config.quad_n_cls_second) {
            set_gaussian();
            return;
        }
        // Task 85, relative rule: the second direction must be quad_n_ratio times the thickness in variance.
        if (s_config.quad_n_ratio > 0.0 && !(solver.eigenvalues()[1] > s_config.quad_n_ratio * lambda0)) {
            set_gaussian();
            return;
        }
        m_model = CellModel::PLANE;
        const Eigen::Vector3d normal = solver.eigenvectors().col(0);
        double denominator = s_config.quad_n_floor ? lambda0 + sigma_sq : std::max(lambda0, 1e-6);
        if (sector) {
            denominator += normal.dot(alignmentSector() * normal);
        }
        m_information_matrix = normal * normal.transpose() / denominator + floor;
    }

    void CovarianceInformedCell::get_points(PointList& points) const
    {
        points.assign(1, m_mean);
    }

    void CovarianceInformedCell::get_information(visualizeInformation& info) const
    {
        info = std::make_tuple(m_mean, covariance(), m_accumulated_points);
    }

    double CovarianceInformedCell::get_distance(const Eigen::Vector3d& point) const
    {
        return  (m_mean - point).norm();
    }

    bool CovarianceInformedCell::isActive() const
    {
        return m_model != CellModel::INACTIVE;
    }

    void CovarianceInformedCell::get_contribution(const Eigen::Vector3d& point_local, const Sophus::SE3d& pose,
                                                    LinearSystem& ls) const
    {
        if (m_model == CellModel::INACTIVE) {
            ls = std::make_tuple(Matrix6d::Zero(), Vector6d::Zero(), 0.0);
            return;
        }
        const Eigen::Matrix3d rotation = pose.rotationMatrix();
        const Eigen::Vector3d residual = rotation * point_local + pose.translation() - m_mean;
        const Eigen::Vector3d information_residual = m_information_matrix * residual;
        double robust = 1.0;
        if (s_config.robust_scale > 0.0) {
            robust *= robustWeight(residual.dot(information_residual));
        }
        // Task 58: J = R [I, -P] with P = hat(point_local), so with W = R^T Omega R and g = R^T Omega r
        //   J^T Omega J = [[W, -W P], [P W, -P W P]],   J^T Omega r = [g; point_local x g]
        // (P^T = -P). The P products are cross products: row i of W P is W_i x p, column j of P M is p x M_j.
        // Same system as the dense 6x3 products up to rounding, with about 40% fewer operations.
        const Eigen::Matrix3d weighted = rotation.transpose() * m_information_matrix * rotation;
        const Eigen::Vector3d gradient = rotation.transpose() * information_residual;
        Eigen::Matrix3d weighted_hat;  // W P
        for (int row = 0; row < 3; ++row) {
            weighted_hat.row(row) = weighted.row(row).transpose().cross(point_local).transpose();
        }
        Matrix6d hessian;
        hessian.topLeftCorner<3, 3>() = weighted;
        hessian.topRightCorner<3, 3>() = -weighted_hat;
        hessian.bottomLeftCorner<3, 3>() = -weighted_hat.transpose();
        for (int col = 0; col < 3; ++col) {
            hessian.block<3, 1>(3, 3 + col) = -point_local.cross(weighted_hat.col(col));
        }
        Vector6d gradient_6d;
        gradient_6d.head<3>() = gradient;
        gradient_6d.tail<3>() = point_local.cross(gradient);
        ls = std::make_tuple(robust * hessian, robust * gradient_6d, residual.squaredNorm());
    }

    double CovarianceInformedCell::icpWeight(const Eigen::Vector3d& residual) const
    {
        if (!(s_config.robust_scale > 0.0)) {
            return 1.0;
        }
        return robustWeight(residual.dot(m_information_matrix * residual));
    }

    CellNormal CovarianceInformedCell::thinnestDirection() const
    {
        if (m_model == CellModel::PLANE) {
            // Task 66: a plane's information already holds its decomposition, Omega - delta I = n n^T / d with
            // d = lambda0 + sigma^2 (quad_n_floor) or max(lambda0, 1e-6): the trace of the rank-one part is 1 / d
            // and its largest column is n scaled. Same values as the eigen-decomposition up to rounding.
            const Eigen::Matrix3d rank_one =
                m_information_matrix - s_config.information_floor_delta * Eigen::Matrix3d::Identity();
            Eigen::Index column = 0;
            rank_one.diagonal().maxCoeff(&column);
            double denominator = 1.0 / rank_one.trace();
            const Eigen::Vector3d normal = rank_one.col(column).normalized();
            if (hasAlignmentSector()) {
                // Task 81: the denominator also holds the alignment sector along the normal.
                denominator -= normal.dot(alignmentSector() * normal);
            }
            const double sigma_sq = s_config.residual_sigma * s_config.residual_sigma;
            const double lambda0 = s_config.quad_n_floor ? denominator - sigma_sq : denominator;
            return CellNormal{std::max(lambda0, 0.0), normal};
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver;
        solver.computeDirect(covariance());
        return CellNormal{std::max(solver.eigenvalues()[0], 0.0), solver.eigenvectors().col(0)};
    }

    double CovarianceInformedCell::robustWeight(double squared_mahalanobis)
    {
        // Geman-McClure: the square of the Cauchy weight 1 / (1 + m^2 / k^2).
        const double scale_sq = s_config.robust_scale * s_config.robust_scale;
        const double cauchy = 1.0 / (1.0 + squared_mahalanobis / scale_sq);
        return cauchy * cauchy;
    }
}
