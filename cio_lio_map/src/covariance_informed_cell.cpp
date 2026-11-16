#include "cio_lio_map/covariance_informed_cell.hpp"
#include "cio_lio_map/voxel_gaussian.hpp"
#include <Eigen/Eigenvalues>
#include <sophus/so3.hpp>
#include <algorithm>
#include <cmath>

namespace cio_lio::map  {

    namespace {
        constexpr double LEGACY_MIN_VARIANCE = 1e-4;
        constexpr double THICKNESS_EPSILON = 1e-4;
        constexpr double VOLUME_RATIO = 0.3;
        constexpr double QUADRIC_MIN_WEIGHT_MATURE = 20.0;
        constexpr double QUADRIC_MIN_WEIGHT_EARLY = 5.0;
        constexpr int THIN_PLANE_MAX_SCANS = 3;
        constexpr double SELECTION_FLOOR = 0.005;
        constexpr double MAX_EFFECTIVE_WEIGHT = 300.0;
        constexpr double QUADRIC_PARAMETERS = 10.0;
        constexpr double PLANE_PARAMETERS = 3.0;
        constexpr double SUPPORT_INNER = 2.5;
        constexpr double SUPPORT_OUTER = 3.5;
        constexpr double MIN_REFIT_GROWTH = 3.0;
        constexpr double REFIT_GROWTH_RATIO = 0.25;

        template <typename T>
        std::unique_ptr<T> cloneOrNull(const std::unique_ptr<T>& source) {
            return source ? std::make_unique<T>(*source) : nullptr;
        }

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

        double supportBlend(double mahalanobis) {
            if (mahalanobis <= SUPPORT_INNER) {
                return 1.0;
            }
            if (mahalanobis >= SUPPORT_OUTER) {
                return 0.0;
            }
            const double u = (SUPPORT_OUTER - mahalanobis) / (SUPPORT_OUTER - SUPPORT_INNER);
            return u * u * (3.0 - 2.0 * u);
        }
    } // namespace

    CellModelConfig CovarianceInformedCell::s_config{};

    void CovarianceInformedCell::setModelConfig(const CellModelConfig& config) { s_config = config; }

    const CellModelConfig& CovarianceInformedCell::modelConfig() { return s_config; }

    CovarianceInformedCell::CovarianceInformedCell():
    m_accumulated_points{0},
    m_weight_sum{0.0},
    m_weight_sq_sum{0.0},
    m_mean{Eigen::Vector3d::Zero()},
    m_covariance_sum{Eigen::Matrix3d::Zero()},
    m_information_matrix{Eigen::Matrix3d::Identity()},
    m_normal{Eigen::Vector3d::UnitZ()},
    m_smallest_variance{0.0},
    m_scan_count{0},
    m_model{CellModel::INACTIVE},
    m_dirty{false}
    {}

    CovarianceInformedCell::CovarianceInformedCell(const Eigen::Vector3d& init_point):
    CovarianceInformedCell()
    {
        if (quadMomentsNeeded(s_config)) {
            m_moments = std::make_unique<quadric::QuadricMoments>();
            m_moments->origin = init_point;
            quadric::addPoint(*m_moments, init_point, 1.0, s_config.voxel_size);
        }
        addWeightedPoint(init_point, 1.0);
        m_dirty = true;
    }

    CovarianceInformedCell::CovarianceInformedCell(const CovarianceInformedCell& other):
    m_accumulated_points{other.m_accumulated_points},
    m_weight_sum{other.m_weight_sum},
    m_weight_sq_sum{other.m_weight_sq_sum},
    m_mean{other.m_mean},
    m_covariance_sum{other.m_covariance_sum},
    m_information_matrix{other.m_information_matrix},
    m_normal{other.m_normal},
    m_smallest_variance{other.m_smallest_variance},
    m_scan_count{other.m_scan_count},
    m_model{other.m_model},
    m_dirty{other.m_dirty},
    m_moments{cloneOrNull(other.m_moments)},
    m_fit{cloneOrNull(other.m_fit)},
    m_tangent{cloneOrNull(other.m_tangent)}
    {}

    CovarianceInformedCell& CovarianceInformedCell::operator=(const CovarianceInformedCell& other)
    {
        if (this != &other) {
            CovarianceInformedCell copy(other);
            *this = std::move(copy);
        }
        return *this;
    }

    void CovarianceInformedCell::addWeightedPoint(const Eigen::Vector3d& point, double weight)
    {
        ++m_accumulated_points;
        m_weight_sum += weight;
        m_weight_sq_sum += weight * weight;
        const Eigen::Vector3d delta = point - m_mean;
        // Unit weights keep the original `delta / n` rounding, so p2d maps stay bit-identical.
        if (weight == 1.0) {
            m_mean += delta / m_weight_sum;
        } else {
            m_mean += (weight / m_weight_sum) * delta;
        }
        const Eigen::Vector3d delta2 = point - m_mean;
        if (weight == 1.0) {
            m_covariance_sum += delta * delta2.transpose();
        } else {
            m_covariance_sum += weight * delta * delta2.transpose();
        }
    }

    void CovarianceInformedCell::addGroupStatistics(std::span<const Eigen::Vector3d> points, double weight)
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
        const double total_weight = m_weight_sum + group_weight;
        const Eigen::Vector3d delta = group_mean - m_mean;
        m_mean += (group_weight / total_weight) * delta;
        m_covariance_sum += weight * group_scatter + (m_weight_sum * group_weight / total_weight) * delta * delta.transpose();
        m_weight_sum = total_weight;
        m_weight_sq_sum += count * weight * weight;
        m_accumulated_points += static_cast<int>(points.size());
    }

    void CovarianceInformedCell::add_point(const Eigen::Vector3d& point)
    {
        if (m_moments) {
            quadric::addPoint(*m_moments, point, 1.0, s_config.voxel_size);
        }
        addWeightedPoint(point, 1.0);
        m_dirty = true;
    }

    void CovarianceInformedCell::addMoments(std::span<const Eigen::Vector3d> points, double weight)
    {
        if (!m_moments) {
            return;
        }
        const std::size_t count = points.size();
        const auto cap = static_cast<std::size_t>(std::max(0, s_config.quad_n_mom_cap));
        if (cap > 0 && count > cap) {
            // At most `cap` points at a regular stride, reweighted so the scan keeps its total weight.
            const double reweighted = weight * static_cast<double>(count) / static_cast<double>(cap);
            for (std::size_t k = 0; k < cap; ++k) {
                quadric::addPoint(*m_moments, points[k * count / cap], reweighted, s_config.voxel_size);
            }
            return;
        }
        for (const Eigen::Vector3d& point : points) {
            quadric::addPoint(*m_moments, point, weight, s_config.voxel_size);
        }
    }

    void CovarianceInformedCell::addScanGroup(std::span<const Eigen::Vector3d> points)
    {
        addScanGroupStatistics(points);
        update_information();
    }

    void CovarianceInformedCell::addScanGroupStatistics(std::span<const Eigen::Vector3d> points)
    {
        if (points.empty()) {
            return;
        }
        const double weight = s_config.map_scan_weight
            ? std::min(1.0, 1.0 / static_cast<double>(points.size()))
            : 1.0;
        if (!m_moments && quadMomentsNeeded(s_config)) {
            m_moments = std::make_unique<quadric::QuadricMoments>();
            m_moments->origin = m_accumulated_points == 0 ? points.front() : m_mean;
        }
        if (s_config.residual == ResidualType::QUAD_N) {
            addGroupStatistics(points, weight);
        } else {
            // p2d keeps the point-by-point Welford, bit-identical to add_point().
            for (const Eigen::Vector3d& point : points) {
                addWeightedPoint(point, weight);
            }
        }
        addMoments(points, weight);
        ++m_scan_count;
        m_dirty = true;
    }

    void CovarianceInformedCell::merge_aggregate(const Eigen::Vector3d& other_mean,
                                                  const Eigen::Matrix3d& other_covariance_sum, int other_count)
    {
        if (other_count <= 0) {
            return;
        }
        const VoxelGaussian combined =
            merge_gaussians(VoxelGaussian{m_mean, m_covariance_sum, m_accumulated_points},
                             VoxelGaussian{other_mean, other_covariance_sum, other_count});
        m_mean = combined.mean;
        m_covariance_sum = combined.covariance_sum;
        m_accumulated_points = combined.count;
        m_weight_sum += static_cast<double>(other_count);
        m_weight_sq_sum += static_cast<double>(other_count);
        m_dirty = true;
    }

    VoxelGaussian CovarianceInformedCell::get_aggregate() const
    {
        return VoxelGaussian{m_mean, m_covariance_sum, m_accumulated_points};
    }

    Eigen::Matrix3d CovarianceInformedCell::legacyCovariance() const
    {
        if (m_accumulated_points < kMinPointsForCovariance)
        {
            return Eigen::Matrix3d::Identity();
        }
        return covariance() + LEGACY_MIN_VARIANCE * Eigen::Matrix3d::Identity();
    }

    Eigen::Matrix3d CovarianceInformedCell::covariance() const
    {
        // Reliability-weight normalization (§2.2): equals S / (n - 1) for unit weights.
        const double denominator = m_weight_sum - m_weight_sq_sum / m_weight_sum;
        if (!(m_weight_sum > 0.0) || !(denominator > 0.0)) {
            return Eigen::Matrix3d::Zero();
        }
        return m_covariance_sum / denominator;
    }

    void CovarianceInformedCell::update_information()
    {
        if (!m_dirty) {
            return;
        }
        m_dirty = false;
        if (s_config.residual == ResidualType::P2D) {
            m_information_matrix = m_accumulated_points < kMinPointsForCovariance
                ? Eigen::Matrix3d::Identity()
                : Eigen::Matrix3d(legacyCovariance().inverse());
            return;
        }
        updateInformationModel();
    }

    void CovarianceInformedCell::refitQuadricIfNeeded(double min_weight, const Eigen::Vector3d& normal)
    {
        if (!m_moments || m_weight_sum < min_weight) {
            return;
        }
        if (m_fit) {
            const double growth = std::max(MIN_REFIT_GROWTH, REFIT_GROWTH_RATIO * m_fit->fit_weight);
            if (m_weight_sum < m_fit->fit_weight + growth) {
                return;
            }
        }
        const quadric::FitParameters params{s_config.voxel_size, s_config.quad_prior_sigma_x,
                                            s_config.quad_prior_tau_q};
        auto fit = quadric::fitConstrained(*m_moments, m_weight_sum, m_mean, normal, params);
        if (fit) {
            m_fit = std::make_unique<quadric::QuadricFit>(*fit);
        }
    }

    // Model selection, cio_lio_step.md §2.1 and the per-version rules of §3-5.
    void CovarianceInformedCell::updateInformationModel()
    {
        if (m_scan_count < s_config.map_min_scans) {
            if (s_config.young_min_points > 0 &&
                m_accumulated_points >= std::max(s_config.young_min_points, kMinPointsForCovariance)) {
                // Task 63: young cells contribute like p2d's (gaussian) instead of staying inactive.
                const double young_sigma_sq = s_config.residual_sigma * s_config.residual_sigma;
                m_model = CellModel::GAUSSIAN;
                m_information_matrix = (covariance() + young_sigma_sq * Eigen::Matrix3d::Identity()).inverse() +
                                       s_config.information_floor_delta * Eigen::Matrix3d::Identity();
                return;
            }
            m_model = CellModel::INACTIVE;
            return;
        }
        const Eigen::Matrix3d sigma = covariance();
        if (s_config.quad_n_cls_mode == ClassificationMode::PLANE_OR_GAUSSIAN_ABSOLUTE && !(s_config.range_sigma > 0.0)) {
            // Task 58: mode 3 makes a cell gaussian when lambda0 - eps > tau^2 (times the hysteresis margin); that
            // is a positive-definiteness test of sigma - c I, decided here without the eigendecomposition, which only
            // planes need (for their normal). Undecided cells take the full path below. The normal and smallest
            // variance of a gaussian cell are only read with range_sigma > 0 or by quadrics, hence the guard.
            const double margin = m_model == CellModel::GAUSSIAN ? 1.0 - s_config.hysteresis : 1.0 + s_config.hysteresis;
            const double threshold = s_config.quad_n_cls * s_config.quad_n_cls * margin + THICKNESS_EPSILON;
            if (smallestEigenvalueExceeds(sigma, threshold)) {
                const double sigma_sq = s_config.residual_sigma * s_config.residual_sigma;
                m_model = CellModel::GAUSSIAN;
                m_information_matrix = (sigma + sigma_sq * Eigen::Matrix3d::Identity()).inverse() +
                                       s_config.information_floor_delta * Eigen::Matrix3d::Identity();
                return;
            }
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver;
        solver.computeDirect(sigma);
        const Eigen::Vector3d eigenvalues = solver.eigenvalues().cwiseMax(0.0);
        const Eigen::Vector3d normal = solver.eigenvectors().col(0);
        const double lambda0 = eigenvalues[0];
        const double lambda1 = eigenvalues[1];
        m_normal = normal;
        m_smallest_variance = lambda0;

        const double tau_sq = s_config.quad_n_cls * s_config.quad_n_cls;
        const bool was_gaussian = m_model == CellModel::GAUSSIAN;
        // With hysteresis 0, exceeds(v, t, any) is v > t: the original rules.
        const bool is_volume = exceeds(lambda0, VOLUME_RATIO * lambda1, was_gaussian);

        CellModel model = CellModel::PLANE;
        switch (s_config.quad_n_cls_mode) {
            case ClassificationMode::PLANE_OR_GAUSSIAN_ABSOLUTE:
                model = exceeds(lambda0 - THICKNESS_EPSILON, tau_sq, was_gaussian) ? CellModel::GAUSSIAN
                                                                                    : CellModel::PLANE;
                break;
            case ClassificationMode::PLANE_OR_GAUSSIAN_RELATIVE:
                // Original rule: plane if lambda0 < ratio * lambda1 (ties go to the gaussian).
                model = (s_config.hysteresis > 0.0
                             ? exceeds(lambda0, s_config.quad_n_cls_ratio * lambda1, was_gaussian)
                             : !(lambda0 < s_config.quad_n_cls_ratio * lambda1))
                            ? CellModel::GAUSSIAN
                            : CellModel::PLANE;
                break;
            case ClassificationMode::THICKNESS_WITH_QUADRIC: {
                if (m_scan_count < THIN_PLANE_MAX_SCANS || lambda0 <= tau_sq) {
                    model = CellModel::PLANE;
                    break;
                }
                bool quadric_wins = false;
                if (m_weight_sum >= QUADRIC_MIN_WEIGHT_MATURE) {
                    refitQuadricIfNeeded(QUADRIC_MIN_WEIGHT_MATURE, normal);
                    if (m_fit) {
                        const double effective = std::min(m_weight_sum, MAX_EFFECTIVE_WEIGHT);
                        const double quadric_error =
                            m_fit->error / std::pow(1.0 - QUADRIC_PARAMETERS / effective, 2);
                        const double plane_error = lambda0 / std::pow(1.0 - PLANE_PARAMETERS / effective, 2);
                        const double floor_sq = SELECTION_FLOOR * SELECTION_FLOOR;
                        quadric_wins = quadric_error <= tau_sq &&
                                       quadric_error + floor_sq < s_config.quad_n_sel * (plane_error + floor_sq);
                    }
                }
                if (quadric_wins) {
                    model = CellModel::QUADRIC;
                } else {
                    model = is_volume ? CellModel::GAUSSIAN : CellModel::PLANE;
                }
                break;
            }
            case ClassificationMode::QUADRIC_OR_GAUSSIAN:
            case ClassificationMode::QUADRIC_OR_GAUSSIAN_MATURE: {
                const double min_weight =
                    s_config.quad_n_cls_mode == ClassificationMode::QUADRIC_OR_GAUSSIAN
                        ? QUADRIC_MIN_WEIGHT_EARLY
                        : QUADRIC_MIN_WEIGHT_MATURE;
                if (m_weight_sum < min_weight) {
                    model = CellModel::PLANE;
                    break;
                }
                refitQuadricIfNeeded(min_weight, normal);
                if (!m_fit) {
                    model = is_volume ? CellModel::GAUSSIAN : CellModel::PLANE;
                } else {
                    model = (exceeds(m_fit->error, tau_sq, was_gaussian) && is_volume) ? CellModel::GAUSSIAN
                                                                                        : CellModel::QUADRIC;
                }
                break;
            }
        }
        m_model = model;

        const double sigma_sq = s_config.residual_sigma * s_config.residual_sigma;
        const Eigen::Matrix3d floor = s_config.information_floor_delta * Eigen::Matrix3d::Identity();
        switch (model) {
            case CellModel::PLANE: {
                const double denominator = s_config.quad_n_floor ? lambda0 + sigma_sq : std::max(lambda0, 1e-6);
                m_information_matrix = normal * normal.transpose() / denominator + floor;
                if (s_config.plane_tangent_weight > 0.0) {
                    // Task 63: in-plane information, as the gaussian model has it, scaled by c.
                    for (int axis = 1; axis < 3; ++axis) {
                        const Eigen::Vector3d direction = solver.eigenvectors().col(axis);
                        m_information_matrix += s_config.plane_tangent_weight * direction *
                                                direction.transpose() / (eigenvalues[axis] + sigma_sq);
                    }
                }
                break;
            }
            case CellModel::GAUSSIAN:
                m_information_matrix =
                    (sigma + sigma_sq * Eigen::Matrix3d::Identity()).inverse() + floor;
                break;
            case CellModel::QUADRIC:
                if (!m_tangent) {
                    m_tangent = std::make_unique<TangentFrame>();
                }
                m_tangent->first_axis = solver.eigenvectors().col(1);
                m_tangent->second_axis = solver.eigenvectors().col(2);
                m_tangent->first_variance = std::max(lambda1, 1e-12);
                m_tangent->second_variance = std::max(eigenvalues[2], 1e-12);
                break;
            case CellModel::INACTIVE:
                break;
        }
    }

    void CovarianceInformedCell::get_points(PointList& points) const
    {
        points.assign(1, m_mean);
    }

    void CovarianceInformedCell::get_information(visualizeInformation& info) const
    {
        const Eigen::Matrix3d shown =
            s_config.residual == ResidualType::P2D ? legacyCovariance() : covariance();
        info = std::make_tuple(m_mean, shown, m_accumulated_points);
    }

    double CovarianceInformedCell::get_distance(const Eigen::Vector3d& point) const
    {
        return  (m_mean - point).norm();
    }

    bool CovarianceInformedCell::isActive() const
    {
        return s_config.residual == ResidualType::P2D || m_model != CellModel::INACTIVE;
    }

    void CovarianceInformedCell::get_contribution(const Eigen::Vector3d& point_local, const Sophus::SE3d& pose,
                                                    LinearSystem& ls) const
    {
        if (s_config.residual == ResidualType::QUAD_N) {
            if (m_model == CellModel::INACTIVE) {
                ls = std::make_tuple(Matrix6d::Zero(), Vector6d::Zero(), 0.0);
                return;
            }
            if (m_model == CellModel::QUADRIC && m_fit && m_tangent) {
                quadricContribution(point_local, pose, ls);
                return;
            }
        }
        const Eigen::Matrix3d rotation = pose.rotationMatrix();
        const Eigen::Vector3d residual = rotation * point_local + pose.translation() - m_mean;
        const bool quad_n = s_config.residual == ResidualType::QUAD_N;
        // Task 63: per-point information when the noise grows with range (plane_tangent is not applied then).
        const Eigen::Matrix3d information =
            quad_n && s_config.range_sigma > 0.0 ? rangeInformation(point_local) : m_information_matrix;
        const Eigen::Vector3d information_residual = information * residual;
        double robust = 1.0;
        if (quad_n) {
            robust = maturityWeight();
            if (s_config.robust_scale > 0.0) {
                robust *= robustWeight(residual.dot(information_residual));
            }
        }
        // Task 58: J = R [I, -P] with P = hat(point_local), so with W = R^T Omega R and g = R^T Omega r
        //   J^T Omega J = [[W, -W P], [P W, -P W P]],   J^T Omega r = [g; point_local x g]
        // (P^T = -P). The P products are cross products: row i of W P is W_i x p, column j of P M is p x M_j.
        // Same system as the dense 6x3 products up to rounding, with about 40% fewer operations.
        const Eigen::Matrix3d weighted = rotation.transpose() * information * rotation;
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

    double CovarianceInformedCell::robustWeight(double squared_mahalanobis)
    {
        const double scale_sq = s_config.robust_scale * s_config.robust_scale;
        const double cauchy = 1.0 / (1.0 + squared_mahalanobis / scale_sq);
        return s_config.robust_kernel == 1 ? cauchy * cauchy : cauchy;  // 1: Geman-McClure
    }

    bool CovarianceInformedCell::exceeds(double value, double threshold, bool currently_above)
    {
        // Leaving the current side of the threshold takes a margin of h on the threshold's scale.
        const double margin = currently_above ? 1.0 - s_config.hysteresis : 1.0 + s_config.hysteresis;
        return value > threshold * margin;
    }

    double CovarianceInformedCell::maturityWeight() const
    {
        if (s_config.mature_scans <= 0) {
            return 1.0;
        }
        const double active_scans = static_cast<double>(m_scan_count - s_config.map_min_scans + 1);
        return std::clamp(active_scans / static_cast<double>(s_config.mature_scans), 0.0, 1.0);
    }

    Eigen::Matrix3d CovarianceInformedCell::rangeInformation(const Eigen::Vector3d& point_local) const
    {
        const double range_term = s_config.range_sigma * point_local.norm();
        const double sigma_sq = s_config.residual_sigma * s_config.residual_sigma + range_term * range_term;
        const Eigen::Matrix3d floor = s_config.information_floor_delta * Eigen::Matrix3d::Identity();
        if (m_model == CellModel::PLANE && m_scan_count >= s_config.map_min_scans) {
            const double denominator =
                s_config.quad_n_floor ? m_smallest_variance + sigma_sq : std::max(m_smallest_variance, 1e-6);
            return m_normal * m_normal.transpose() / denominator + floor;
        }
        return (covariance() + sigma_sq * Eigen::Matrix3d::Identity()).inverse() + floor;
    }

    void CovarianceInformedCell::quadricContribution(const Eigen::Vector3d& point_local, const Sophus::SE3d& pose,
                                                     LinearSystem& ls) const
    {
        const Eigen::Vector3d point = pose * point_local;
        const Eigen::Vector3d offset = point - m_mean;
        const double plane_residual = m_normal.dot(offset);

        const double first = m_tangent->first_axis.dot(offset);
        const double second = m_tangent->second_axis.dot(offset);
        const double mahalanobis = std::sqrt(first * first / m_tangent->first_variance +
                                             second * second / m_tangent->second_variance);
        const double alpha = supportBlend(mahalanobis);

        double residual = plane_residual;
        Eigen::Vector3d direction = m_normal;
        if (alpha > 0.0) {
            const double scale = s_config.voxel_size;
            const quadric::FootResult foot =
                quadric::foot(*m_fit, (point - m_moments->origin) / scale, s_config.quad_n_foot_iters);
            Eigen::Vector3d quadric_normal = foot.normal;
            double quadric_distance = foot.distance * scale;
            if (quadric_normal.dot(m_normal) < 0.0) {
                quadric_normal = -quadric_normal;
                quadric_distance = -quadric_distance;
            }
            residual = alpha * quadric_distance + (1.0 - alpha) * plane_residual;
            direction = alpha * quadric_normal + (1.0 - alpha) * m_normal;
        }
        double sigma_sq = s_config.residual_sigma * s_config.residual_sigma;
        if (s_config.range_sigma > 0.0) {
            const double range_term = s_config.range_sigma * point_local.norm();
            sigma_sq += range_term * range_term;
        }
        double weight = 1.0 / (sigma_sq + alpha * m_fit->error + (1.0 - alpha) * m_smallest_variance);
        if (s_config.robust_scale > 0.0) {
            weight *= robustWeight(weight * residual * residual);
        }
        weight *= maturityWeight();

        const Eigen::Matrix3d& R = pose.rotationMatrix();
        Vector6d jacobian;
        jacobian.head<3>() = R.transpose() * direction;
        jacobian.tail<3>() = -(Sophus::SO3d::hat(point_local).transpose() * (R.transpose() * direction));
        ls = std::make_tuple(weight * jacobian * jacobian.transpose(),
                             weight * residual * jacobian,
                             residual * residual);
    }
}
