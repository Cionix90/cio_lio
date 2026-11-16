#pragma once

#include "cio_lio_map/cell_model_config.hpp"
#include "cio_lio_map/quadric_model.hpp"
#include "cio_lio_map/voxel_gaussian.hpp"
#include <Eigen/Core>
#include <Eigen/Dense>
#include <sophus/se3.hpp>
#include <memory>
#include <span>
#include <vector>

namespace cio_lio::map {

    inline constexpr size_t kMaxPointsPerVoxel = 20;
    inline constexpr int kMinPointsForCovariance = 5;
    using Matrix3_6d = Eigen::Matrix<double, 3, 6>;
    using Matrix6d = Eigen::Matrix<double, 6, 6>;
    using Vector6d = Eigen::Matrix<double, 6, 1>;
    using LinearSystem = std::tuple<Matrix6d, Vector6d, double>;
    using visualizeInformation = std::tuple<Eigen::Vector3d, Eigen::Matrix3d, int>;
    using PointList = std::vector<Eigen::Vector3d>;

    class CovarianceInformedCell
    {
        public:
            CovarianceInformedCell();
            explicit CovarianceInformedCell(const Eigen::Vector3d& init_point);
            CovarianceInformedCell(const CovarianceInformedCell& other);
            CovarianceInformedCell& operator=(const CovarianceInformedCell& other);
            CovarianceInformedCell(CovarianceInformedCell&& other) noexcept = default;
            CovarianceInformedCell& operator=(CovarianceInformedCell&& other) noexcept = default;
            ~CovarianceInformedCell() = default;

            // Process-wide model configuration (cio_lio_step.md §2.1), set once by LIO's constructor.
            static void setModelConfig(const CellModelConfig& config);
            static const CellModelConfig& modelConfig();

            void add_point(const Eigen::Vector3d& point);
            // One scan's worth of points falling in this cell (§2.2): each weighs min(1, 1/n) when
            // map_scan_weight is on, and the model is re-selected once at the end.
            void addScanGroup(std::span<const Eigen::Vector3d> points);
            // addScanGroup() without the model re-selection: the map runs the statistics of every cell first
            // and update_information() afterwards, so the two costs can be measured apart.
            void addScanGroupStatistics(std::span<const Eigen::Vector3d> points);
            void merge_aggregate(const Eigen::Vector3d& other_mean, const Eigen::Matrix3d& other_covariance_sum,
                                  int other_count);
            VoxelGaussian get_aggregate() const;
            void get_points(PointList& points) const;
            void get_information(visualizeInformation& info) const;
            void update_information();
            // Body-frame point plus pose; right-perturbation Jacobian J = [R, -R*hat(point_local)].
            void get_contribution(const Eigen::Vector3d& point_local, const Sophus::SE3d& pose, LinearSystem& ls) const;
            double get_distance(const Eigen::Vector3d& point) const;
            bool isActive() const;

            CellModel model() const { return m_model; }
            int scanCount() const { return m_scan_count; }
            double weightSum() const { return m_weight_sum; }
            bool hasQuadricMoments() const { return m_moments != nullptr; }
            const quadric::QuadricFit* quadricFit() const { return m_fit.get(); }
            Eigen::Matrix3d covariance() const;

            static constexpr std::size_t maxPointsPerVoxel = cio_lio::map::kMaxPointsPerVoxel;
        private:
            struct TangentFrame {
                Eigen::Vector3d first_axis{Eigen::Vector3d::UnitX()};
                Eigen::Vector3d second_axis{Eigen::Vector3d::UnitY()};
                double first_variance{1.0};
                double second_variance{1.0};
            };

            void addWeightedPoint(const Eigen::Vector3d& point, double weight);
            void addGroupStatistics(std::span<const Eigen::Vector3d> points, double weight);
            void addMoments(std::span<const Eigen::Vector3d> points, double weight);
            void updateInformationModel();
            void refitQuadricIfNeeded(double min_weight, const Eigen::Vector3d& normal);
            Eigen::Matrix3d legacyCovariance() const;
            void quadricContribution(const Eigen::Vector3d& point_local, const Sophus::SE3d& pose,
                                     LinearSystem& ls) const;
            static double robustWeight(double squared_mahalanobis);
            static bool exceeds(double value, double threshold, bool currently_above);
            double maturityWeight() const;
            Eigen::Matrix3d rangeInformation(const Eigen::Vector3d& point_local) const;

            int m_accumulated_points;
            double m_weight_sum;
            double m_weight_sq_sum;
            Eigen::Vector3d m_mean;
            Eigen::Matrix3d m_covariance_sum;
            Eigen::Matrix3d m_information_matrix;
            Eigen::Vector3d m_normal;
            double m_smallest_variance;
            int m_scan_count;
            CellModel m_model;
            bool m_dirty;
            std::unique_ptr<quadric::QuadricMoments> m_moments;
            std::unique_ptr<quadric::QuadricFit> m_fit;
            std::unique_ptr<TangentFrame> m_tangent;
            static constexpr int kMinPointsForCovariance = 5;
            static CellModelConfig s_config;
    };

}
