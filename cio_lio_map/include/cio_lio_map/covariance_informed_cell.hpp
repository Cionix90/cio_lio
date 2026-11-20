#pragma once

#include "cio_lio_map/alignment_sector.hpp"
#include "cio_lio_map/cell_model_config.hpp"
#include <Eigen/Core>
#include <Eigen/Dense>
#include <sophus/se3.hpp>
#include <array>
#include <span>
#include <tuple>
#include <vector>

namespace cio_lio::map {

    inline constexpr size_t kMaxPointsPerVoxel = 20;
    using Matrix3_6d = Eigen::Matrix<double, 3, 6>;
    using Matrix6d = Eigen::Matrix<double, 6, 6>;
    using Vector6d = Eigen::Matrix<double, 6, 1>;
    using LinearSystem = std::tuple<Matrix6d, Vector6d, double>;
    using visualizeInformation = std::tuple<Eigen::Vector3d, Eigen::Matrix3d, int>;
    using PointList = std::vector<Eigen::Vector3d>;

    // Thinnest direction of a cell's points: smallest eigenvalue of covariance() (clamped at 0) and its
    // eigenvector, the normal of a plane (pose covariance, TASK.md Task 65).
    struct CellNormal
    {
        double lambda0{0.0};
        Eigen::Vector3d normal{Eigen::Vector3d::UnitZ()};
    };

    // Map A cell: weighted mean and scatter of the points it received, and a plane or gaussian model of them
    // (CellModelConfig). Points arrive one scan's group at a time.
    class CovarianceInformedCell
    {
        public:
            CovarianceInformedCell();

            // Process-wide model configuration, set once by LIO's constructor.
            static void setModelConfig(const CellModelConfig& config);
            static const CellModelConfig& modelConfig();

            // One scan's worth of points falling in this cell: each weighs min(1, 1/n) when map_scan_weight is
            // on, and the model is re-selected once at the end.
            void addScanGroup(std::span<const Eigen::Vector3d> points);
            // addScanGroup() without the model re-selection: the map runs the statistics of every cell first
            // and update_information() afterwards, so the two costs can be measured apart.
            void addScanGroupStatistics(std::span<const Eigen::Vector3d> points);
            // Task 81: as above, and every point also brings the uncertainty of its scan's alignment propagated to
            // it, sector.at(point) (summed exactly from the group's mean and scatter, AlignmentSector::
            // meanOverPoints()). The cell keeps the weighted mean of its points' sectors (alignmentSector()), not
            // divided by their number: the points of a scan, and consecutive scans, share their alignment error.
            // It adds to the cell's spread in the information (nT S n for a plane, S for a gaussian); the model
            // selection and covariance() do not see it.
            void addScanGroupStatistics(std::span<const Eigen::Vector3d> points, const AlignmentSector& sector);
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
            const Eigen::Vector3d& mean() const { return m_mean; }
            Eigen::Matrix3d covariance() const;
            // Task 81: weighted mean of the alignment sectors of the cell's points (world frame); zero when none
            // brought one.
            Eigen::Matrix3d alignmentSector() const;
            // ICP information Omega of the cell (world frame), floor included.
            const Eigen::Matrix3d& information() const { return m_information_matrix; }
            // ICP robust weight of a world-frame residual pose * point - mean (1 without the robust kernel).
            double icpWeight(const Eigen::Vector3d& residual) const;
            // Smallest eigenvalue and eigenvector of covariance(). Planes read them from their information matrix;
            // gaussians decompose covariance() on every call (the Sylvester shortcut of the model selection skips
            // the decomposition for them, and the cell keeps no normal).
            CellNormal thinnestDirection() const;

            static constexpr std::size_t maxPointsPerVoxel = cio_lio::map::kMaxPointsPerVoxel;
        private:
            void addGroupStatistics(std::span<const Eigen::Vector3d> points, double weight,
                                    const AlignmentSector* sector);
            void accumulateScanGroup(std::span<const Eigen::Vector3d> points, const AlignmentSector* sector);
            void updateInformationModel();
            bool hasAlignmentSector() const;
            static double robustWeight(double squared_mahalanobis);

            int m_accumulated_points;
            // Task 81: weighted sum of the points' alignment sectors, upper triangle xx xy xz yy yz zz [m^2]. Single
            // precision: a variance needs no more, and the cell grows by 24 bytes instead of 48.
            std::array<float, 6> m_sector_sum;
            double m_weight_sum;
            double m_weight_sq_sum;
            Eigen::Vector3d m_mean;
            Eigen::Matrix3d m_covariance_sum;
            Eigen::Matrix3d m_information_matrix;
            int m_scan_count;
            CellModel m_model;
            bool m_dirty;
            static CellModelConfig s_config;
    };

}
