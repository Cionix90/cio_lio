#pragma once

#include <Eigen/Core>
#include <Eigen/Dense>
#include <vector>

namespace cio_lio::core {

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
            void add_point(const Eigen::Vector3d& point);
            void get_points(PointList& points) const;
            void get_information(visualizeInformation& info) const;
            void update_information();
            void get_contribution(const Eigen::Vector3d& point, LinearSystem& ls) const;
            double get_distance(const Eigen::Vector3d& point) const;
            static constexpr std::size_t maxPointsPerVoxel = cio_lio::core::kMaxPointsPerVoxel;
        private:
            PointList points_;
            int accumulated_points_;
            Eigen::Vector3d mean_;
            Eigen::Matrix3d covariance_sum_;
            Eigen::Matrix3d covariance_;
            Eigen::Matrix3d information_matrix_;
            bool dirty_{true};
            static constexpr int kMinPointsForCovariance = 5;
    };

}