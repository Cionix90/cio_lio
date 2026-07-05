#include "covariance_informed_cell.hpp"
#include <Eigen/src/Core/Matrix.h>
#include <sophus/so3.hpp>
namespace cio_lio::core  {
    
    CovarianceInformedCell::CovarianceInformedCell():
    accumulated_points_(0),
    mean_(Eigen::Vector3d::Zero()),
    covariance_sum_(Eigen::Matrix3d::Zero()),
    covariance_(Eigen::Matrix3d::Identity()),
    information_matrix_(Eigen::Matrix3d::Identity()),
    dirty_(false)
    {
        points_.reserve(maxPointsPerVoxel);
    };

    CovarianceInformedCell::CovarianceInformedCell(const Eigen::Vector3d& init_point):
    accumulated_points_(1),
    mean_(init_point),
    covariance_sum_(Eigen::Matrix3d::Zero()),
    covariance_(Eigen::Matrix3d::Identity()),
    information_matrix_(Eigen::Matrix3d::Identity())
    {
        points_.reserve(maxPointsPerVoxel);
        points_.push_back(init_point);
    };

    void CovarianceInformedCell::add_point(const Eigen::Vector3d& point)
    {
        accumulated_points_++;
        const Eigen::Vector3d delta = point - mean_;
        mean_ += delta / static_cast<double>(accumulated_points_);
        const Eigen::Vector3d delta2 = point - mean_;
        covariance_sum_ += delta * delta2.transpose();

        if (points_.size() < points_.capacity()) {
            points_.push_back(point);
        }
        dirty_ = true;
    }

    void CovarianceInformedCell::update_information()
    {
        if (!dirty_) {
            return;
        }

        if (accumulated_points_ < kMinPointsForCovariance)
        {
            covariance_ = Eigen::Matrix3d::Identity() * 0.01;
            information_matrix_ = Eigen::Matrix3d::Identity();
            dirty_ = false;
            return;
        }

        covariance_ = covariance_sum_ / (static_cast<double>(accumulated_points_) - 1);
        for (int i = 0; i < 3; ++i) {
            covariance_(i, i) = std::max(covariance_(i, i), 1e-3);
        }
        information_matrix_ = covariance_.inverse();
        dirty_ = false;
    }

    void CovarianceInformedCell::get_points(PointList& points) const
    {
        points = points_;
    }

    void CovarianceInformedCell::get_information(visualizeInformation& info) const
    {
        info = std::make_tuple(mean_, covariance_, accumulated_points_);
    }

    double CovarianceInformedCell::get_distance(const Eigen::Vector3d& point) const
    {
        return  (mean_ - point).norm();
    }

    void CovarianceInformedCell::get_contribution(const Eigen::Vector3d& point, LinearSystem& ls) const
    {
        Matrix3_6d J;
        J.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
        J.block<3, 3>(0, 3) = -1.0 * Sophus::SO3d::hat(point);
        const Eigen::Vector3d residual = point - mean_;
        ls = std::make_tuple(J.transpose() * information_matrix_ * J,      // JTJ
                             J.transpose()  * information_matrix_ * residual, // JTr
                             residual.squaredNorm());    // chi
    }
}