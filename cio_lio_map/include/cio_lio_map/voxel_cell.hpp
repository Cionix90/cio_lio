#pragma once
#include <concepts>
#include <span>
#include <vector>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <sophus/se3.hpp>

namespace cio_lio::map {

    using Matrix3_6d = Eigen::Matrix<double, 3, 6>;
    using Matrix6d = Eigen::Matrix<double, 6, 6>;
    using Vector6d = Eigen::Matrix<double, 6, 1>;
    using LinearSystem = std::tuple<Matrix6d, Vector6d, double>;
    using visualizeInformation = std::tuple<Eigen::Vector3d, Eigen::Matrix3d, int>;
    using PointList = std::vector<Eigen::Vector3d>;

    template <typename T>
    concept VoxelCellType = std::default_initializable<T> &&
        requires(T a, const T b, const Eigen::Vector3d point, const Eigen::Matrix3d covariance_sum,
                                     int count, LinearSystem& ls, visualizeInformation& info, PointList& points,
                                     const Sophus::SE3d pose) {

        { T::maxPointsPerVoxel } -> std::convertible_to<std::size_t>;
        { a.add_point(point) } -> std::same_as<void>;
        { a.merge_aggregate(point, covariance_sum, count) } -> std::same_as<void>;
        { a.update_information() } -> std::same_as<void>;

        { a.get_distance(point) } -> std::same_as<double>;
        { b.get_distance(point) } -> std::same_as<double>;
        // Follow-up investigation (2026-08-23, user-requested): get_contribution() takes the point in
        // the CELL-QUERIER's LOCAL (sensor/body) frame plus the current pose, not a pre-transformed
        // world-frame point -- lets the cell build a RIGHT (body-frame) perturbation Jacobian
        // (J = [R, -R*hat(point_local)], see CovarianceInformedCell::get_contribution()'s doc comment)
        // instead of the old LEFT (world-frame) one, matching the same numerical-conditioning fix
        // already validated in WindowedOptimizer's accumulate_residual_term() (root-caused there: a
        // world-frame rotation Jacobian's conditioning degrades quadratically with distance from the
        // odom-frame origin). The cell still computes its own residual (pose * point_local - mean_)
        // internally, so it stays the sole owner of its target/information -- only the Jacobian's
        // input point changed frame.
        { a.get_contribution(point, pose, ls ) } -> std::same_as<void>;
        { b.get_contribution(point, pose, ls ) } -> std::same_as<void>;
        { a.get_points(points) } -> std::same_as<void>;
        { b.get_points(points) } -> std::same_as<void>;
        { a.get_information(info)} -> std::same_as<void>;
        { b.get_information(info)} -> std::same_as<void>;
        { a.addScanGroup(std::span<const Eigen::Vector3d>{}) } -> std::same_as<void>;
        // addScanGroup() split in two: statistics only; update_information() then re-selects the model.
        { a.addScanGroupStatistics(std::span<const Eigen::Vector3d>{}) } -> std::same_as<void>;
        // Inactive cells (e.g. younger than map_min_scans) are not ICP correspondences.
        { b.isActive() } -> std::same_as<bool>;
    };
}