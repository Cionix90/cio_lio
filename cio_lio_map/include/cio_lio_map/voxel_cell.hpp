#pragma once
#include <concepts>
#include <vector>
#include <Eigen/Core>
#include <Eigen/Dense>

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
                                     int count, LinearSystem& ls, visualizeInformation& info, PointList& points) {

        { T::maxPointsPerVoxel } -> std::convertible_to<std::size_t>;
        { a.add_point(point) } -> std::same_as<void>;
        { a.merge_aggregate(point, covariance_sum, count) } -> std::same_as<void>;
        { a.update_information() } -> std::same_as<void>;
        
        { a.get_distance(point) } -> std::same_as<double>;
        { b.get_distance(point) } -> std::same_as<double>;
        { a.get_contribution(point, ls ) } -> std::same_as<void>;
        { b.get_contribution(point, ls ) } -> std::same_as<void>;
        { a.get_points(points) } -> std::same_as<void>;
        { b.get_points(points) } -> std::same_as<void>;
        { a.get_information(info)} -> std::same_as<void>;
        { b.get_information(info)} -> std::same_as<void>;
    };
}