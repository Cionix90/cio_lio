// Copyright (c) 2026 Jacopo Cioni.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
// on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
// the specific language governing permissions and limitations under the License.

#pragma once
#include <concepts>
#include <cstdint>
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

    // Task 97: cells a correspondence search admits. ACTIVE_OR_YOUNG also takes the cells that are not active yet
    // but have a young model, for the cell types that provide one (an `isYoungUsable() const -> bool` member,
    // optional: without it the two selections are the same).
    enum class CellSelection : std::uint8_t { ACTIVE, ACTIVE_OR_YOUNG };

    // A map cell. Task 93: the cell's model parameters are its own type, T::ModelConfig, held by the map (one per
    // map, so two maps - two LIO instances - in one process can use different ones) and passed to every call that
    // needs them; a cell keeps no global state.
    template <typename T>
    concept VoxelCellType = std::default_initializable<T> && std::default_initializable<typename T::ModelConfig> &&
        requires(T a, const T b, const Eigen::Vector3d point, LinearSystem& ls, visualizeInformation& info,
                 PointList& points, const Sophus::SE3d pose, const typename T::ModelConfig& config) {

        { T::maxPointsPerVoxel } -> std::convertible_to<std::size_t>;
        { a.update_information(config) } -> std::same_as<void>;

        { a.get_distance(point) } -> std::same_as<double>;
        { b.get_distance(point) } -> std::same_as<double>;
        // get_contribution() takes the point in the querier's local (sensor/body) frame plus the current pose, so
        // the cell builds a right (body-frame) perturbation Jacobian J = [R, -R*hat(point_local)]; a world-frame
        // rotation Jacobian's conditioning degrades quadratically with the distance from the odom origin. The cell
        // computes its own residual (pose * point_local - mean) and stays the sole owner of its target and
        // information.
        { a.get_contribution(point, pose, ls, config) } -> std::same_as<void>;
        { b.get_contribution(point, pose, ls, config) } -> std::same_as<void>;
        { a.get_points(points) } -> std::same_as<void>;
        { b.get_points(points) } -> std::same_as<void>;
        { a.get_information(info)} -> std::same_as<void>;
        { b.get_information(info)} -> std::same_as<void>;
        // One scan's points falling in the cell, then the model re-selection.
        { a.addScanGroup(std::span<const Eigen::Vector3d>{}, config) } -> std::same_as<void>;
        // addScanGroup() split in two: statistics only; update_information() then re-selects the model.
        { a.addScanGroupStatistics(std::span<const Eigen::Vector3d>{}) } -> std::same_as<void>;
        // Inactive cells (e.g. younger than map_min_scans) are not ICP correspondences.
        { b.isActive() } -> std::same_as<bool>;
    };
}
