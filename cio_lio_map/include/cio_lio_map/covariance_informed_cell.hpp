#pragma once

#include "cio_lio_map/voxel_gaussian.hpp"
#include <Eigen/Core>
#include <Eigen/Dense>
#include <sophus/se3.hpp>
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
            void add_point(const Eigen::Vector3d& point);
            /** Merges an externally-computed Gaussian aggregate (mean, sum of squared deviations
             *  from that mean, point count) into this cell's own running aggregate, using the
             *  parallel/batched combination formula (matrix generalization of Chan et al. 1979) --
             *  equivalent to having called add_point() for every point that produced the external
             *  aggregate, without revisiting those points individually. A no-op when other_count <= 0. */
            void merge_aggregate(const Eigen::Vector3d& other_mean, const Eigen::Matrix3d& other_covariance_sum,
                                  int other_count);
            /** Task 47: the read-side counterpart of merge_aggregate() -- returns this cell's own
             *  running aggregate (raw covariance_sum, same unnormalized convention as
             *  merge_aggregate()'s inputs and VoxelGaussian in general), so a caller can fold the
             *  persistent map's existing knowledge of a voxel into a fresh fuse()/leave_one_out()
             *  computation without going through the normalized get_information() path. Not part of
             *  the generic VoxelCellType concept (CovarianceInformedCell-specific, matching
             *  BonxaiLocalMap's single current instantiation). */
            VoxelGaussian get_aggregate() const;
            void get_points(PointList& points) const;
            void get_information(visualizeInformation& info) const;
            void update_information();
            /** Follow-up investigation (2026-08-23, user-requested): `point_local` is the query point
             *  in the CALLER's local (sensor/body) frame, BEFORE `pose` is applied -- not a
             *  pre-transformed world-frame point, as this took before. Builds a RIGHT (body-frame)
             *  perturbation Jacobian `J = [R, -R*hat(point_local)]` (R = pose.rotationMatrix()) against
             *  this cell's own mean_/information_matrix_, matching the same fix already validated in
             *  WindowedOptimizer's accumulate_residual_term() -- a LEFT (world-frame) Jacobian's
             *  conditioning degrades quadratically with distance from the odom-frame origin, since it
             *  depends on the unbounded world-frame point rather than the sensor-range-bounded local
             *  one. See get_contribution()'s .cpp implementation for the full derivation. */
            void get_contribution(const Eigen::Vector3d& point_local, const Sophus::SE3d& pose, LinearSystem& ls) const;
            double get_distance(const Eigen::Vector3d& point) const;
            static constexpr std::size_t maxPointsPerVoxel = cio_lio::map::kMaxPointsPerVoxel;
        private:
            Eigen::Matrix3d compute_covariance() const;
            int accumulated_points_;
            Eigen::Vector3d mean_;
            Eigen::Matrix3d covariance_sum_;
            Eigen::Matrix3d information_matrix_;
            bool dirty_{true};
            static constexpr int kMinPointsForCovariance = 5;
    };

}