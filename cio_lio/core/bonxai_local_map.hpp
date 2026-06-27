#pragma once

#include "bonxai/grid_coord.hpp"
#include "cio_lio/core/util.hpp"
#include <Eigen/src/Core/Matrix.h>
#include <bonxai/bonxai.hpp>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <sophus/se3.hpp>

#include <sys/types.h>
#include <vector>
#include <utility>
#include <memory>
#include <list>


namespace cio_lio::core
{   
    using Voxel = Eigen::Vector3i;
    struct covarianceVisualProperty {
        Eigen::Vector3d mean;
        Eigen::Matrix3d covariance;
        int point_num;
    };
    struct localMapConfiguration
    {
        double voxel_size;
        double clipping_distance;
        unsigned int max_points_per_voxel;
    };
    class covarianceInformation
    {
        public:
            covarianceInformation();
            covarianceInformation(const Eigen::Vector3d& init_point, const unsigned int max_points_per_voxel);
            void add_point(const Eigen::Vector3d& point);
            void get_point_list(std::vector<Eigen::Vector3d>& points) const;
            void get_covariance_information(Eigen::Vector3d& mean, Eigen::Matrix3d& covariance, int& num_point) const;
            void update_information_matrix();
            void get_information_matrix(Eigen::Matrix3d& matrix_information) const;
        private:
            std::vector<Eigen::Vector3d> points;
            int accumulated_points;
            Eigen::Vector3d mean;
            Eigen::Matrix3d covariance_sum;
            Eigen::Matrix3d covariance;
            Eigen::Matrix3d information_matrix;
            bool dirty_{true};
            static constexpr int kMinPointsForCovariance = 5;
    };

    class BonxaiLocalMap
    {
        public:
            explicit BonxaiLocalMap(const localMapConfiguration& config);
            
            void clear();
            bool empty() const;
            void update(const std::vector<Eigen::Vector3d>& points, const Sophus::SE3d& pose);
            void remove_points_far_from_location(const Eigen::Vector3d& origin);
            void pointcloud(std::vector<Eigen::Vector3d>& points) const;
            void covariance_information(std::vector<covarianceVisualProperty>& covs_info) const;
            std::tuple<Eigen::Vector3d, Eigen::Matrix3d, double> get_closest_neighbor(const Eigen::Vector3d& query) const;
            void release_unused_memory();
        private:
            void add_points( const std::vector<Eigen::Vector3d>& points);
            void update_cells();
            double clipping_distance_;
            unsigned int max_points_per_voxel_;
            std::unique_ptr<Bonxai::VoxelGrid<covarianceInformation>> voxelgrid_;
            std::list<Bonxai::CoordT> cells_to_update_;
            static constexpr int kUpdateEveryNPoints = 8;
    };
}