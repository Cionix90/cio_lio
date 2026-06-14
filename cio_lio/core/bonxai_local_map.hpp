#pragma once

#include <bonxai/bonxai.hpp>
#include <Eigen/Core>
#include <sophus/se3.hpp>

#include <vector>
#include <utility>
#include <memory>
namespace cio_lio::core
{   
    struct localMapConfiguration
    {
        double voxel_size;
        double clipping_distance;
        unsigned int max_points_per_voxel;
    };
    class  covarianceInformation
    {
        public:
            covarianceInformation();
            covarianceInformation(const Eigen::Vector3d& init_point, const unsigned int max_points_per_voxel);
            void add_point(const Eigen::Vector3d& point);
            void get_point_list(std::vector<Eigen::Vector3d>& points) const;
            void get_covariance_information(Eigen::Vector3d& mean, Eigen::Matrix3d& covariance) const;
        private:
            std::vector<Eigen::Vector3d> points;
            int accumulated_points;
            Eigen::Vector3d mean;
            Eigen::Matrix3d covariance; 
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
            void covariance_information(std::vector<std::pair<Eigen::Vector3d, Eigen::Matrix3d>>& covs_info) const;
            std::pair<Eigen::Vector3d, double> get_closest_neighbor(const Eigen::Vector3d& query) const;
            void release_unused_memory();
        private:
            void add_points( const std::vector<Eigen::Vector3d>& points);
            double clipping_distance_;
            unsigned int max_points_per_voxel_;
            std::unique_ptr<Bonxai::VoxelGrid<covarianceInformation>> voxelgrid_;
    };
}