#pragma once

#include "bonxai/grid_coord.hpp"
#include "cio_lio_map/util.hpp"
#include <Eigen/src/Core/Matrix.h>
#include <bonxai/bonxai.hpp>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <sophus/se3.hpp>
#include "cio_lio_map/voxel_cell.hpp"

#include <sys/types.h>
#include <cstdint>
#include <vector>
#include <utility>
#include <memory>
#include <list>


namespace cio_lio::map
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
        bool single_cell_search = true;
        /** Sort-based batched map insertion: packs a 63-bit key per point at the map's own
         *  voxel_size, sorts, then inserts one Bonxai accessor lookup per unique cell instead of
         *  one per point. See BonxaiLocalMap::add_points_sorted(). Default off, preserves the
         *  existing per-point insertion order/behavior. */
        bool use_sort_based_map_update = false;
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

    template <VoxelCellType CellType>
    class BonxaiLocalMap
    {
        public:
            explicit BonxaiLocalMap(const localMapConfiguration& config);
            
            void clear();
            bool empty() const;
            void update(const std::vector<Eigen::Vector3d>& points, const Sophus::SE3d& pose);
            void remove_points_far_from_location(const Eigen::Vector3d& origin);
            void pointcloud(std::vector<Eigen::Vector3d>& points) const;
            void covariance_information(std::vector<visualizeInformation>& covs_info) const;
            bool get_closest_neighbor(const Eigen::Vector3d& query, LinearSystem& ls, double& closest_distance) const;
            void release_unused_memory();
        private:
            void add_points( const std::vector<Eigen::Vector3d>& points);
            /** Sort-based alternative to the per-point insertion loop in add_points(): packs a
             *  63-bit key per point at the map's voxel_size, sorts (key, index) pairs, then does
             *  exactly one Bonxai accessor lookup/insertion per unique cell touched in this batch,
             *  calling CellType::add_point() for every point in that cell's contiguous run and
             *  CellType::update_information() exactly once per touched cell. Used instead of the
             *  legacy per-point loop when use_sort_based_map_update_ is set. */
            void add_points_sorted(const std::vector<Eigen::Vector3d>& points);
            void update_cells();
            double clipping_distance_;
            bool single_cell_search_;
            bool use_sort_based_map_update_;
            std::unique_ptr<Bonxai::VoxelGrid<CellType>> voxelgrid_;
            std::list<Bonxai::CoordT> cells_to_update_;
            static constexpr int kUpdateEveryNPoints = 8;
            unsigned int updates_since_last_release_ = 0;
            static constexpr unsigned int kReleaseMemoryEveryNUpdates = 50;
            /** Reused across add_points_sorted() calls, grown (never shrunk), to avoid a fresh heap
             *  allocation for the (key, index) working array on every scan. */
            std::vector<std::pair<uint64_t, uint32_t>> map_key_index_scratch_;
            static constexpr size_t kMapSortSerialFallbackThreshold = 1024;
    };
}