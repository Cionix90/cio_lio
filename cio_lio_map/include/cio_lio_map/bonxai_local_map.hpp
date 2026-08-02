#pragma once

#include "bonxai/grid_coord.hpp"
#include "cio_lio_map/sorted_voxel_index.hpp"
#include "cio_lio_map/util.hpp"
#include "cio_lio_map/voxel_gaussian_aggregator.hpp"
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
#include <thread>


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
            /** Alternative to update(): takes one VoxelGaussian per occupied scan-voxel, already
             *  computed in the scan's own frame (see VoxelGaussianAggregator::compute()), transforms
             *  each into map frame as a single unit (transform_gaussian()), then merges every
             *  transformed Gaussian into its map cell via CellType::merge_aggregate() instead of
             *  replaying every raw point through add_point(). Same cadence otherwise (removes
             *  far-away cells, periodic memory release) as update().
             *
             *  Approximation caveat: voxel membership is decided in the *scan* frame, before the
             *  rigid transform is applied to the aggregate as a whole. An axis-aligned voxel grid is
             *  only invariant to a translation that's an exact multiple of voxel_size, and never to
             *  rotation -- so under a general pose, points that update() would place in different map
             *  cells (because they land on opposite sides of a map-voxel boundary only after being
             *  individually transformed) stay bundled into the same cell here. This only matches
             *  update() exactly at pose == identity; for the small pose deltas ICP produces between
             *  consecutive scans the discrepancy is small (see the "approximates update()" test in
             *  test_bonxai_local_map.cpp), but it is a deliberate accuracy/performance trade-off, not
             *  a lossless reformulation -- unlike add_points_sorted()/add_gaussians(), which are pure
             *  performance changes with no accuracy difference from their non-sorted counterparts. */
            void update_with_gaussians(const std::vector<VoxelGaussian>& gaussians, const Sophus::SE3d& pose);
            void remove_points_far_from_location(const Eigen::Vector3d& origin);
            void pointcloud(std::vector<Eigen::Vector3d>& points) const;
            void covariance_information(std::vector<visualizeInformation>& covs_info) const;
            bool get_closest_neighbor(const Eigen::Vector3d& query, LinearSystem& ls, double& closest_distance) const;
            void release_unused_memory();
        private:
            void add_points( const std::vector<Eigen::Vector3d>& points);
            /** Task 33: parallel alternative to the per-point insertion loop in add_points().
             *  Reimplemented in terms of the already-parallel, already-tested
             *  VoxelGaussianAggregator::compute() + add_gaussians(): since update() transforms
             *  points into *map frame* before calling this (see update()'s own body), grouping and
             *  Welford-aggregating them here at the map's own voxel_size is mathematically lossless
             *  relative to the legacy per-point incremental add_point() -- unlike
             *  update_with_gaussians()'s scan-frame-then-transform-as-a-unit path, there is no
             *  rotation-approximation caveat on this one, because voxel membership and the map's own
             *  frame are the same frame here. Used instead of the legacy per-point loop when
             *  use_sort_based_map_update_ is set. */
            void add_points_sorted(const std::vector<Eigen::Vector3d>& points);
            /** Sequential (see update_with_gaussians()'s doc comment for why) sort-based batch
             *  insertion of already map-frame-transformed Gaussians: one accessor lookup/insertion
             *  per unique cell touched, merging every Gaussian landing in that cell via
             *  CellType::merge_aggregate(), then exactly one CellType::update_information() per
             *  touched cell. */
            void add_gaussians(const std::vector<VoxelGaussian>& gaussians);
            void update_cells();
            double clipping_distance_;
            bool single_cell_search_;
            bool use_sort_based_map_update_;
            std::unique_ptr<Bonxai::VoxelGrid<CellType>> voxelgrid_;
            std::list<Bonxai::CoordT> cells_to_update_;
            static constexpr int kUpdateEveryNPoints = 8;
            unsigned int updates_since_last_release_ = 0;
            static constexpr unsigned int kReleaseMemoryEveryNUpdates = 50;
            /** Reused across add_gaussians() calls, grown (never shrunk), to avoid a fresh heap
             *  allocation for the (key, index) working array on every scan. */
            SortedVoxelIndex gaussian_index_;
            /** Task 33: used by add_points_sorted() to build one VoxelGaussian aggregate per touched
             *  map voxel in parallel before the serial add_gaussians() commit. num_threads is only a
             *  scratch-sizing hint (see VoxelGaussianAggregator's own doc comment), not a functional
             *  thread-count cap -- actual parallelism is governed by the process-wide
             *  tbb::global_control LIO's constructor sets up. */
            VoxelGaussianAggregator _map_gaussian_aggregator{static_cast<int>(std::thread::hardware_concurrency())};
    };
}