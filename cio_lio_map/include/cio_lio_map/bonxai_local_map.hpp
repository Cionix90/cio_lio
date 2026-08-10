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
#include <array>
#include <cstdint>
#include <vector>
#include <utility>
#include <memory>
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
            /** Task 37: caches the last-visited tree nodes (Bonxai's own ConstAccessor, see
             *  bonxai.hpp) to skip a full hash-map traversal when consecutive queries land in the
             *  same or a nearby node. Exposed so a caller doing many queries in a row (e.g. one TBB
             *  range's worth of ICP correspondence-search points) can create exactly one and reuse
             *  it, instead of paying a cold-cache traversal on every single query -- see
             *  get_closest_neighbor()'s two overloads below. */
            using ConstAccessor = typename Bonxai::VoxelGrid<CellType>::ConstAccessor;

            explicit BonxaiLocalMap(const localMapConfiguration& config);

            void clear();
            bool empty() const;
            void update(const std::vector<Eigen::Vector3d>& points, const Sophus::SE3d& pose);
            void remove_points_far_from_location(const Eigen::Vector3d& origin);
            void pointcloud(std::vector<Eigen::Vector3d>& points) const;
            void covariance_information(std::vector<visualizeInformation>& covs_info) const;

            /** Task 37: caller-provided-accessor overload -- the one to use for repeated queries (e.g. a
             *  TBB range's worth of ICP correspondence-search points). Create one ConstAccessor per range
             *  (via create_const_accessor()) and pass it to every query in that range: never share one
             *  accessor across threads/ranges (its cache state is not thread-safe to share), but reusing
             *  it across many sequential queries from the *same* range is exactly what its cache is for. */
            bool get_closest_neighbor(ConstAccessor& accessor, const Eigen::Vector3d& query, LinearSystem& ls,
                                       double& closest_distance) const;

            /** Single-query convenience overload: creates one throwaway accessor internally. Fine for
             *  occasional/isolated queries (tests, one-off lookups); prefer the accessor-taking overload
             *  above for any loop over multiple queries. */
            bool get_closest_neighbor(const Eigen::Vector3d& query, LinearSystem& ls, double& closest_distance) const;

            /** Creates a new ConstAccessor for repeated queries -- see get_closest_neighbor()'s accessor
             *  overload. Cheap to create; the cost this avoids is repeated *cold* tree traversals, not the
             *  accessor object itself. */
            ConstAccessor create_const_accessor() const;

            void release_unused_memory();
        private:
            void add_points( const std::vector<Eigen::Vector3d>& points);
            void update_cells();
            double clipping_distance_;
            bool single_cell_search_;
            std::unique_ptr<Bonxai::VoxelGrid<CellType>> voxelgrid_;
            static constexpr int kUpdateEveryNPoints = 8;
            /** Task 38: fixed-size buffer instead of a std::list -- avoids one heap alloc/dealloc per
             *  point in add_points()'s insertion loop. Never holds more than kUpdateEveryNPoints
             *  entries at a time (flushed via update_information() and reset every kUpdateEveryNPoints
             *  points, see add_points()), so a fixed array needs no growth logic. */
            std::array<Bonxai::CoordT, kUpdateEveryNPoints> cells_to_update_{};
            size_t cells_to_update_count_ = 0;
            unsigned int updates_since_last_release_ = 0;
            static constexpr unsigned int kReleaseMemoryEveryNUpdates = 50;
    };
}