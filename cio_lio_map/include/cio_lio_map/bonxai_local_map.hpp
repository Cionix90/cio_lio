#pragma once

#include "bonxai/grid_coord.hpp"
#include "cio_lio_map/util.hpp"
#include <Eigen/src/Core/Matrix.h>
#include <bonxai/bonxai.hpp>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <sophus/se3.hpp>
#include "cio_lio_map/voxel_cell.hpp"
#include "cio_lio_map/voxel_gaussian.hpp"

#include <sys/types.h>
#include <array>
#include <cstdint>
#include <optional>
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
        // Points sorted by voxel, one CellType::addScanGroup() per cell per scan (cio_lio_step.md §6.1 #1-2).
        bool grouped_update = false;
        // Far-cell removal every k updates (§6.2 #9); 1 = every scan.
        int clip_every = 1;
    };
    // Wall-clock cost of the last BonxaiLocalMap::update(), by phase (TASK.md, Task 58). A handful of clock reads
    // per scan, so it is always collected. On the per-point path (grouped_update off) statistics_ms holds the
    // whole insertion, model updates included, and grouping_ms/cells_ms/model_ms stay 0.
    struct MapUpdateTiming
    {
        double transform_ms = 0.0;   // points to world frame
        double grouping_ms = 0.0;    // voxel keys, radix sort, gather into per-cell runs
        double cells_ms = 0.0;       // lookup or creation of one cell per group
        double statistics_ms = 0.0;  // per-cell mean/covariance (and moments) accumulation
        double model_ms = 0.0;       // per-cell model selection and information matrix
        double clip_ms = 0.0;        // far-cell removal
        double release_ms = 0.0;     // periodic Bonxai memory release
        std::size_t points = 0;
        std::size_t groups = 0;      // cells touched by this update
        // Touched cells by model after the update: [0] inactive, [1] plane, [2] quadric, [3] gaussian
        // (CellModel order; grouped path only).
        std::array<std::size_t, 4> models{};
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
            /** Task 47: fuses an externally-computed Gaussian aggregate (mean, sum of squared
             *  deviations from that mean, point count -- e.g. a whole window scan's per-voxel
             *  statistics, already transformed to world frame) directly into the cell at
             *  world_location's voxel, via CellType::merge_aggregate(), without ever touching the
             *  raw points that produced the aggregate. Creates the cell (default-constructed) if
             *  absent. This is the persistent-map side of the windowed multi-scan registration's
             *  Subtask 4/5 fusion -- add_points() only accepts raw points, this is the equivalent
             *  entry point for pre-aggregated statistics. */
            void merge_voxel_aggregate(const Eigen::Vector3d& world_location, const Eigen::Vector3d& mean,
                                        const Eigen::Matrix3d& covariance_sum, int count);
            /** Task 47: the read-side counterpart of merge_voxel_aggregate() -- returns the raw
             *  aggregate (CellType::get_aggregate()) of the cell at world_location's voxel, or
             *  std::nullopt if that voxel has no cell yet. Lets the windowed multi-scan
             *  registration's fuse() step include the persistent map's own existing knowledge of a
             *  voxel alongside the current window's scan contributions, per Subtask 4's "per ogni
             *  voxel toccato da almeno una scan della finestra e/o già presente nella mappa
             *  persistente" fusion set.
             *
             *  Follow-up investigation (2026-08-23, user-requested): `search_neighbors_if_empty`
             *  (default false, matching pre-existing behavior exactly) -- when true, an empty exact
             *  voxel falls back to the SAME 27-cell (26 neighbors + itself) search
             *  get_closest_neighbor() already uses for the scan-to-map path, returning the CLOSEST
             *  non-empty neighbor's aggregate instead of std::nullopt. Root-caused directly: with a
             *  larger windowed `window_size`, a pose error of even a fraction of a voxel makes the
             *  exact-voxel query land on a coordinate the map has never actually visited, silently
             *  starving the residual of its persistent-map anchor and letting the window drift on
             *  self-referential evidence alone -- the neighbor fallback recovers nearby, still-valid
             *  map evidence in that case. The exact-voxel check always runs FIRST and is skipped
             *  entirely (cheapest, most common case) if it already finds something -- the 27-cell
             *  fallback only runs when that first lookup comes back empty, to keep the added cost
             *  confined to the case it's meant to fix. */
            std::optional<cio_lio::map::VoxelGaussian> get_voxel_aggregate(const Eigen::Vector3d& world_location,
                                                                            bool search_neighbors_if_empty = false) const;
            void remove_points_far_from_location(const Eigen::Vector3d& origin);
            void pointcloud(std::vector<Eigen::Vector3d>& points) const;
            void covariance_information(std::vector<visualizeInformation>& covs_info) const;

            /** Task 37: caller-provided-accessor overload -- the one to use for repeated queries (e.g. a
             *  TBB range's worth of ICP correspondence-search points). Create one ConstAccessor per range
             *  (via create_const_accessor()) and pass it to every query in that range: never share one
             *  accessor across threads/ranges (its cache state is not thread-safe to share), but reusing
             *  it across many sequential queries from the *same* range is exactly what its cache is for.
             *
             *  Follow-up investigation (2026-08-23, user-requested): `point_local` is the query point in
             *  the CALLER's local (sensor/body) frame, BEFORE `pose` is applied -- not a pre-transformed
             *  world-frame point, as this took before. The spatial lookup (which voxel to search) still
             *  uses the world-frame point (`pose * point_local`, computed internally); only the point
             *  handed to CellType::get_contribution() for the Jacobian changed frame, so the cell can
             *  build a RIGHT (body-frame) perturbation Jacobian instead of the old numerically
             *  ill-conditioned LEFT (world-frame) one -- see CovarianceInformedCell::get_contribution()'s
             *  doc comment for the full derivation and root-cause. */
            bool get_closest_neighbor(ConstAccessor& accessor, const Eigen::Vector3d& point_local,
                                       const Sophus::SE3d& pose, LinearSystem& ls, double& closest_distance) const;

            /** Single-query convenience overload: creates one throwaway accessor internally. Fine for
             *  occasional/isolated queries (tests, one-off lookups); prefer the accessor-taking overload
             *  above for any loop over multiple queries. See the accessor-taking overload's doc comment
             *  for `point_local`/`pose`'s meaning. */
            bool get_closest_neighbor(const Eigen::Vector3d& point_local, const Sophus::SE3d& pose, LinearSystem& ls,
                                       double& closest_distance) const;

            /** Creates a new ConstAccessor for repeated queries -- see get_closest_neighbor()'s accessor
             *  overload. Cheap to create; the cost this avoids is repeated *cold* tree traversals, not the
             *  accessor object itself. */
            ConstAccessor create_const_accessor() const;

            void release_unused_memory();

            /** Task 47 perf refactor: the voxel resolution (m) this map's internal
             *  Bonxai::VoxelGrid was constructed with -- the single source of truth callers (e.g.
             *  MultiScanWindow) should derive their own voxel_size from, instead of an
             *  independently-passed value that could silently drift out of sync with this map's
             *  actual grid. */
            double voxel_size() const { return voxelgrid_->voxelSize(); }

            /** Phase timing of the last update() (Task 58). */
            const MapUpdateTiming& lastUpdateTiming() const { return m_last_timing; }
            /** Cells currently in the map. */
            std::size_t cellCount() const { return voxelgrid_->activeCellsCount(); }
        private:
            void add_points( const std::vector<Eigen::Vector3d>& points);
            void addPointsGrouped(const std::vector<Eigen::Vector3d>& points);
            void update_cells();
            double clipping_distance_;
            bool single_cell_search_;
            bool m_grouped_update;
            int m_clip_every;
            int m_updates_since_clip{0};
            MapUpdateTiming m_last_timing;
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