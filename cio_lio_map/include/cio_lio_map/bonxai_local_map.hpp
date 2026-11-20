#pragma once

#include "bonxai/grid_coord.hpp"
#include "cio_lio_map/util.hpp"
#include <Eigen/src/Core/Matrix.h>
#include <bonxai/bonxai.hpp>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <sophus/se3.hpp>
#include "cio_lio_map/alignment_sector.hpp"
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
    struct localMapConfiguration
    {
        double voxel_size;
        double clipping_distance;
        bool single_cell_search = true;
        // Far-cell removal every k updates (§6.2 #9); 1 = every scan.
        int clip_every = 1;
    };
    // Wall-clock cost of the last BonxaiLocalMap::update(), by phase (TASK.md, Task 58). A handful of clock reads
    // per scan, so it is always collected.
    struct MapUpdateTiming
    {
        double transform_ms = 0.0;   // points to world frame
        double grouping_ms = 0.0;    // voxel keys, radix sort, gather into per-cell runs
        double cells_ms = 0.0;       // lookup or creation of one cell per group
        double statistics_ms = 0.0;  // per-cell mean/covariance accumulation
        double model_ms = 0.0;       // per-cell model selection and information matrix
        double clip_ms = 0.0;        // far-cell removal
        double release_ms = 0.0;     // periodic Bonxai memory release
        std::size_t points = 0;
        std::size_t groups = 0;      // cells touched by this update
        std::size_t created = 0;     // of which new: how much the update expanded the map (Task 78)
        // Touched cells by model after the update: [0] inactive, [1] plane, [2] gaussian (CellModel order).
        std::array<std::size_t, 3> models{};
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
            /** Adds a scan (points in the sensor frame, pose to the map frame): the points are grouped by voxel
             *  and each touched cell receives its group with one CellType::addScanGroup(). */
            void update(const std::vector<Eigen::Vector3d>& points, const Sophus::SE3d& pose);
            /** Task 81: update() whose touched cells also receive the uncertainty of the scan's alignment, the pose
             *  and its covariance pose_covariance (body frame, [rho; phi]), as an AlignmentSector -- when CellType
             *  takes one (addScanGroupStatistics(points, sector)); otherwise the same as update(). */
            void update(const std::vector<Eigen::Vector3d>& points, const Sophus::SE3d& pose,
                        const Matrix6d& pose_covariance);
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
             *  doc comment for the full derivation and root-cause.
             *  Task 73: a non-null `cell` receives the cell found (nullptr if none), so that the pose covariance can
             *  reuse the ICP's associations; the search and the system are the same either way. */
            bool get_closest_neighbor(ConstAccessor& accessor, const Eigen::Vector3d& point_local,
                                       const Sophus::SE3d& pose, LinearSystem& ls, double& closest_distance,
                                       const CellType** cell = nullptr) const;

            /** The cell the ICP associates with a world-frame point: the active cell of its voxel, or the active
             *  cell with the nearest mean among the 27 neighbours without single_cell_search; nullptr if none.
             *  closest_distance is the distance from that mean (max double if none). get_closest_neighbor()
             *  is this plus the cell's contribution; the pose covariance (TASK.md Task 65) uses the cell itself. */
            const CellType* get_closest_cell(ConstAccessor& accessor, const Eigen::Vector3d& query,
                                             double& closest_distance) const;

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

            /** The voxel resolution (m) this map's internal Bonxai::VoxelGrid was constructed with. */
            double voxel_size() const { return voxelgrid_->voxelSize(); }

            /** Phase timing of the last update() (Task 58). */
            const MapUpdateTiming& lastUpdateTiming() const { return m_last_timing; }
            /** Cells currently in the map. */
            std::size_t cellCount() const { return voxelgrid_->activeCellsCount(); }
        private:
            void updateWith(const std::vector<Eigen::Vector3d>& points, const Sophus::SE3d& pose,
                            const AlignmentSector* sector);
            void addPointsGrouped(const std::vector<Eigen::Vector3d>& points, const AlignmentSector* sector);
            double clipping_distance_;
            bool single_cell_search_;
            int m_clip_every;
            int m_updates_since_clip{0};
            MapUpdateTiming m_last_timing;
            std::unique_ptr<Bonxai::VoxelGrid<CellType>> voxelgrid_;
            unsigned int updates_since_last_release_ = 0;
            static constexpr unsigned int kReleaseMemoryEveryNUpdates = 50;
    };
}