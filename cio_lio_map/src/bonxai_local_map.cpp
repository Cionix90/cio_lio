#include "cio_lio_map/bonxai_local_map.hpp"
#include "bonxai/bonxai.hpp"
#include "bonxai/grid_coord.hpp"
#include <Eigen/src/Core/Matrix.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <utility>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <limits>
#include "cio_lio_map/covariance_informed_cell.hpp"
#include "cio_lio_map/voxel_grouping.hpp"
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

namespace {
// Task 33: same serial-fallback convention used elsewhere in this codebase -- avoids tbb::parallel_for
// overhead on the small batches a single scan often produces.
constexpr size_t kTransformParallelThreshold = 1024;
constexpr size_t kGroupGrainSize = 16;
constexpr size_t kPointGrainSize = 4096;
using Clock = std::chrono::steady_clock;

double elapsedMs(const Clock::time_point& start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

} // namespace

namespace {


inline const std::array<Bonxai::CoordT, 27>& voxel_shifts() noexcept {
  // Task 38: materialized once (thread-safe "magic static" init) instead of rebuilding this 27-entry
  // table on every call -- this runs once per ICP query point on the default (single_cell_search=false)
  // correspondence-search path.
  static const std::array<Bonxai::CoordT, 27> shifts = {
      Bonxai::CoordT(-1,-1,-1), Bonxai::CoordT(-1, -1, 0), Bonxai::CoordT(-1, -1, 1), //
      Bonxai::CoordT(-1, 0, -1),  Bonxai::CoordT(-1, 0, 0),  Bonxai::CoordT(-1, 0, 1),  //
      Bonxai::CoordT(-1, 1, -1),  Bonxai::CoordT(-1, 1, 0),  Bonxai::CoordT(-1, 1, 1),  //
      Bonxai::CoordT(0,-1,-1),  Bonxai::CoordT(0, -1, 0),  Bonxai::CoordT(0, -1, 1),  //
      Bonxai::CoordT(0, 0, -1),   Bonxai::CoordT(0, 0, 0),   Bonxai::CoordT(0, 0, 1),   //
      Bonxai::CoordT(0, 1, -1),   Bonxai::CoordT(0, 1, 0),   Bonxai::CoordT(0, 1, 1),   //
      Bonxai::CoordT(1, -1, -1),  Bonxai::CoordT(1, -1, 0),  Bonxai::CoordT(1, -1, 1),  //
      Bonxai::CoordT(1, 0, -1),   Bonxai::CoordT(1, 0, 0),   Bonxai::CoordT(1, 0, 1),   //
      Bonxai::CoordT(1, 1, -1),   Bonxai::CoordT(1, 1, 0),   Bonxai::CoordT(1, 1, 1)};
  return shifts;
}
}
namespace cio_lio::map
{
    template <VoxelCellType CellType>
    BonxaiLocalMap<CellType>::BonxaiLocalMap(const localMapConfiguration& config):
    clipping_distance_(config.clipping_distance),
    single_cell_search_(config.single_cell_search),
    m_clip_every{std::max(1, config.clip_every)},
    voxelgrid_(std::make_unique<Bonxai::VoxelGrid<CellType>>(config.voxel_size))
    {}

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::addPointsGrouped(const std::vector<Eigen::Vector3d>& points,
                                                    const AlignmentSector* sector)
    {
        const std::size_t count = points.size();
        if (count == 0) {
            return;
        }
        auto phase_start = Clock::now();
        std::vector<Eigen::Vector3i> coords(count);
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, count, kPointGrainSize),
                          [&](const tbb::blocked_range<std::size_t>& range) {
                              for (std::size_t i = range.begin(); i < range.end(); ++i) {
                                  const Bonxai::CoordT coord = voxelgrid_->posToCoord(points[i]);
                                  coords[i] = Eigen::Vector3i(coord.x, coord.y, coord.z);
                              }
                          });
        const VoxelGroups groups = groupByVoxel(coords);
        const std::vector<std::uint32_t>& order = groups.order;
        const std::vector<std::size_t>& group_starts = groups.group_starts;
        std::vector<Eigen::Vector3d> sorted_points(count);
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, count, kPointGrainSize),
                          [&](const tbb::blocked_range<std::size_t>& range) {
                              for (std::size_t k = range.begin(); k < range.end(); ++k) {
                                  sorted_points[k] = points[order[k]];
                              }
                          });
        const std::size_t num_groups = group_starts.size() - 1;
        m_last_timing.grouping_ms = elapsedMs(phase_start);
        m_last_timing.groups = num_groups;

        // Cell creation mutates the tree, so it stays serial; leaf storage never moves afterwards,
        // which keeps the collected pointers valid for the parallel per-cell updates below.
        phase_start = Clock::now();
        std::vector<CellType*> cells(num_groups, nullptr);
        typename Bonxai::VoxelGrid<CellType>::Accessor accessor = voxelgrid_->createAccessor();
        for (std::size_t g = 0; g < num_groups; ++g) {
            const Eigen::Vector3i& voxel = coords[order[group_starts[g]]];
            const Bonxai::CoordT coord{voxel.x(), voxel.y(), voxel.z()};
            CellType* cell = accessor.value(coord);
            if (cell == nullptr) {
                accessor.setValue(coord, CellType());
                cell = accessor.value(coord);
                ++m_last_timing.created;
            }
            cells[g] = cell;
        }
        m_last_timing.cells_ms = elapsedMs(phase_start);
        // Statistics of every cell, then every model: per cell the same operations in the same order as
        // addScanGroup(), split so that the two costs can be timed apart (Task 58).
        phase_start = Clock::now();
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, num_groups, kGroupGrainSize),
                          [&](const tbb::blocked_range<std::size_t>& range) {
                              for (std::size_t g = range.begin(); g < range.end(); ++g) {
                                  const std::span<const Eigen::Vector3d> group(
                                      sorted_points.data() + group_starts[g], group_starts[g + 1] - group_starts[g]);
                                  if constexpr (requires(CellType& cell, const AlignmentSector& s) {
                                                    cell.addScanGroupStatistics(std::span<const Eigen::Vector3d>{}, s);
                                                }) {
                                      if (sector != nullptr) {
                                          cells[g]->addScanGroupStatistics(group, *sector);
                                          continue;
                                      }
                                  }
                                  cells[g]->addScanGroupStatistics(group);
                              }
                          });
        m_last_timing.statistics_ms = elapsedMs(phase_start);
        phase_start = Clock::now();
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, num_groups, kGroupGrainSize),
                          [&](const tbb::blocked_range<std::size_t>& range) {
                              for (std::size_t g = range.begin(); g < range.end(); ++g) {
                                  cells[g]->update_information();
                              }
                          });
        m_last_timing.model_ms = elapsedMs(phase_start);
        if constexpr (requires(const CellType& cell) { cell.model(); }) {
            for (const CellType* cell : cells) {
                const auto model = static_cast<std::size_t>(cell->model());
                if (model < m_last_timing.models.size()) {
                    ++m_last_timing.models[model];
                }
            }
        }
    }
    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::clear()
    {
        voxelgrid_->clear(Bonxai::ClearOption::CLEAR_MEMORY);
    }

    template <VoxelCellType CellType>
    bool BonxaiLocalMap<CellType>::empty() const
    {
        return voxelgrid_->activeCellsCount() == 0;
    }

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::update(const std::vector<Eigen::Vector3d>& points, const Sophus::SE3d& pose)
    {
        updateWith(points, pose, nullptr);
    }

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::update(const std::vector<Eigen::Vector3d>& points, const Sophus::SE3d& pose,
                                          const Matrix6d& pose_covariance)
    {
        const AlignmentSector sector{pose.rotationMatrix(), pose.translation(), pose_covariance};
        updateWith(points, pose, &sector);
    }

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::updateWith(const std::vector<Eigen::Vector3d>& points, const Sophus::SE3d& pose,
                                              const AlignmentSector* sector)
    {
        m_last_timing = MapUpdateTiming{};
        m_last_timing.points = points.size();
        auto phase_start = Clock::now();
        // Task 33: pure per-point transform, no shared state -- embarrassingly parallel.
        std::vector<Eigen::Vector3d> transformed_points(points.size());
        if (points.size() >= kTransformParallelThreshold) {
            tbb::parallel_for(tbb::blocked_range<size_t>(0, points.size(), 32), [&](const tbb::blocked_range<size_t>& r) {
                for (size_t i = r.begin(); i < r.end(); ++i) {
                    transformed_points[i] = pose * points[i];
                }
            });
        } else {
            for (size_t i = 0; i < points.size(); ++i) {
                transformed_points[i] = pose * points[i];
            }
        }
        m_last_timing.transform_ms = elapsedMs(phase_start);
        addPointsGrouped(transformed_points, sector);
        if (++m_updates_since_clip >= m_clip_every) {
            phase_start = Clock::now();
            remove_points_far_from_location(pose.translation());
            m_last_timing.clip_ms = elapsedMs(phase_start);
            m_updates_since_clip = 0;
        }
        if (++updates_since_last_release_ >= kReleaseMemoryEveryNUpdates) {
            phase_start = Clock::now();
            release_unused_memory();
            m_last_timing.release_ms = elapsedMs(phase_start);
            updates_since_last_release_ = 0;
        }
    }

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::pointcloud(std::vector<Eigen::Vector3d>& points) const
    {
        points.clear();
        // Each cell currently synthesizes a single representative point (its
        // mean) rather than returning stored raw points, see get_points().
        points.reserve(voxelgrid_->activeCellsCount());
        typename Bonxai::VoxelGrid<CellType>::ConstAccessor accessor = voxelgrid_->createConstAccessor();
        voxelgrid_->forEachCell([&points,&accessor](const CellType& cov_info, const Bonxai::CoordT& )
        {
            PointList cell_points;
            cov_info.get_points(cell_points);
            for(const Eigen::Vector3d& point : cell_points)
            {
                points.push_back(point);
            }
        });
        points.shrink_to_fit();
    }

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::covariance_information(std::vector<visualizeInformation>& covs_info) const
    {
        covs_info.clear();
        covs_info.reserve(voxelgrid_->activeCellsCount());
        voxelgrid_->forEachCell([&covs_info](const CellType& cov_info, const Bonxai::CoordT& )
        {
            visualizeInformation visual_info;
            cov_info.get_information(visual_info);
            covs_info.push_back(visual_info);
        });
    }

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::release_unused_memory()
    {
        voxelgrid_->releaseUnusedMemory();
    }

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::remove_points_far_from_location(const Eigen::Vector3d& origin)
    {
        // Distance from the mean only, no covariance recomputation (cio_lio_step.md §6.1 #3). A cell's mean lies in
        // its voxel, so no cell of a block whose farthest corner is within the clipping distance can go: those blocks
        // (16 m root blocks and 4 m leaf blocks at 0.5 m voxels) are skipped without visiting their cells (Task 58).
        // The margin of one voxel diagonal keeps this exact even for a mean slightly outside its voxel.
        const double resolution = voxelgrid_->voxelSize();
        const double keep_radius = clipping_distance_ - std::sqrt(3.0) * resolution;
        const double keep_radius_sq = keep_radius > 0.0 ? keep_radius * keep_radius : -1.0;
        const auto block_within = [&](const Bonxai::CoordT& block_origin, int span) {
            double farthest_sq = 0.0;
            const std::array<int32_t, 3> low{block_origin.x, block_origin.y, block_origin.z};
            for (int axis = 0; axis < 3; ++axis) {
                const double near_edge = low[axis] * resolution - origin[axis];
                const double far_edge = (low[axis] + span) * resolution - origin[axis];
                const double farthest = std::max(std::abs(near_edge), std::abs(far_edge));
                farthest_sq += farthest * farthest;
            }
            return farthest_sq <= keep_radius_sq;
        };
        const int leaf_bits = static_cast<int>(voxelgrid_->leafBits());
        const int inner_bits = static_cast<int>(voxelgrid_->innetBits());
        const int32_t leaf_mask = (1 << leaf_bits) - 1;
        const int32_t inner_mask = (1 << inner_bits) - 1;
        std::vector<Bonxai::CoordT> far_cells;
        const auto& root_map = std::as_const(*voxelgrid_).rootMap();
        for (const auto& [root_origin, inner_grid] : root_map) {
            if (block_within(root_origin, 1 << (leaf_bits + inner_bits))) {
                continue;
            }
            for (auto inner_it = inner_grid.mask().beginOn(); inner_it; ++inner_it) {
                const int32_t inner_index = *inner_it;
                const Bonxai::CoordT leaf_origin{
                    root_origin.x | ((inner_index & inner_mask) << leaf_bits),
                    root_origin.y | (((inner_index >> inner_bits) & inner_mask) << leaf_bits),
                    root_origin.z | (((inner_index >> (2 * inner_bits)) & inner_mask) << leaf_bits)};
                if (block_within(leaf_origin, 1 << leaf_bits)) {
                    continue;
                }
                const auto& leaf_grid = inner_grid.cell(inner_index);
                for (auto leaf_it = leaf_grid->mask().beginOn(); leaf_it; ++leaf_it) {
                    const int32_t leaf_index = *leaf_it;
                    if (leaf_grid->cell(leaf_index).get_distance(origin) > clipping_distance_) {
                        far_cells.push_back({leaf_origin.x | (leaf_index & leaf_mask),
                                             leaf_origin.y | ((leaf_index >> leaf_bits) & leaf_mask),
                                             leaf_origin.z | ((leaf_index >> (2 * leaf_bits)) & leaf_mask)});
                    }
                }
            }
        }
        // setCellOff keeps the content, which addPointsGrouped() overwrites with a fresh cell if the voxel is reused.
        typename Bonxai::VoxelGrid<CellType>::Accessor accessor = voxelgrid_->createAccessor();
        for (const Bonxai::CoordT& coord : far_cells) {
            accessor.setCellOff(coord);
        }
    }
    template <VoxelCellType CellType>
    bool BonxaiLocalMap<CellType>::get_closest_neighbor(ConstAccessor& accessor, const Eigen::Vector3d& point_local,
                                                        const Sophus::SE3d& pose, LinearSystem& ls,
                                                        double& closest_distance, const CellType** cell) const
    {
        // Follow-up investigation (2026-08-23, user-requested): the spatial lookup (which voxel(s) to
        // search, distance-to-mean comparisons) is unchanged and still operates in WORLD frame -- only
        // the final get_contribution() call now takes point_local/pose instead of a pre-transformed
        // world point, see this method's doc comment in bonxai_local_map.hpp.
        const CellType* closest_cell = get_closest_cell(accessor, pose * point_local, closest_distance);
        if (cell != nullptr) {
            *cell = closest_cell;
        }
        if (closest_cell == nullptr) {
            return false;
        }
        closest_cell->get_contribution(point_local, pose, ls);
        return true;
    }

    template <VoxelCellType CellType>
    const CellType* BonxaiLocalMap<CellType>::get_closest_cell(ConstAccessor& accessor,
                                                               const Eigen::Vector3d& query,
                                                               double& closest_distance) const
    {
        closest_distance = std::numeric_limits<double>::max();
        const CellType* closest_cell = nullptr;
        const Bonxai::CoordT coord = voxelgrid_->posToCoord(query);
        if (single_cell_search_) {
            const CellType* cell = accessor.value(coord);
            if (cell != nullptr && cell->isActive()) {
                closest_distance = cell->get_distance(query);
                closest_cell = cell;
            }
            return closest_cell;
        }
        for (const auto& shift : voxel_shifts()) {
            const CellType* cell = accessor.value(coord + shift);
            if (cell != nullptr && cell->isActive()) {
                const double distance = cell->get_distance(query);
                if (distance < closest_distance) {
                    closest_distance = distance;
                    closest_cell = cell;
                }
            }
        }
        return closest_cell;
    }

    template <VoxelCellType CellType>
    bool BonxaiLocalMap<CellType>::get_closest_neighbor(const Eigen::Vector3d& point_local, const Sophus::SE3d& pose,
                                                        LinearSystem& ls, double& closest_distance) const
    {
        ConstAccessor accessor = create_const_accessor();
        return get_closest_neighbor(accessor, point_local, pose, ls, closest_distance);
    }

    template <VoxelCellType CellType>
    typename BonxaiLocalMap<CellType>::ConstAccessor BonxaiLocalMap<CellType>::create_const_accessor() const
    {
        return voxelgrid_->createConstAccessor();
    }

template class BonxaiLocalMap<CovarianceInformedCell>;
} // namespace cio_lio
