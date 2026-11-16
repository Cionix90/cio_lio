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
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

namespace {
// Task 33: same serial-fallback convention used elsewhere in this codebase -- avoids tbb::parallel_for
// overhead on the small batches a single scan often produces.
constexpr size_t kTransformParallelThreshold = 1024;
constexpr size_t kGroupGrainSize = 16;
constexpr size_t kPointGrainSize = 4096;
constexpr std::int64_t COORD_OFFSET = std::int64_t{1} << 20;
constexpr std::uint64_t COORD_MASK = (std::uint64_t{1} << 21) - 1;
constexpr std::size_t RADIX_BITS = 16;
constexpr std::size_t RADIX_BUCKETS = std::size_t{1} << RADIX_BITS;

std::uint64_t packCoordComponent(std::int32_t value) {
  const std::int64_t shifted = static_cast<std::int64_t>(value) + COORD_OFFSET;
  if (shifted < 0 || shifted > static_cast<std::int64_t>(COORD_MASK)) {
    throw std::out_of_range("BonxaiLocalMap: voxel coordinate out of the 21-bit grouping key range.");
  }
  return static_cast<std::uint64_t>(shifted);
}

using Clock = std::chrono::steady_clock;

double elapsedMs(const Clock::time_point& start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::uint64_t packCoord(const Bonxai::CoordT& coord) {
  return (packCoordComponent(coord.x) << 42) | (packCoordComponent(coord.y) << 21) | packCoordComponent(coord.z);
}

// Point indices grouped by voxel: groups in (x, y, z) key order, acquisition order inside each group.
struct VoxelGroups {
  std::vector<std::uint32_t> order;
  std::vector<std::size_t> group_starts;  // into order, with a final end marker
};

int bitsFor(std::int64_t extent) {
  int bits = 0;
  while (bits < 63 && (std::int64_t{1} << bits) <= extent) {
    ++bits;
  }
  return bits;
}

// Stable LSD radix sort of (key, index) pairs over the low key_bits bits, in passes of at most RADIX_BITS bits.
// Moving the key with its index keeps every pass sequential (no indirect key reads).
template <typename Key>
void radixSortPairs(std::vector<Key>& keys, std::vector<std::uint32_t>& order, int key_bits) {
  if (key_bits <= 0) {
    return;
  }
  const int passes = (key_bits + static_cast<int>(RADIX_BITS) - 1) / static_cast<int>(RADIX_BITS);
  const int digit_bits = (key_bits + passes - 1) / passes;
  const Key digit_mask = (Key{1} << digit_bits) - 1;
  const std::size_t count = keys.size();
  std::vector<Key> keys_scratch(count);
  std::vector<std::uint32_t> order_scratch(count);
  std::vector<std::uint32_t> histogram(std::size_t{1} << digit_bits);
  for (int pass = 0; pass < passes; ++pass) {
    const int shift = pass * digit_bits;
    std::fill(histogram.begin(), histogram.end(), 0U);
    for (const Key key : keys) {
      ++histogram[(key >> shift) & digit_mask];
    }
    std::uint32_t running = 0;
    for (std::uint32_t& bucket : histogram) {
      const std::uint32_t bucket_count = bucket;
      bucket = running;
      running += bucket_count;
    }
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint32_t slot = histogram[(keys[i] >> shift) & digit_mask]++;
      keys_scratch[slot] = keys[i];
      order_scratch[slot] = order[i];
    }
    keys.swap(keys_scratch);
    order.swap(order_scratch);
  }
}

template <typename Key>
VoxelGroups groupSortedKeys(std::vector<Key>& keys, int key_bits) {
  VoxelGroups groups;
  groups.order.resize(keys.size());
  for (std::size_t i = 0; i < keys.size(); ++i) {
    groups.order[i] = static_cast<std::uint32_t>(i);
  }
  radixSortPairs(keys, groups.order, key_bits);
  for (std::size_t k = 0; k < keys.size(); ++k) {
    if (k == 0 || keys[k] != keys[k - 1]) {
      groups.group_starts.push_back(k);
    }
  }
  groups.group_starts.push_back(keys.size());
  return groups;
}

// Stable grouping by voxel (cio_lio_step.md §6.1 #1). Keys are coordinates relative to the per-axis minimum,
// x most significant as in packCoord(), so the group order is the same as sorting the 63-bit packed key; a
// scan whose extent fits in 32 key bits (about 9 bits per axis for 100 m at 0.5 m) sorts in 2 passes instead
// of 4. Wider extents fall back to the packed 63-bit key.
VoxelGroups groupByVoxel(const std::vector<Bonxai::CoordT>& coords) {
  Bonxai::CoordT low = coords.front();
  Bonxai::CoordT high = coords.front();
  for (const Bonxai::CoordT& coord : coords) {
    low.x = std::min(low.x, coord.x);
    low.y = std::min(low.y, coord.y);
    low.z = std::min(low.z, coord.z);
    high.x = std::max(high.x, coord.x);
    high.y = std::max(high.y, coord.y);
    high.z = std::max(high.z, coord.z);
  }
  const int bits_x = bitsFor(static_cast<std::int64_t>(high.x) - low.x);
  const int bits_y = bitsFor(static_cast<std::int64_t>(high.y) - low.y);
  const int bits_z = bitsFor(static_cast<std::int64_t>(high.z) - low.z);
  const int key_bits = bits_x + bits_y + bits_z;
  if (key_bits <= 32) {
    std::vector<std::uint32_t> keys(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i) {
      const Bonxai::CoordT& coord = coords[i];
      // 64-bit arithmetic: a shift by 32 would be undefined on a 32-bit value when x has zero extent.
      keys[i] = static_cast<std::uint32_t>((static_cast<std::uint64_t>(coord.x - low.x) << (bits_y + bits_z)) |
                                           (static_cast<std::uint64_t>(coord.y - low.y) << bits_z) |
                                           static_cast<std::uint64_t>(coord.z - low.z));
    }
    return groupSortedKeys(keys, key_bits);
  }
  std::vector<std::uint64_t> keys(coords.size());
  for (std::size_t i = 0; i < coords.size(); ++i) {
    keys[i] = packCoord(coords[i]);
  }
  return groupSortedKeys(keys, 63);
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
    covarianceInformation::covarianceInformation():
    accumulated_points(0),
    mean(Eigen::Vector3d::Zero()),
    covariance_sum(Eigen::Matrix3d::Zero()),
    covariance(Eigen::Matrix3d::Identity()),
    information_matrix(Eigen::Matrix3d::Identity()),
    dirty_(false)
    {};
    covarianceInformation::covarianceInformation(const Eigen::Vector3d& init_point, const unsigned int max_points_per_voxel):
    accumulated_points(1),
    mean(init_point),
    covariance_sum(Eigen::Matrix3d::Zero()),
    covariance(Eigen::Matrix3d::Identity()),
    information_matrix(Eigen::Matrix3d::Identity())
    {
        this->points.reserve(max_points_per_voxel);
        this->points.push_back(init_point);
    }

    void covarianceInformation::add_point(const Eigen::Vector3d& point)
    {
        accumulated_points++;
        const Eigen::Vector3d delta = point - mean;
        mean += delta / static_cast<double>(accumulated_points);
        const Eigen::Vector3d delta2 = point - mean;
        covariance_sum += delta * delta2.transpose();

        if(points.size() < points.capacity())
        {
            points.push_back(point);
        }
        dirty_ = true;
    }
    void covarianceInformation::update_information_matrix()
    {
        if (!dirty_) {
            return;
        }

        if (accumulated_points < kMinPointsForCovariance)
        {
            covariance = Eigen::Matrix3d::Identity() * 0.01;
            information_matrix = Eigen::Matrix3d::Identity();
            dirty_ = false;
            return;
        }

        covariance = covariance_sum / (static_cast<double>(accumulated_points) - 1);
        for (int i = 0; i < 3; ++i) {
            covariance(i, i) = std::max(covariance(i, i), 1e-3);
        }
        information_matrix = covariance.inverse();
        dirty_ = false;
    }
    void covarianceInformation::get_point_list(std::vector<Eigen::Vector3d>& points) const
    {
        points = this->points;
    }
    void covarianceInformation::get_covariance_information(Eigen::Vector3d& mean, Eigen::Matrix3d& covariance, int& num_point) const
    {
        mean = this->mean;
        covariance = this->covariance;
        num_point = this->accumulated_points;
    }
    void covarianceInformation::get_information_matrix(Eigen::Matrix3d& matrix_information) const
    {
        matrix_information = this->information_matrix;
    }
    template <VoxelCellType CellType>
    BonxaiLocalMap<CellType>::BonxaiLocalMap(const localMapConfiguration& config):
    clipping_distance_(config.clipping_distance),
    single_cell_search_(config.single_cell_search),
    m_grouped_update{config.grouped_update},
    m_clip_every{std::max(1, config.clip_every)},
    voxelgrid_(std::make_unique<Bonxai::VoxelGrid<CellType>>(config.voxel_size))
    {}

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::addPointsGrouped(const std::vector<Eigen::Vector3d>& points)
    {
        const std::size_t count = points.size();
        if (count == 0) {
            return;
        }
        auto phase_start = Clock::now();
        std::vector<Bonxai::CoordT> coords(count);
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, count, kPointGrainSize),
                          [&](const tbb::blocked_range<std::size_t>& range) {
                              for (std::size_t i = range.begin(); i < range.end(); ++i) {
                                  coords[i] = voxelgrid_->posToCoord(points[i]);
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
            const Bonxai::CoordT& coord = coords[order[group_starts[g]]];
            CellType* cell = accessor.value(coord);
            if (cell == nullptr) {
                accessor.setValue(coord, CellType());
                cell = accessor.value(coord);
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
                                  cells[g]->addScanGroupStatistics(std::span<const Eigen::Vector3d>(
                                      sorted_points.data() + group_starts[g], group_starts[g + 1] - group_starts[g]));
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
    void BonxaiLocalMap<CellType>::add_points(const std::vector<Eigen::Vector3d>& points)
    {
        typename Bonxai::VoxelGrid<CellType>::Accessor accessor = voxelgrid_->createAccessor();
        Bonxai::CoordT coord = Bonxai::CoordT();
        CellType* cov_info = nullptr;
        int point_counter = 0;
        cells_to_update_count_ = 0;
        for(const auto& point : points)
        {
           coord = voxelgrid_->posToCoord(point);
           cov_info = accessor.value(coord);
           if(cov_info == nullptr)
           {
              accessor.setValue(coord, CellType(point));
           }
           else
           {
              cov_info->add_point(point);
           }
           // Task 38: dedup within this small (<=kUpdateEveryNPoints) buffer -- a cell hit more than
           // once before the next flush would otherwise get its update_information() (a 3x3 inverse)
           // rerun redundantly on unchanged-since-last-call data. Cheap linear scan over <=8 entries.
           bool already_pending = false;
           for (size_t i = 0; i < cells_to_update_count_; ++i) {
               if (cells_to_update_[i] == coord) {
                   already_pending = true;
                   break;
               }
           }
           if (!already_pending) {
               cells_to_update_[cells_to_update_count_++] = coord;
           }
           ++point_counter;

           if (point_counter % kUpdateEveryNPoints == 0) {
               for (size_t i = 0; i < cells_to_update_count_; ++i) {
                   CellType* update_info = accessor.value(cells_to_update_[i]);
                   if (update_info != nullptr) {
                       update_info->update_information();
                   }
               }
               cells_to_update_count_ = 0;
           }
        }

        if (cells_to_update_count_ != 0) {
            for (size_t i = 0; i < cells_to_update_count_; ++i) {
                CellType* update_info = accessor.value(cells_to_update_[i]);
                if (update_info != nullptr) {
                    update_info->update_information();
                }
            }
            cells_to_update_count_ = 0;
        }
    }

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::merge_voxel_aggregate(const Eigen::Vector3d& world_location,
                                                          const Eigen::Vector3d& mean,
                                                          const Eigen::Matrix3d& covariance_sum, int count)
    {
        typename Bonxai::VoxelGrid<CellType>::Accessor accessor = voxelgrid_->createAccessor();
        const Bonxai::CoordT coord = voxelgrid_->posToCoord(world_location);
        CellType* cell = accessor.value(coord);
        if (cell == nullptr)
        {
            accessor.setValue(coord, CellType());
            cell = accessor.value(coord);
        }
        cell->merge_aggregate(mean, covariance_sum, count);
        cell->update_information();
    }

    template <VoxelCellType CellType>
    std::optional<VoxelGaussian> BonxaiLocalMap<CellType>::get_voxel_aggregate(const Eigen::Vector3d& world_location,
                                                                                bool search_neighbors_if_empty) const
    {
        ConstAccessor accessor = voxelgrid_->createConstAccessor();
        const Bonxai::CoordT coord = voxelgrid_->posToCoord(world_location);
        const CellType* cell = accessor.value(coord);
        if (cell != nullptr)
        {
            return cell->get_aggregate();
        }
        if (!search_neighbors_if_empty)
        {
            return std::nullopt;
        }
        // Follow-up investigation: exact voxel came back empty -- fall back to the same 27-cell
        // (26 neighbors + itself, itself is redundant here but harmless) search get_closest_neighbor()
        // already uses, picking the CLOSEST non-empty neighbor's aggregate by distance to
        // world_location (same tie-break convention as that function).
        double closest_distance = std::numeric_limits<double>::max();
        const CellType* closest_cell = nullptr;
        for (const auto& shift : voxel_shifts())
        {
            const Bonxai::CoordT neighbor_coord = coord + shift;
            const CellType* neighbor_cell = accessor.value(neighbor_coord);
            if (neighbor_cell != nullptr)
            {
                const double distance = neighbor_cell->get_distance(world_location);
                if (distance < closest_distance)
                {
                    closest_distance = distance;
                    closest_cell = neighbor_cell;
                }
            }
        }
        if (closest_cell != nullptr)
        {
            return closest_cell->get_aggregate();
        }
        return std::nullopt;
    }

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::update(const std::vector<Eigen::Vector3d>& points, const Sophus::SE3d& pose)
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
        if (m_grouped_update) {
            addPointsGrouped(transformed_points);
        } else {
            phase_start = Clock::now();
            add_points(transformed_points);
            m_last_timing.statistics_ms = elapsedMs(phase_start);
        }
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
            Eigen::Vector3d mean;
            Eigen::Matrix3d covariance;
            int num_point = 0;
            visualizeInformation visual_info;
            covarianceVisualProperty cov_vp;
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
        typename Bonxai::VoxelGrid<CellType>::Accessor accessor = voxelgrid_->createAccessor();
        for (const Bonxai::CoordT& coord : far_cells) {
            // setCellOff keeps the content: reset it so any heap-held quadric data is freed now.
            CellType* stored = accessor.value(coord);
            if (stored != nullptr) {
                *stored = CellType();
            }
            accessor.setCellOff(coord);
        }
    }
    template <VoxelCellType CellType>
    bool BonxaiLocalMap<CellType>::get_closest_neighbor(ConstAccessor& accessor, const Eigen::Vector3d& point_local,
                                                        const Sophus::SE3d& pose, LinearSystem& ls,
                                                        double& closest_distance) const
    {
        // Follow-up investigation (2026-08-23, user-requested): the spatial lookup (which voxel(s) to
        // search, distance-to-mean comparisons) is unchanged and still operates in WORLD frame -- only
        // the final get_contribution() call now takes point_local/pose instead of a pre-transformed
        // world point, see this method's doc comment in bonxai_local_map.hpp.
        const Eigen::Vector3d query = pose * point_local;
        bool found = false;
        closest_distance = std::numeric_limits<double>::max();
        Bonxai::CoordT coord = voxelgrid_->posToCoord(query);
        Bonxai::CoordT closest_coord = coord;
        if(single_cell_search_)
        {
            const CellType* cell = accessor.value(coord);
            if(cell != nullptr && cell->isActive())
            {
                closest_distance = cell->get_distance(query);
                closest_coord = coord;
            }
        }
        else
        {
            for(const auto& shift : voxel_shifts())
            {
                Bonxai::CoordT neighbor_coord = coord + shift;

                const CellType* cell = accessor.value(neighbor_coord);
                if(cell != nullptr && cell->isActive())
                {
                    double distance = cell->get_distance(query);
                    if(distance < closest_distance)
                    {
                        closest_distance = distance;
                        closest_coord = neighbor_coord;
                    }
                }
            }
        }
        if(closest_distance < std::numeric_limits<double>::max())
        {
            const CellType* closest_cell = accessor.value(closest_coord);
            if(closest_cell != nullptr)
            {
                closest_cell->get_contribution(point_local, pose, ls);
                found = true;
            }
        }
        return found;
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
