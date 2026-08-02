#include "cio_lio_map/bonxai_local_map.hpp"
#include "bonxai/bonxai.hpp"
#include "bonxai/grid_coord.hpp"
#include <Eigen/src/Core/Matrix.h>
#include <algorithm>
#include <limits>
#include "cio_lio_map/covariance_informed_cell.hpp"
#include "cio_lio_map/voxel_key_packing.hpp"
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

namespace {
// Task 33: same serial-fallback convention as SortedVoxelIndex -- avoids tbb::parallel_for
// overhead on the small batches a single scan often produces.
constexpr size_t kTransformParallelThreshold = 1024;
} // namespace

namespace {


inline std::array<Bonxai::CoordT, 27> voxel_shifts() noexcept {
  return {
      Bonxai::CoordT(-1,-1,-1), Bonxai::CoordT(-1, -1, 0), Bonxai::CoordT(-1, -1, 1), //
      Bonxai::CoordT(-1, 0, -1),  Bonxai::CoordT(-1, 0, 0),  Bonxai::CoordT(-1, 0, 1),  //
      Bonxai::CoordT(-1, 1, -1),  Bonxai::CoordT(-1, 1, 0),  Bonxai::CoordT(-1, 1, 1),  //
      Bonxai::CoordT(0,-1,-1),  Bonxai::CoordT(0, -1, 0),  Bonxai::CoordT(0, -1, 1),  //
      Bonxai::CoordT(0, 0, -1),   Bonxai::CoordT(0, 0, 0),   Bonxai::CoordT(0, 0, 1),   //
      Bonxai::CoordT(0, 1, -1),   Bonxai::CoordT(0, 1, 0),   Bonxai::CoordT(0, 1, 1),   //
      Bonxai::CoordT(1, -1, -1),  Bonxai::CoordT(1, -1, 0),  Bonxai::CoordT(1, -1, 1),  //
      Bonxai::CoordT(1, 0, -1),   Bonxai::CoordT(1, 0, 0),   Bonxai::CoordT(1, 0, 1),   //
      Bonxai::CoordT(1, 1, -1),   Bonxai::CoordT(1, 1, 0),   Bonxai::CoordT(1, 1, 1)};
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
    use_sort_based_map_update_(config.use_sort_based_map_update),
    voxelgrid_(std::make_unique<Bonxai::VoxelGrid<CellType>>(config.voxel_size))
    {}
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
        if (use_sort_based_map_update_) {
            add_points_sorted(points);
            return;
        }
        typename Bonxai::VoxelGrid<CellType>::Accessor accessor = voxelgrid_->createAccessor();
        Bonxai::CoordT coord = Bonxai::CoordT();
        CellType* cov_info = nullptr;
        int point_counter = 0;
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
           cells_to_update_.push_back(coord);
           ++point_counter;

           if (point_counter % kUpdateEveryNPoints == 0) {
               for (const auto& update_coord : cells_to_update_) {
                   CellType* update_info = accessor.value(update_coord);
                   if (update_info != nullptr) {
                       update_info->update_information();
                   }
               }
               cells_to_update_.clear();
           }
        }

        if (!cells_to_update_.empty()) {
            for (const auto& update_coord : cells_to_update_) {
                CellType* update_info = accessor.value(update_coord);
                if (update_info != nullptr) {
                    update_info->update_information();
                }
            }
            cells_to_update_.clear();
        }
    }

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::add_points_sorted(const std::vector<Eigen::Vector3d>& points)
    {
        // Task 33: build one VoxelGaussian raw-statistics aggregate per touched map voxel in
        // parallel (VoxelGaussianAggregator::compute(), already parallel and already tested), then
        // commit via add_gaussians()'s existing O(unique-voxels) serial accessor loop -- collapses
        // this from O(points) serial Welford accumulation (the legacy shape) down to O(unique
        // voxels) serial work, without touching Bonxai's tree at all outside that final commit.
        if (points.empty()) {
            return;
        }
        add_gaussians(_map_gaussian_aggregator.compute(points, voxelgrid_->voxelSize()));
    }
    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::update(const std::vector<Eigen::Vector3d>& points, const Sophus::SE3d& pose)
    {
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
        add_points(transformed_points);
        remove_points_far_from_location(pose.translation());
        if (++updates_since_last_release_ >= kReleaseMemoryEveryNUpdates) {
            release_unused_memory();
            updates_since_last_release_ = 0;
        }
    }

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::update_with_gaussians(const std::vector<VoxelGaussian>& gaussians,
                                                          const Sophus::SE3d& pose)
    {
        // Task 33: transform_gaussian() is a pure O(1)-per-gaussian rigid transform, no shared
        // state -- embarrassingly parallel, same threshold convention as update() above.
        std::vector<VoxelGaussian> transformed_gaussians(gaussians.size());
        if (gaussians.size() >= kTransformParallelThreshold) {
            tbb::parallel_for(tbb::blocked_range<size_t>(0, gaussians.size(), 32), [&](const tbb::blocked_range<size_t>& r) {
                for (size_t i = r.begin(); i < r.end(); ++i) {
                    transformed_gaussians[i] = transform_gaussian(pose, gaussians[i]);
                }
            });
        } else {
            for (size_t i = 0; i < gaussians.size(); ++i) {
                transformed_gaussians[i] = transform_gaussian(pose, gaussians[i]);
            }
        }
        add_gaussians(transformed_gaussians);
        remove_points_far_from_location(pose.translation());
        if (++updates_since_last_release_ >= kReleaseMemoryEveryNUpdates) {
            release_unused_memory();
            updates_since_last_release_ = 0;
        }
    }

    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::add_gaussians(const std::vector<VoxelGaussian>& gaussians)
    {
        const size_t n = gaussians.size();
        if (n == 0) {
            return;
        }

        gaussian_index_.build(n, [&](size_t i) { return pack_voxel_key(voxelgrid_->posToCoord(gaussians[i].mean)); });

        // Sequential, same reasoning as add_points_sorted(): Bonxai::VoxelGrid's accessor is not
        // safe for concurrent insertion (see Task R3 in the project plan).
        typename Bonxai::VoxelGrid<CellType>::Accessor accessor = voxelgrid_->createAccessor();
        gaussian_index_.for_each_run(
            [&](uint64_t key, const uint32_t* indices, size_t count) {
                const Bonxai::CoordT coord = unpack_voxel_key(key);
                CellType* cell = accessor.value(coord);
                if (cell == nullptr) {
                    accessor.setValue(coord, CellType());
                    cell = accessor.value(coord);
                }
                for (size_t k = 0; k < count; ++k) {
                    const VoxelGaussian& gaussian = gaussians[indices[k]];
                    cell->merge_aggregate(gaussian.mean, gaussian.covariance_sum, gaussian.count);
                }
                cell->update_information();
            },
            /*allow_parallel=*/false);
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
        typename Bonxai::VoxelGrid<CellType>::Accessor accessor = voxelgrid_->createAccessor();
        voxelgrid_->forEachCell([&accessor, &origin, this](const CellType& cov_info, const Bonxai::CoordT& coord)
        {
            Eigen::Vector3d mean;
            Eigen::Matrix3d covariance;
            int point_num = 0;
            visualizeInformation visual_info;
            cov_info.get_information(visual_info);
            if((std::get<0>(visual_info) - origin).norm() > clipping_distance_)
            {
                accessor.setCellOff(coord);
            }
        });
    }
    template <VoxelCellType CellType>
    bool BonxaiLocalMap<CellType>::get_closest_neighbor(const Eigen::Vector3d& query, LinearSystem& ls,double& closest_distance) const
    {
        bool found = false;
        Eigen::Vector3d closest_neighbor = Eigen::Vector3d::Zero();
        Eigen::Matrix3d closest_information = Eigen::Matrix3d::Zero();
        closest_distance = std::numeric_limits<double>::max();
        typename Bonxai::VoxelGrid<CellType>::ConstAccessor accessor = voxelgrid_->createConstAccessor();
        Bonxai::CoordT coord = voxelgrid_->posToCoord(query);
        Bonxai::CoordT closest_coord = coord;
        if(single_cell_search_)
        {
            const CellType* cell = accessor.value(coord);
            if(cell != nullptr)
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
                if(cell != nullptr)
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
                closest_cell->get_contribution(query, ls);
                found = true;
            }
        }
        return found;
    }

template class BonxaiLocalMap<CovarianceInformedCell>;
} // namespace cio_lio
