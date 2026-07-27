#include "cio_lio_map/bonxai_local_map.hpp"
#include "bonxai/bonxai.hpp"
#include "bonxai/grid_coord.hpp"
#include <Eigen/src/Core/Matrix.h>
#include <algorithm>
#include <limits>
#include "cio_lio_map/covariance_informed_cell.hpp"
#include "cio_lio_map/voxel_key_packing.hpp"
#include <tbb/parallel_sort.h>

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
        const size_t n = points.size();
        if (n == 0) {
            return;
        }

        if (map_key_index_scratch_.capacity() < n) {
            map_key_index_scratch_.reserve(n);
        }
        map_key_index_scratch_.resize(n);

        // One posToCoord() per point -- identical to the legacy loop -- plus a 63-bit key pack.
        // The key is always derived from this same CoordT, never recomputed independently from the
        // raw point, so two points assigned to the same cell always sort to the same key.
        for (size_t i = 0; i < n; ++i) {
            const Bonxai::CoordT coord = voxelgrid_->posToCoord(points[i]);
            map_key_index_scratch_[i] = {pack_voxel_key(coord), static_cast<uint32_t>(i)};
        }

        if (n >= kMapSortSerialFallbackThreshold) {
            tbb::parallel_sort(map_key_index_scratch_.begin(), map_key_index_scratch_.end());
        } else {
            std::sort(map_key_index_scratch_.begin(), map_key_index_scratch_.end());
        }

        // One accessor, sequential: one lookup/insertion per unique cell touched in this batch, and
        // exactly one update_information() per touched cell (supersedes kUpdateEveryNPoints/
        // cells_to_update_, which only the legacy loop above still uses).
        typename Bonxai::VoxelGrid<CellType>::Accessor accessor = voxelgrid_->createAccessor();
        size_t i = 0;
        while (i < n) {
            const uint64_t key = map_key_index_scratch_[i].first;
            const Bonxai::CoordT coord = unpack_voxel_key(key);
            size_t j = i + 1;
            while (j < n && map_key_index_scratch_[j].first == key) {
                ++j;
            }

            const size_t first_point_index = map_key_index_scratch_[i].second;
            CellType* cell = accessor.value(coord);
            if (cell == nullptr) {
                accessor.setValue(coord, CellType(points[first_point_index]));
                cell = accessor.value(coord);
            } else {
                cell->add_point(points[first_point_index]);
            }
            for (size_t k = i + 1; k < j; ++k) {
                cell->add_point(points[map_key_index_scratch_[k].second]);
            }
            cell->update_information();
            i = j;
        }
    }
    template <VoxelCellType CellType>
    void BonxaiLocalMap<CellType>::update(const std::vector<Eigen::Vector3d>& points, const Sophus::SE3d& pose)
    {
        std::vector<Eigen::Vector3d> transformed_points;
        transformed_points.reserve(points.size());
        for(const auto& point : points)
        {
            transformed_points.push_back(pose * point);
        }
        add_points(transformed_points);
        remove_points_far_from_location(pose.translation());
        if (++updates_since_last_release_ >= kReleaseMemoryEveryNUpdates) {
            release_unused_memory();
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
