#include "cio_lio/core/bonxai_local_map.hpp"
#include "bonxai/bonxai.hpp"
#include <Eigen/src/Core/Matrix.h>

namespace cio_lio::core
{
    covarianceInformation::covarianceInformation():
    accumulated_points(0),
    mean(Eigen::Vector3d::Zero()),
    covariance(Eigen::Matrix3d::Zero())
    {};
    covarianceInformation::covarianceInformation(const Eigen::Vector3d& init_point, const unsigned int max_points_per_voxel):
    accumulated_points(1),
    mean(init_point),
    covariance(Eigen::Matrix3d::Zero())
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
        covariance += delta * delta2.transpose();
        if(points.size() < points.capacity())
        {
            points.push_back(point);
        }
    }
    void covarianceInformation::get_point_list(std::vector<Eigen::Vector3d>& points) const
    {
        points = this->points;
    }
    void covarianceInformation::get_covariance_information(Eigen::Vector3d& mean, Eigen::Matrix3d& covariance) const
    {
        mean = this->mean;
        covariance = this->covariance;
    }

    BonxaiLocalMap::BonxaiLocalMap(const localMapConfiguration& config):
    clipping_distance_(config.clipping_distance),
    max_points_per_voxel_(config.max_points_per_voxel)
    {
        voxelgrid_ = std::make_unique<Bonxai::VoxelGrid<covarianceInformation>>(config.voxel_size);
    }

    void BonxaiLocalMap::clear()
    {
        voxelgrid_->clear(Bonxai::ClearOption::CLEAR_MEMORY);
    }

    bool BonxaiLocalMap::empty() const
    {
        return voxelgrid_->activeCellsCount() == 0;
    }

    void BonxaiLocalMap::add_points(const std::vector<Eigen::Vector3d>& points)
    {
        Bonxai::VoxelGrid<covarianceInformation>::Accessor accessor = voxelgrid_->createAccessor();
        Bonxai::CoordT coord = Bonxai::CoordT();
        covarianceInformation* cov_info = nullptr;
        for(const auto& point : points)
        {
           coord = voxelgrid_->posToCoord(point);
           cov_info = accessor.value(coord);
           if(cov_info == nullptr)
           {
              accessor.setValue(coord, covarianceInformation(point, max_points_per_voxel_));
           }
           else
           {
              cov_info->add_point(point);
           }
        }
    }

    void BonxaiLocalMap::update(const std::vector<Eigen::Vector3d>& points, const Sophus::SE3d& pose)
    {
        std::vector<Eigen::Vector3d> transformed_points;
        transformed_points.reserve(points.size());
        for(const auto& point : points)
        {
            transformed_points.push_back(pose * point);
        }
        add_points(transformed_points);
    }

    void BonxaiLocalMap::pointcloud(std::vector<Eigen::Vector3d>& points) const
    {
        points.clear();
        points.reserve(voxelgrid_->activeCellsCount() * max_points_per_voxel_);
        Bonxai::VoxelGrid<covarianceInformation>::ConstAccessor accessor = voxelgrid_->createConstAccessor();
        voxelgrid_->forEachCell([&points,&accessor](const covarianceInformation& cov_info, const Bonxai::CoordT& )
        {
            std::vector<Eigen::Vector3d> cell_points;
            cov_info.get_point_list(cell_points);
            for(const Eigen::Vector3d& point : cell_points)
            {
                points.push_back(point);
            }
        });
        points.shrink_to_fit();
    }

    void BonxaiLocalMap::covariance_information(std::vector<std::pair<Eigen::Vector3d, Eigen::Matrix3d>>& covs_info) const
    {
        covs_info.clear();
        covs_info.reserve(voxelgrid_->activeCellsCount());
        voxelgrid_->forEachCell([&covs_info](const covarianceInformation& cov_info, const Bonxai::CoordT& )
        {
            Eigen::Vector3d mean;
            Eigen::Matrix3d covariance;
            cov_info.get_covariance_information(mean, covariance);
            covs_info.emplace_back(mean, covariance);
        });
    }

    void BonxaiLocalMap::release_unused_memory()
    {
        voxelgrid_->releaseUnusedMemory();
    }

    void BonxaiLocalMap::remove_points_far_from_location(const Eigen::Vector3d& origin)
    {
        Bonxai::VoxelGrid<covarianceInformation>::Accessor accessor = voxelgrid_->createAccessor();
        voxelgrid_->forEachCell([&accessor, &origin, this](const covarianceInformation& cov_info, const Bonxai::CoordT& coord)
        {
            Eigen::Vector3d mean;
            Eigen::Matrix3d covariance;
            cov_info.get_covariance_information(mean, covariance);
            if((mean - origin).norm() > clipping_distance_)
            {
                accessor.setCellOff(coord);
            }
        });
    }

} // namespace cio_lio
