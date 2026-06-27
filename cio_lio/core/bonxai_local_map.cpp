#include "cio_lio/core/bonxai_local_map.hpp"
#include "bonxai/bonxai.hpp"
#include "bonxai/grid_coord.hpp"
#include <Eigen/src/Core/Matrix.h>
#include <algorithm>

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
namespace cio_lio::core
{
    covarianceInformation::covarianceInformation():
    accumulated_points(0),
    mean(Eigen::Vector3d::Zero()),
    covariance_sum(Eigen::Matrix3d::Zero()),
    covariance(Eigen::Matrix3d::Identity()),
    information_matrix(Eigen::Matrix3d::Identity())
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
        const auto n = static_cast<double>(accumulated_points);
        covariance_sum = delta * delta2.transpose();
        
        if(points.size() < points.capacity())
        {
            points.push_back(point);
        }
        update_inforamtion_matrix();
    }
    void covarianceInformation::update_inforamtion_matrix()
    {
        constexpr int kMinPointsForCovariance = 5;       
        if (accumulated_points < kMinPointsForCovariance) 
        {
            covariance = Eigen::Matrix3d::Identity()*0.01;
            information_matrix = Eigen::Matrix3d::Identity();
            return;
        }
        covariance = covariance_sum / (static_cast<double>(accumulated_points) - 1);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
        const Eigen::Vector3d& eigenvalues = solver.eigenvalues();
        constexpr double kEigenvalueFloor = 1e-3;
        const Eigen::Vector3d clamped_eigenvalues = eigenvalues.cwiseMax(kEigenvalueFloor);
        const Eigen::Matrix3d& eigenvectors = solver.eigenvectors();
        information_matrix = eigenvectors * clamped_eigenvalues.cwiseInverse().asDiagonal() * eigenvectors.transpose();
       // information_matrix = Eigen::Matrix3d::Identity(); // --- IGNORE ---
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
    void covarianceInformation::get_information_matrix(Eigen::Matrix3d& matrix_information) const
    {
        matrix_information = this->information_matrix;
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
           cells_to_update_.push_back(coord);
        }
        std::for_each(cells_to_update_.begin(),cells_to_update_.end(),[&accessor](const Bonxai::CoordT& coord)
        {
            covarianceInformation* cov_info = accessor.value(coord);
            cov_info->update_inforamtion_matrix();
        });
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

    std::tuple<Eigen::Vector3d, Eigen::Matrix3d, double> BonxaiLocalMap::get_closest_neighbor(const Eigen::Vector3d& query) const
    {
        Eigen::Vector3d closest_neighbor = Eigen::Vector3d::Zero();
        Eigen::Matrix3d closest_information = Eigen::Matrix3d::Zero();
        double closest_distance = std::numeric_limits<double>::max();
        Bonxai::VoxelGrid<covarianceInformation>::ConstAccessor accessor = voxelgrid_->createConstAccessor();
        Bonxai::CoordT coord = voxelgrid_->posToCoord(query);
        for(const auto& shift : voxel_shifts())
        {
            Bonxai::CoordT neighbor_coord = coord + shift;
            const covarianceInformation* cov_info = accessor.value(neighbor_coord);
            if(cov_info != nullptr)
            {
                Eigen::Vector3d mean;
                Eigen::Matrix3d covariance;
                cov_info->get_covariance_information(mean, covariance);
                double distance = (mean - query).norm();
                if(distance < closest_distance)
                {
                    closest_distance = distance;
                    closest_neighbor = mean;
                    cov_info->get_information_matrix(closest_information);
                }
            }
        }
        return std::make_tuple(closest_neighbor, closest_information, closest_distance);
    }

} // namespace cio_lio
