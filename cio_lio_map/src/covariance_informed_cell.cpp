#include "cio_lio_map/covariance_informed_cell.hpp"
#include "cio_lio_map/voxel_gaussian.hpp"
#include <Eigen/src/Core/Matrix.h>
#include <sophus/so3.hpp>
namespace cio_lio::map  {

    CovarianceInformedCell::CovarianceInformedCell():
    accumulated_points_(0),
    mean_(Eigen::Vector3d::Zero()),
    covariance_sum_(Eigen::Matrix3d::Zero()),
    information_matrix_(Eigen::Matrix3d::Identity()),
    dirty_(false)
    {};

    CovarianceInformedCell::CovarianceInformedCell(const Eigen::Vector3d& init_point):
    accumulated_points_(1),
    mean_(init_point),
    covariance_sum_(Eigen::Matrix3d::Zero()),
    information_matrix_(Eigen::Matrix3d::Identity())
    {};

    void CovarianceInformedCell::add_point(const Eigen::Vector3d& point)
    {
        accumulated_points_++;
        const Eigen::Vector3d delta = point - mean_;
        mean_ += delta / static_cast<double>(accumulated_points_);
        const Eigen::Vector3d delta2 = point - mean_;
        covariance_sum_ += delta * delta2.transpose();

        dirty_ = true;
    }

    void CovarianceInformedCell::merge_aggregate(const Eigen::Vector3d& other_mean,
                                                  const Eigen::Matrix3d& other_covariance_sum, int other_count)
    {
        if (other_count <= 0) {
            return;
        }
        // Delegates to the free-function combination formula (merge_gaussians(), shared with the
        // hierarchical voxel-index map-side regroup) instead of duplicating the Chan et al. math here.
        const VoxelGaussian combined =
            merge_gaussians(VoxelGaussian{mean_, covariance_sum_, accumulated_points_},
                             VoxelGaussian{other_mean, other_covariance_sum, other_count});
        mean_ = combined.mean;
        covariance_sum_ = combined.covariance_sum;
        accumulated_points_ = combined.count;
        dirty_ = true;
    }

    VoxelGaussian CovarianceInformedCell::get_aggregate() const
    {
        return VoxelGaussian{mean_, covariance_sum_, accumulated_points_};
    }

    Eigen::Matrix3d CovarianceInformedCell::compute_covariance() const
    {
        if (accumulated_points_ < kMinPointsForCovariance)
        {
            return Eigen::Matrix3d::Identity();
        }

        const double kMinVariance = 1e-4;
        Eigen::Matrix3d covariance = covariance_sum_ / (static_cast<double>(accumulated_points_) - 1);
        covariance += kMinVariance * Eigen::Matrix3d::Identity();
        return covariance;
    }

    void CovarianceInformedCell::update_information()
    {
        if (!dirty_) {
            return;
        }

        if (accumulated_points_ < kMinPointsForCovariance)
        {
            information_matrix_ = Eigen::Matrix3d::Identity();
            dirty_ = false;
            return;
        }

        information_matrix_ = compute_covariance().inverse();
        dirty_ = false;
    }

    void CovarianceInformedCell::get_points(PointList& points) const
    {
        points.assign(1, mean_);
    }

    void CovarianceInformedCell::get_information(visualizeInformation& info) const
    {
        info = std::make_tuple(mean_, compute_covariance(), accumulated_points_);
    }

    double CovarianceInformedCell::get_distance(const Eigen::Vector3d& point) const
    {
        return  (mean_ - point).norm();
    }

    // Follow-up investigation (2026-08-23, user-requested): RIGHT (body-frame) perturbation Jacobian,
    // matching the fix already validated in WindowedOptimizer's accumulate_residual_term() -- the OLD
    // convention here took a pre-transformed WORLD-frame point and built J = [I, -hat(point_world)]
    // (a LEFT perturbation, paired with the caller's `pose = Exp(dx) * pose` update): that Jacobian's
    // rotation block depends on point_world, whose magnitude is UNBOUNDED (grows with distance
    // traveled from the odom-frame origin), so H's conditioning degrades quadratically the farther
    // scan-to-map ICP runs from the origin -- exactly the mechanism root-caused via H-eigenvalue
    // instrumentation on the windowed path. `point_local` is bounded by sensor range regardless of
    // trajectory length, so the new Jacobian's conditioning is stable throughout a run. Derivation
    // (pose*Exp(dx)*point_local = pose*point_local + R*dv - R*hat(point_local)*dw + O(dx^2)):
    // J = [R, -R*hat(point_local)]. Pairs with the caller applying `pose = pose * Exp(dx)` (right
    // multiply) instead of the old left multiply.
    void CovarianceInformedCell::get_contribution(const Eigen::Vector3d& point_local, const Sophus::SE3d& pose,
                                                    LinearSystem& ls) const
    {
        const Eigen::Matrix3d& R = pose.rotationMatrix();
        Matrix3_6d J;
        J.block<3, 3>(0, 0) = R;
        J.block<3, 3>(0, 3) = -R * Sophus::SO3d::hat(point_local);
        const Eigen::Vector3d residual = pose * point_local - mean_;
        // Task 38: J.transpose() * information_matrix_ is identical in both the JTJ and JTr terms --
        // compute it once (into a concrete matrix, not an Eigen expression template -- `auto` here
        // would stay lazy and let the product be redone at each use site, defeating the point) and
        // reuse it instead of letting Eigen redo the same 6x3 product twice.
        const Eigen::Matrix<double, 6, 3> JtI = J.transpose() * information_matrix_;
        ls = std::make_tuple(JtI * J,                // JTJ
                             JtI * residual,          // JTr
                             residual.squaredNorm()); // chi
    }
}
