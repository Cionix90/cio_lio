/*
 * MIT License
 *
 * Copyright (c) 2025 Jacopo Cioni.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "cio_lio_core/lio.hpp"
#include "cio_lio_core/process_timestamps.hpp"
#include "stl_vector_eigen.hpp"
#include <cmath>
#include <cstdint>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

namespace py = pybind11;
using namespace pybind11::literals;
using namespace cio_lio::core;

// Must match cio_lio_map_pybind.cpp's translation unit exactly: these containers are bound
// there (globally, not module_local) and reused here across the module boundary.
PYBIND11_MAKE_OPAQUE(std::vector<Eigen::Vector3d>);
PYBIND11_MAKE_OPAQUE(std::vector<double>);
PYBIND11_MAKE_OPAQUE(std::vector<int64_t>);

PYBIND11_MODULE(cio_lio_core_pybind, m) {
  // Forces cio_lio_map_pybind's bindings (IntervalStats, ImuBias, and the opaque
  // container types LIO's own bindings below rely on) to be registered first.
  py::module_::import("cio_lio.cio_lio_map_pybind");

  py::class_<LIO::Config>(m, "_LIOConfig")
      .def(py::init<>())
      .def_readwrite("deskew", &LIO::Config::deskew)
      .def_readwrite("max_iterations", &LIO::Config::max_iterations)
      .def_readwrite("voxel_size", &LIO::Config::voxel_size)
      .def_readwrite("scan_voxel_size", &LIO::Config::scan_voxel_size)
      .def_readwrite("max_points_per_voxel", &LIO::Config::max_points_per_voxel)
      .def_readwrite("max_range", &LIO::Config::max_range)
      .def_readwrite("min_range", &LIO::Config::min_range)
      .def_readwrite("convergence_criterion", &LIO::Config::convergence_criterion)
      .def_readwrite("max_correspondence_distance_multiplier", &LIO::Config::max_correspondence_distance_multiplier)
      .def_readwrite("max_num_threads", &LIO::Config::max_num_threads)
      .def_readwrite("initialization_phase", &LIO::Config::initialization_phase)
      .def_readwrite("single_cell_search", &LIO::Config::single_cell_search)
      .def_readwrite("max_pose_delta", &LIO::Config::max_pose_delta)
      .def_readwrite("deskew_time_bucket_eps", &LIO::Config::deskew_time_bucket_eps)
      .def_readwrite("use_first_wins_reduce", &LIO::Config::use_first_wins_reduce)
      .def_readwrite("use_decoupled_downsampling", &LIO::Config::use_decoupled_downsampling)
      .def_readwrite("preprocess_voxel_size", &LIO::Config::preprocess_voxel_size)
      .def_readwrite("icp_voxel_multiplier", &LIO::Config::icp_voxel_multiplier)
      .def_readwrite("residual_sigma", &LIO::Config::residual_sigma)
      .def_readwrite("quad_n_floor", &LIO::Config::quad_n_floor)
      .def_readwrite("quad_n_cls", &LIO::Config::quad_n_cls)
      .def_readwrite("quad_n_cls_second", &LIO::Config::quad_n_cls_second)
      .def_readwrite("quad_n_ratio", &LIO::Config::quad_n_ratio)
      .def_readwrite("map_all_points", &LIO::Config::map_all_points)
      .def_readwrite("map_scan_weight", &LIO::Config::map_scan_weight)
      .def_readwrite("map_min_scans", &LIO::Config::map_min_scans)
      .def_readwrite("icp_cycle_stop", &LIO::Config::icp_cycle_stop)
      .def_readwrite("map_clip_every", &LIO::Config::map_clip_every)
      .def_readwrite("quad_n_robust", &LIO::Config::quad_n_robust)
      .def_readwrite("pose_cov", &LIO::Config::pose_cov)
      .def_readwrite("pose_cov_sigma", &LIO::Config::pose_cov_sigma)
      .def_readwrite("pose_cov_cap", &LIO::Config::pose_cov_cap)
      .def_readwrite("pose_cov_imu", &LIO::Config::pose_cov_imu)
      .def_readwrite("pose_cov_dt_sigma", &LIO::Config::pose_cov_dt_sigma)
      .def_readwrite("pose_cov_vel_sigma", &LIO::Config::pose_cov_vel_sigma)
      .def_readwrite("imu_gyro_noise_density", &LIO::Config::imu_gyro_noise_density)
      .def_readwrite("imu_acc_noise_density", &LIO::Config::imu_acc_noise_density)
      .def_readwrite("imu_gyro_bias_sigma", &LIO::Config::imu_gyro_bias_sigma)
      .def_readwrite("pose_cov_windows", &LIO::Config::pose_cov_windows)
      .def_readwrite("pose_cov_window_short", &LIO::Config::pose_cov_window_short)
      .def_readwrite("pose_cov_window_long", &LIO::Config::pose_cov_window_long)
      .def_readwrite("pose_cov_drift_trans", &LIO::Config::pose_cov_drift_trans)
      .def_readwrite("pose_cov_drift_roll", &LIO::Config::pose_cov_drift_roll)
      .def_readwrite("pose_cov_drift_pitch", &LIO::Config::pose_cov_drift_pitch)
      .def_readwrite("pose_cov_drift_yaw", &LIO::Config::pose_cov_drift_yaw)
      .def_readwrite("pose_cov_debug", &LIO::Config::pose_cov_debug)
      .def_readwrite("pose_cov_icp_associations", &LIO::Config::pose_cov_icp_associations)
      .def_readwrite("map_alignment_sector", &LIO::Config::map_alignment_sector)
      .def_readwrite("map_alignment_sector_scale", &LIO::Config::map_alignment_sector_scale)
      .def_readwrite("map_update_min_translation", &LIO::Config::map_update_min_translation)
      .def_readwrite("map_update_min_rotation", &LIO::Config::map_update_min_rotation)
      .def_readwrite("velocity_end_of_interval", &LIO::Config::velocity_end_of_interval)
      .def_readwrite("velocity_filter_gain", &LIO::Config::velocity_filter_gain)
      .def_readwrite("map_update_warmup_scans", &LIO::Config::map_update_warmup_scans);

#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
  py::class_<LIO::ICPDebugInfo>(m, "_ICPDebugInfo")
      .def(py::init<>())
      .def_property_readonly("lidar_time", [](const LIO::ICPDebugInfo& self) { return self.lidar_time.count(); })
      .def_property_readonly("initial_guess",
                              [](const LIO::ICPDebugInfo& self) { return self.initial_guess.matrix(); })
      .def_property_readonly("optimized_pose",
                              [](const LIO::ICPDebugInfo& self) { return self.optimized_pose.matrix(); })
      .def_property_readonly("accepted_pose",
                              [](const LIO::ICPDebugInfo& self) { return self.accepted_pose.matrix(); })
      .def_readonly("accepted", &LIO::ICPDebugInfo::accepted)
      .def_readonly("delta_norm", &LIO::ICPDebugInfo::delta_norm)
      .def_readonly("preprocess_time_ms", &LIO::ICPDebugInfo::preprocess_time_ms)
      .def_readonly("clip_time_ms", &LIO::ICPDebugInfo::clip_time_ms)
      .def_readonly("deskew_time_ms", &LIO::ICPDebugInfo::deskew_time_ms)
      .def_readonly("downsample_time_ms", &LIO::ICPDebugInfo::downsample_time_ms)
      .def_readonly("icp_time_ms", &LIO::ICPDebugInfo::icp_time_ms)
      .def_readonly("map_update_time_ms", &LIO::ICPDebugInfo::map_update_time_ms)
      .def_readonly("decoupled_preprocess_time_ms", &LIO::ICPDebugInfo::decoupled_preprocess_time_ms);
#endif

  // Task 73: the pose covariance terms of the last scan (config.pose_cov). Body frame, right perturbation, [rho; phi]
  // order; the matrices read as numpy arrays. registration_unweighted is filled only with pose_cov_debug.
  py::class_<PoseCovarianceTerms>(m, "_PoseCovarianceTerms")
      .def_readonly("valid", &PoseCovarianceTerms::valid)
      .def_readonly("total", &PoseCovarianceTerms::total)
      .def_readonly("registration", &PoseCovarianceTerms::registration)
      .def_readonly("deskew_imu", &PoseCovarianceTerms::deskew_imu)
      .def_readonly("drift_short", &PoseCovarianceTerms::drift_short)
      .def_readonly("drift_long", &PoseCovarianceTerms::drift_long)
      .def_readonly("drift_short_scans", &PoseCovarianceTerms::drift_short_scans)
      .def_readonly("drift_long_scans", &PoseCovarianceTerms::drift_long_scans)
      .def_readonly("rigidity", &PoseCovarianceTerms::rigidity)
      .def_readonly("information", &PoseCovarianceTerms::information)
      .def_readonly("velocity_sensitivity", &PoseCovarianceTerms::velocity_sensitivity)
      .def_readonly("angular_velocity_sensitivity", &PoseCovarianceTerms::angular_velocity_sensitivity)
      .def_readonly("correspondences", &PoseCovarianceTerms::correspondences)
      .def_readonly("planes", &PoseCovarianceTerms::planes)
      .def_readonly("gaussians", &PoseCovarianceTerms::gaussians)
      .def_readonly("time_ms", &PoseCovarianceTerms::time_ms)
      .def_readonly("registration_unweighted", &PoseCovarianceTerms::registration_unweighted);

  py::class_<LIO>(m, "_LIO")
      .def(py::init<const LIO::Config&>(), "config"_a)
      .def(
          "add_imu_measurement",
          [](LIO& self, const Eigen::Vector3d& accel, const Eigen::Vector3d& gyro, const int64_t time_ns) {
            self.add_imu_measurement(ImuControl{
                .time = Nsec(time_ns),
                .acceleration = accel,
                .angular_velocity = gyro,
            });
          },
          "acceleration"_a, "angular_velocity"_a, "time"_a)
      .def(
          "add_imu_measurement",
          [](LIO& self, const Eigen::Matrix4d& extrinsic_imu2base, const Eigen::Vector3d& accel,
             const Eigen::Vector3d& gyro, const int64_t time_ns) {
            self.add_imu_measurement(Sophus::SE3d(extrinsic_imu2base), ImuControl{
                                                                           .time = Nsec(time_ns),
                                                                           .acceleration = accel,
                                                                           .angular_velocity = gyro,
                                                                       });
          },
          "extrinsic_imu2base"_a, "acceleration"_a, "angular_velocity"_a, "time"_a)
      .def(
          "register_scan",
          [](LIO& self, const std::vector<Eigen::Vector3d>& scan, const std::vector<int64_t>& timestamps_ns) {
            TimestampVector timestamps(timestamps_ns.size());
            std::transform(timestamps_ns.cbegin(), timestamps_ns.cend(), timestamps.begin(),
                           [](const int64_t t) { return Nsec(t); });
            return self.register_scan(scan, timestamps);
          },
          "scan"_a, "timestamps"_a)
      .def(
          "register_scan",
          [](LIO& self, const Eigen::Matrix4d& extrinsic_lidar2base, const std::vector<Eigen::Vector3d>& scan,
             const std::vector<int64_t>& timestamps_ns) {
            TimestampVector timestamps(timestamps_ns.size());
            std::transform(timestamps_ns.cbegin(), timestamps_ns.cend(), timestamps.begin(),
                           [](const int64_t t) { return Nsec(t); });
            return self.register_scan(Sophus::SE3d(extrinsic_lidar2base), scan, timestamps);
          },
          "extrinsic_lidar2base"_a, "scan"_a, "timestamps"_a)
      .def("map_point_cloud", [](LIO& self) {
            std::vector<Eigen::Vector3d> points;
            self.map.pointcloud(points);
            return points;
        })
      .def("pose", [](LIO& self) { return self.lidar_state.pose.matrix(); })
      .def("pose_covariance", [](LIO& self) { return Eigen::Matrix6d(self.lidar_state.pose_covariance); })
      .def_readonly("last_pose_cov", &LIO::last_pose_cov)
      .def("imu_pose", [](LIO& self) { return self.imu_state.pose.matrix(); })
      .def("imu_velocity", [](LIO& self) { return self.imu_state.velocity; })
      .def("imu_time", [](LIO& self) { return self.imu_state.time.count(); })
      .def("poses_with_timestamps",
           [](LIO& self) {
             const size_t n = self.poses_with_timestamps.size();
             std::vector<int64_t> times_ns(n);
             pybind11::array_t<double> poses({n, static_cast<size_t>(7)});
             // https://pybind11.readthedocs.io/en/stable/advanced/pycpp/numpy.html#direct-access
             auto pose_buf = poses.mutable_unchecked<2>();
             for (size_t i = 0; i < n; ++i) {
               const auto& [time, pose] = self.poses_with_timestamps[i];
               times_ns[i] = time.count();
               const Eigen::Vector3d& trans = pose.translation();
               const Eigen::Quaterniond& q = pose.unit_quaternion();
               pose_buf(i, 0) = trans.x();
               pose_buf(i, 1) = trans.y();
               pose_buf(i, 2) = trans.z();
               pose_buf(i, 3) = q.x();
               pose_buf(i, 4) = q.y();
               pose_buf(i, 5) = q.z();
               pose_buf(i, 6) = q.w();
             }
             return pybind11::make_tuple(times_ns, poses);
           })
      .def("covariance_information",
           [](LIO& self) {
             std::vector<visualizeInformation> covs_info;
             self.map.covariance_information(covs_info);
             return covs_info;
           })
      .def_readonly("interval_stats", &LIO::interval_stats)
      .def_readonly("imu_bias", &LIO::imu_bias)
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
      .def_readonly("last_debug_info", &LIO::last_debug_info)
#endif
      ;

  using TPConfig = TimestampProcessingConfig;
  py::class_<TPConfig>(m, "_TimestampProcessingConfig")
      .def(py::init<>())
      .def_readwrite("multiplier_to_seconds", &TPConfig::multiplier_to_seconds)
      .def_readwrite("force_absolute", &TPConfig::force_absolute)
      .def_readwrite("force_relative", &TPConfig::force_relative);

  m.def(
      "_process_timestamps",
      [](const std::vector<double>& raw_ts, const int64_t header_stamp_ns, const TPConfig& config) {
        const auto& [begin, end, abs_ts] = process_timestamps(raw_ts, Nsec(header_stamp_ns), config);
        std::vector<int64_t> abs_ts_ns(abs_ts.size());
        std::transform(abs_ts.cbegin(), abs_ts.cend(), abs_ts_ns.begin(), [](const Nsec t) { return t.count(); });
        return std::make_tuple(begin.count(), end.count(), std::move(abs_ts_ns));
      },
      "raw_timestamps"_a, "header_stamp"_a, "config"_a);
}
