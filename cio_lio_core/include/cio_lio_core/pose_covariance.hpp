// MIT License
//
// Copyright (c) 2026 Jacopo Cioni.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include "cio_lio_map/bonxai_local_map.hpp"
#include "cio_lio_map/covariance_informed_cell.hpp"
#include "cio_lio_map/util.hpp"

#include <Eigen/Core>
#include <sophus/se3.hpp>

#include <vector>

// Per-scan covariance of the registered pose (TASK.md, Tasks 65-73; the math is in
// benchmark/covariance/Covarianza_livelli_e_piano.md, "[doc]" below). The pose is perturbed on the right,
// T Exp(xi) with xi = [rho; phi] (Sophus order), so every covariance here is in the body frame of the scan.
namespace cio_lio::core {

    /** Noise of the IMU-driven deskew ([doc] §2.5), level L1 (TASK.md Task 66). */
    struct DeskewNoise
    {
        // Defaults calibrated on Odyssey InnerCity1, the development sequence (TASK.md Task 66). The covariances
        // written in the IMU messages are off by more than an order of magnitude (gyro 28x too large,
        // accelerometer 30-60x too small).
        /** Gyroscope white-noise density N_g [rad/s/sqrt(Hz)]: third differences of the 250 Hz samples give
         *  1.9-3.3e-5. */
        double gyro_noise_density{3.5e-5};
        /** Accelerometer white-noise density N_a [m/s^2/sqrt(Hz)]: 0.8-2.2e-3 from third differences, the car's
         *  vibration included. */
        double acc_noise_density{2.0e-3};
        /** Gyroscope bias sigma_bg [rad/s]: only a static start estimates the bias, so it is the whole bias,
         *  1.27e-3 rad/s against the ground truth (1.24e-3 on y). */
        double gyro_bias_sigma{1.3e-3};
        /** Uncertainty of the start-of-scan velocity the deskew integrates from, sigma_v [m/s]. */
        double velocity_sigma{0.05};
        /** Uncertainty of the IMU-LiDAR time offset, sigma_dt [s]. */
        double time_offset_sigma{0.003};
    };

    /** What the deskew of one scan used from the IMU, collected by preprocess() ([doc] §2.5). */
    struct ScanImuStatistics
    {
        /** At least three IMU samples inside the scan's time span. */
        bool valid{false};
        /** Time span of the scan's points, T [s]. */
        double duration{0.0};
        /** alpha: least-squares slope of the angular velocity over the scan [rad/s^2]. */
        Eigen::Vector3d angular_rate_slope{Eigen::Vector3d::Zero()};
        /** Mean specific force over the scan, bias not removed [m/s^2]. */
        Eigen::Vector3d mean_specific_force{Eigen::Vector3d::Zero()};
        /** Accelerometer bias b_a and gravity, to form a = mean_specific_force - b_a + R^T g at the final pose. */
        Eigen::Vector3d accelerometer_bias{Eigen::Vector3d::Zero()};
        Eigen::Vector3d gravity{Eigen::Vector3d::Zero()};
    };

    struct PoseCovarianceConfig
    {
        /** Point noise sigma [m] of the registration model H0 ([doc] §2.1). Separate from the ICP's residual_sigma:
         *  the ICP's information shapes the cost, this one states how much a correspondence actually tells. */
        double sigma{0.05};
        /** Variance given to the directions H0 does not observe, instead of an infinite one ([doc] §2.2). */
        double variance_cap{100.0};
        /** Correspondence gate, the ICP's own. */
        double max_correspondence_distance{1.0};
        /** Level L1: covariance of the pose caused by the IMU errors the deskew propagates ([doc] §2.5). */
        bool deskew_imu{false};
        DeskewNoise deskew_noise;
        // Task 73 kept L0, L1 and the drift windows (L5, PoseCovWindow). The L2 coherence terms of [doc] §2.4
        // (Tasks 67-68) were below the threshold for ~3 ms per scan and a statistics block in every cell; the L3
        // sector sandwich of [doc] §2.3 (Task 70) was left out of the final level by the user. Both were removed.
        /** Diagnostics (Task 73, I4): H0 without the robust weight. Off, the pass keeps only what the scan's
         *  covariance needs; the covariance itself does not change. */
        bool diagnostics{false};
    };

    /** Each term is kept apart so that the levels of [doc] §3 can be rebuilt and compared offline. */
    struct PoseCovarianceTerms
    {
        /** False when the scan was not registered (empty map, rejected ICP) or had no correspondence. */
        bool valid{false};
        /** H = sum_i w_i J_i^T Omega_i J_i, with the ICP's information and robust weight, summed rather than
         *  averaged and without damping, at the converged pose: the rigidity that propagates the later terms. */
        Eigen::Matrix6d rigidity{Eigen::Matrix6d::Zero()};
        /** H0 = sum_i w_i (J_i^T n_i)(J_i^T n_i)^T / (lambda0_i + sigma^2): planes with their full information,
         *  gaussians only along their normal, since their in-plane information comes from the pull towards the
         *  centroid ([doc] §2.1). */
        Eigen::Matrix6d information{Eigen::Matrix6d::Zero()};
        /** inv_cap(H0) ([doc] §2.2). */
        Eigen::Matrix6d registration{Eigen::Matrix6d::Zero()};
        /** inv_cap(H0) without the robust weight w_i, to measure whether the weight belongs in H0 (diagnostics). */
        Eigen::Matrix6d registration_unweighted{Eigen::Matrix6d::Zero()};
        /** L1: Sigma_IMU = M_v Q_v M_v^T + M_w Q_w M_w^T, with M_v = H^-1 B_v, M_w = H^-1 B_w,
         *  B_v = sum_i w_i J_i^T Omega_i R t_i and B_w = sum_i w_i J_i^T Omega_i R (-hat(p_i)) t_i
         *  (t_i <= 0: point time relative to the end of the scan), the pose's sensitivity to an error of the
         *  velocity and of the angular velocity used to deskew ([doc] §2.5). */
        Eigen::Matrix6d deskew_imu{Eigen::Matrix6d::Zero()};
        Eigen::Matrix<double, 6, 3> velocity_sensitivity{Eigen::Matrix<double, 6, 3>::Zero()};
        Eigen::Matrix<double, 6, 3> angular_velocity_sensitivity{Eigen::Matrix<double, 6, 3>::Zero()};
        /** alpha and a = mean specific force - b_a + R^T g of the scan, and its duration T. */
        Eigen::Vector3d angular_rate_slope{Eigen::Vector3d::Zero()};
        Eigen::Vector3d acceleration{Eigen::Vector3d::Zero()};
        double scan_duration{0.0};
        /** L5 (TASK.md Task 72): drift covariances Q_k^(D) of the short and long windows (PoseCovWindow), filled by
         *  the LIO after the scan's covariance; zero when the windows are off. */
        Eigen::Matrix6d drift_short{Eigen::Matrix6d::Zero()};
        Eigen::Matrix6d drift_long{Eigen::Matrix6d::Zero()};
        /** Scans in each window (D + 1 once full). */
        int drift_short_scans{0};
        int drift_long_scans{0};
        /** Wall-clock time of the two window updates [ms], not part of time_ms (diagnostics). */
        double window_time_ms{0.0};
        /** The scan's covariance: the sum of the enabled terms. */
        Eigen::Matrix6d total{Eigen::Matrix6d::Zero()};
        int correspondences{0};
        int planes{0};
        int gaussians{0};
        /** Wall-clock time of computePoseCovariance() [ms]. */
        double time_ms{0.0};
    };

    /** U diag(min(1 / lambda_j, variance_cap)) U^T for the symmetric information = U diag(lambda_j) U^T;
     *  non-positive eigenvalues get variance_cap. */
    Eigen::Matrix6d invertCapped(const Eigen::Matrix6d& information, double variance_cap);

    /** The IMU samples (base frame) whose time lies in [scan_start, scan_end]: least-squares slope of the angular
     *  velocity, mean specific force, plus the accelerometer bias and gravity; valid with at least 3 samples. */
    ScanImuStatistics scanImuStatistics(const std::vector<cio_lio::map::ImuControl>& samples,
                                        cio_lio::map::Nsec scan_start, cio_lio::map::Nsec scan_end,
                                        const Eigen::Vector3d& accelerometer_bias);

    /** Q_v and Q_w of [doc] §2.5 for an acceleration a, an angular-rate slope alpha and a scan duration T. */
    Eigen::Matrix3d velocityNoise(const DeskewNoise& noise, const Eigen::Vector3d& acceleration, double duration);
    Eigen::Matrix3d angularVelocityNoise(const DeskewNoise& noise, const Eigen::Vector3d& angular_rate_slope,
                                         double duration);


    /** Drift covariance over the last D scans, L5 ([doc] §2.8): every scan moves the map by its own uncertainty,
     *  with independent increments, so for the poses T_m and covariances Sigma_m (body frame, right perturbation)
     *  Q_k^(D) = sum_{m=k-D}^{k} Ad(T_mk^-1) Sigma_m Ad(T_mk^-1)^T, T_mk = T_m^-1 T_k, in the body frame of scan k.
     *  For D = 1 it is the covariance of the relative pose of two consecutive scans.
     *
     *  Updated by increment and decrement, Q <- A Q A^T + Sigma_k - A' Sigma_{k-D-1} A'^T with
     *  A = Ad(T_{k-1,k}^-1) and A' = Ad(T_{k-D-1,k}^-1), on a ring buffer of the last D + 1 (pose, Sigma); the sum
     *  is recomputed from the buffer every D scans, and whenever the term leaving the window outweighs what stays
     *  (a scan that was not registered carries the variance cap times I), which would otherwise cancel digits.
     *
     *  Systematic drift (TASK.md Task 75): the independent increments grow as sqrt(D), a bias as D. With
     *  drift_rates (sigma per metre travelled of a body-frame bias b, [translation m/m; rotation rad/m], unknown and
     *  constant over the window, b ~ N(0, diag(drift_rates)^2)) the window adds G Sigma_b G^T, with
     *  G = sum_{m=k-D+1}^{k} Ad(T_mk^-1) ds_m and ds_m = |t_m - t_{m-1}| the length of the increment into scan m
     *  (the oldest scan of the window only anchors it). The rotation part grows with the distance and, through the
     *  adjoint, couples into the translation. G is updated like Q, G <- A G + ds_k I - Ad(T_{k-D,k}^-1) ds_{k-D},
     *  and recomputed with it; zero rates leave the window as without them, bit for bit. */
    class PoseCovWindow
    {
        public:
            /** D scans before the newest one; D <= 0 keeps the window off. */
            explicit PoseCovWindow(int scans, const Eigen::Vector6d& drift_rates = Eigen::Vector6d::Zero());
            /** The next scan's pose (world from body) and covariance. */
            void add(const Sophus::SE3d& pose, const Eigen::Matrix6d& covariance);
            /** Q_k^(D) of the newest scan, over the scans received so far while fewer than D + 1, plus the
             *  systematic drift G Sigma_b G^T when drift_rates are not zero. */
            const Eigen::Matrix6d& covariance() const { return m_window; }
            /** The independent increments alone, sum_m Ad Sigma_m Ad^T. */
            const Eigen::Matrix6d& increments() const { return m_increments; }
            /** G, zero without drift rates. */
            const Eigen::Matrix6d& driftGain() const { return m_drift_gain; }
            int scans() const { return m_scans; }
            /** Scans in the window, at most D + 1. */
            int size() const { return m_size; }
        private:
            void recompute();
            void combine();
            int m_scans;
            Eigen::Vector6d m_drift_variances;
            bool m_drift;
            std::vector<Sophus::SE3d> m_poses;
            std::vector<Eigen::Matrix6d> m_covariances;
            /** ds of each scan: distance from the scan received before it (0 for the first). */
            std::vector<double> m_steps;
            int m_newest{-1};
            int m_size{0};
            int m_since_recompute{0};
            Eigen::Matrix6d m_increments{Eigen::Matrix6d::Zero()};
            Eigen::Matrix6d m_drift_gain{Eigen::Matrix6d::Zero()};
            Eigen::Matrix6d m_window{Eigen::Matrix6d::Zero()};
    };

    /** One pass over the keypoints (body frame, deskewed) at the converged pose, with the ICP's correspondence
     *  search, against the map before it receives the scan. keypoint_times (t_i - t_end <= 0, seconds, one per
     *  keypoint) and imu are only read for the L1 term (config.deskew_imu). With cells (I3, Task 73: one entry
     *  per keypoint, nullptr for none), the keypoints take those cells instead of a new search. */
    PoseCovarianceTerms computePoseCovariance(
        const cio_lio::map::Vector3dVector& keypoints,
        const std::vector<double>& keypoint_times,
        const ScanImuStatistics& imu,
        const cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& map,
        const Sophus::SE3d& pose,
        const PoseCovarianceConfig& config,
        const std::vector<const cio_lio::map::CovarianceInformedCell*>* cells = nullptr);

} // namespace cio_lio::core
