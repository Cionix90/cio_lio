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

    /** Most azimuth sectors of the L3 sandwich (PoseCovarianceConfig::sectors is clamped to [1, MAX_SECTORS]). */
    constexpr int MAX_SECTORS = 64;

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
        /** Level L2a (TASK.md Task 67): the "real" coherence term of [doc] §2.4, the excess of each cell's current
         *  offset d over its expected scatter. Reads the cells' CoherenceStats (CellModelConfig::track_coherence);
         *  cells without them are skipped. */
        bool coherence_real{false};
        /** Level L2b (TASK.md Task 68): the "map" term (uncertainty of each cell's mean) and the "scan" term (scatter
         *  between the scan means a cell received beyond the spread and noise of their points) of [doc] §2.4. */
        bool coherence_map{false};
        bool coherence_scan{false};
        /** Point noise sigma [m] of the coherence terms: (Sigma_c + sigma^2 I) / m in the real term, sigma^2 sum 1/m_s
         *  in the scan term. The [doc] uses the sigma of H0 (5 cm); Task 67 also evaluated 1 cm. */
        double coherence_sigma{0.05};
        /** nu: weight of the prior V0 in V_hat_c = (B_c + nu V0 I) / (K - 1 + nu). */
        double coherence_prior_weight{2.0};
        /** Cells that have seen at least this many scans give V0, the median of their dispersion. */
        int coherence_mature_scans{10};
        /** Level L3 (TASK.md Task 70): the sector sandwich of [doc] §2.3, errors shared by the points of an azimuth
         *  sector. */
        bool sandwich{false};
        /** Azimuth sectors of the sandwich, in [1, MAX_SECTORS]. */
        int sectors{16};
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
        /** inv_cap(H0) without the robust weight w_i, to measure whether the weight belongs in H0. */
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
        /** L2a: Sigma_real = H^-1 (sum_c G_c V_c G_c^T) H^-1, with G_c = sum_{i in c} w_i J_i^T Omega_c
         *  (cellPoseSensitivity) and V_c = [d d^T - (Sigma_c + sigma^2 I) / m - V_hat_c / K]_+ (sigma:
         *  PoseCovarianceConfig::coherence_sigma): d is the mean of the
         *  m keypoints the cell receives minus the cell's mean, K its scans, V_hat_c = (B_c + nu V0 I) / (K - 1 + nu)
         *  and V0 the median over the scan's mature cells of n^T B_c n / (K - 1) (planes) or tr B_c / (3 (K - 1))
         *  (gaussians) ([doc] §2.4). */
        Eigen::Matrix6d coherence_real{Eigen::Matrix6d::Zero()};
        /** L2b: Sigma_map with V_c = V_hat_c / K, and Sigma_scan with V_c = [V_hat_c - (N_c + sigma^2 sum_s 1/m_s I)
         *  / K]_+, N_c = sum_s Sigma_s / m_s (CoherenceStats::sampling), propagated as Sigma_real ([doc] §2.4). */
        Eigen::Matrix6d coherence_map{Eigen::Matrix6d::Zero()};
        Eigen::Matrix6d coherence_scan{Eigen::Matrix6d::Zero()};
        /** V0 of the scan [m^2] (0 without mature cells). */
        double coherence_prior{0.0};
        /** Cells with statistics the keypoints fell in; those giving V0; those with a non-zero V_c in the real and
         *  in the scan term. */
        int coherence_cells{0};
        int coherence_mature{0};
        int coherence_excess{0};
        int coherence_scan_excess{0};
        /** Wall-clock time of the coherence terms after the pass over the keypoints [ms], part of time_ms. */
        double coherence_time_ms{0.0};
        /** L3: Delta Sigma_sand = [Sigma_reg M_sec Sigma_reg - Sigma_reg]_+ (sandwichExcess), with M_sec = sum_s g_s g_s^T,
         *  g_s = sum_{i in s} g_i the score of azimuth sector s (azimuthSector) and g_i = w_i J_i^T O_i r_i: O_i the
         *  point's information in H0 and r_i = x_i - mu_c its residual ([doc] §2.3). Errors that move the points of a
         *  sector together (ring calibration, timing, map inconsistencies larger than a cell) make M_sec exceed H0;
         *  white noise of the H0 model makes M_sec equal to H0 on average. */
        Eigen::Matrix6d sandwich{Eigen::Matrix6d::Zero()};
        Eigen::Matrix6d sector_outer{Eigen::Matrix6d::Zero()};
        /** M_pt = sum_i g_i g_i^T, one point per sector: compared with H0, how well the H0 model explains the size of
         *  the residuals (diagnostic). */
        Eigen::Matrix6d point_outer{Eigen::Matrix6d::Zero()};
        /** g_s, one column per sector. */
        Eigen::Matrix<double, 6, Eigen::Dynamic> sector_scores;
        /** Sectors with at least one correspondence. */
        int sectors_used{0};
        /** Wall-clock time of the sandwich after the pass over the keypoints [ms], part of time_ms. */
        double sandwich_time_ms{0.0};
        /** L5 (TASK.md Task 72): drift covariances Q_k^(D) of the short and long windows (PoseCovWindow), filled by
         *  the LIO after the scan's covariance; zero when the windows are off. */
        Eigen::Matrix6d drift_short{Eigen::Matrix6d::Zero()};
        Eigen::Matrix6d drift_long{Eigen::Matrix6d::Zero()};
        /** Scans in each window (D + 1 once full). */
        int drift_short_scans{0};
        int drift_long_scans{0};
        /** Wall-clock time of the two window updates [ms], not part of time_ms. */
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

    /** [A]_+ = sum_j max(lambda_j, 0) u_j u_j^T for the symmetric A = U diag(lambda_j) U^T. */
    Eigen::Matrix3d positivePart(const Eigen::Matrix3d& symmetric);

    /** G_c = sum_{i in c} w_i J_i^T Omega_c for the keypoints p_i (body frame) associated with a cell of information
     *  Omega_c (world frame), at a pose of rotation R: [s W; hat(q) W] R^T, with W = R^T Omega_c R, s = sum_i w_i
     *  and q = sum_i w_i p_i. H^-1 G_c is the shift of the registered pose per world-frame shift of the cell's
     *  mean ([doc] §2.4). */
    Eigen::Matrix<double, 6, 3> cellPoseSensitivity(const Eigen::Matrix3d& rotation, const Eigen::Matrix3d& information,
                                                    double weight_sum, const Eigen::Vector3d& weighted_point_sum);

    /** Azimuth sector of a body-frame point among sectors: floor((atan2(y, x) + pi) / (2 pi) sectors), in
     *  [0, sectors). The sectors nest exactly: with sectors = 2^j S, a point's sector among S is its sector divided
     *  by 2^j. */
    int azimuthSector(const Eigen::Vector3d& point, int sectors);

    /** [Sigma M Sigma - Sigma]_+ for the registration covariance Sigma and the outer product of the scores M
     *  ([doc] §2.3), positive part by eigen-decomposition. */
    Eigen::Matrix6d sandwichExcess(const Eigen::Matrix6d& registration, const Eigen::Matrix6d& score_outer);

    /** Drift covariance over the last D scans, L5 ([doc] §2.8): every scan moves the map by its own uncertainty,
     *  with independent increments, so for the poses T_m and covariances Sigma_m (body frame, right perturbation)
     *  Q_k^(D) = sum_{m=k-D}^{k} Ad(T_mk^-1) Sigma_m Ad(T_mk^-1)^T, T_mk = T_m^-1 T_k, in the body frame of scan k.
     *  For D = 1 it is the covariance of the relative pose of two consecutive scans.
     *
     *  Updated by increment and decrement, Q <- A Q A^T + Sigma_k - A' Sigma_{k-D-1} A'^T with
     *  A = Ad(T_{k-1,k}^-1) and A' = Ad(T_{k-D-1,k}^-1), on a ring buffer of the last D + 1 (pose, Sigma); the sum
     *  is recomputed from the buffer every D scans, and whenever the term leaving the window outweighs what stays
     *  (a scan that was not registered carries pose_cov_cap I), which would otherwise cancel digits. */
    class PoseCovWindow
    {
        public:
            /** D scans before the newest one; D <= 0 keeps the window off. */
            explicit PoseCovWindow(int scans);
            /** The next scan's pose (world from body) and covariance. */
            void add(const Sophus::SE3d& pose, const Eigen::Matrix6d& covariance);
            /** Q_k^(D) of the newest scan, over the scans received so far while fewer than D + 1. */
            const Eigen::Matrix6d& covariance() const { return m_window; }
            int scans() const { return m_scans; }
            /** Scans in the window, at most D + 1. */
            int size() const { return m_size; }
        private:
            void recompute();
            int m_scans;
            std::vector<Sophus::SE3d> m_poses;
            std::vector<Eigen::Matrix6d> m_covariances;
            int m_newest{-1};
            int m_size{0};
            int m_since_recompute{0};
            Eigen::Matrix6d m_window{Eigen::Matrix6d::Zero()};
    };

    /** One pass over the keypoints (body frame, deskewed) at the converged pose, with the ICP's correspondence
     *  search, against the map before it receives the scan. keypoint_times (t_i - t_end <= 0, seconds, one per
     *  keypoint) and imu are only read for the L1 term (config.deskew_imu). The L2 terms group the keypoints by
     *  the cell the same search associates them with; the L3 sandwich by the azimuth sector of the body-frame
     *  keypoint. */
    PoseCovarianceTerms computePoseCovariance(
        const cio_lio::map::Vector3dVector& keypoints,
        const std::vector<double>& keypoint_times,
        const ScanImuStatistics& imu,
        const cio_lio::map::BonxaiLocalMap<cio_lio::map::CovarianceInformedCell>& map,
        const Sophus::SE3d& pose,
        const PoseCovarianceConfig& config);

} // namespace cio_lio::core
