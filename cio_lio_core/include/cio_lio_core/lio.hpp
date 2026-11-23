#pragma once
#include "cio_lio_map/bonxai_local_map.hpp"
#include "cio_lio_map/voxel_cell.hpp"
#include "cio_lio_map/covariance_informed_cell.hpp"
#include "cio_lio_map/decoupled_voxel_index.hpp"
#include "cio_lio_map/util.hpp"
#include "cio_lio_core/cloud_deskewing.hpp"
#include "cio_lio_core/imu_preintegration.hpp"
#include "cio_lio_core/pose_covariance.hpp"
#include <mutex>
#include <optional>
#include <string>
#include <tbb/task_arena.h>
namespace cio_lio::core  {
    using cio_lio::map::BonxaiLocalMap;
    using cio_lio::map::CovarianceInformedCell;
    using cio_lio::map::DecoupledPreprocessResult;
    using cio_lio::map::DecoupledScanIndexer;
    using cio_lio::map::GRAVITY_MAG;
    using cio_lio::map::gravity;
    using cio_lio::map::ImuBias;
    using cio_lio::map::ImuControl;
    using cio_lio::map::IntervalStats;
    using cio_lio::map::localMapConfiguration;
    using cio_lio::map::Nsec;
    using cio_lio::map::ReduceStrategy;
    using cio_lio::map::square;
    using cio_lio::map::State;
    using cio_lio::map::TimestampVector;
    using cio_lio::map::to_seconds;
    using cio_lio::map::Vector3dVector;
    using cio_lio::map::visualizeInformation;

    class LIO {
    public:
    /** Configuration parameters for odometry. */
    struct Config {
        /** Enable scan deskewing. */
        bool deskew = true;

        /** Maximum number of ICP iterations. */
        size_t max_iterations = 100;

        /** Size of voxel grid (m). */
        double voxel_size = 1.0;

        /** Size of voxel grid used to downsample the incoming scan (m), independent from the map's own voxel_size. */
        double scan_voxel_size = 1.0;

        /** Max points per voxel. */
        unsigned int max_points_per_voxel = 20;

        /** Maximum lidar range (m). */
        double max_range = 100.0;

        /** Minimum lidar range (m). */
        double min_range = 1.0;

        /** ICP convergence threshold. */
        double convergence_criterion = 1e-5;

        /** Follow-up investigation (2026-08-23, user-requested): Levenberg-Marquardt-style fixed
         *  damping added to H's diagonal before each ICP iteration's solve (H += damping * I), applied
         *  alongside the RIGHT (body-frame) perturbation Jacobian fix in
         *  CovarianceInformedCell::get_contribution() -- a plain, unconditional fix for occasional
         *  poorly-conditioned per-iteration systems (e.g. sparse or nearly-planar correspondence
         *  sets). Default kept modest since build_icp_linear_system() returns H already normalized
         *  (averaged) by num_correspondences, not summed -- its diagonal magnitude is a per-point
         *  scale, not an accumulated-over-many-points one. */
        double levenberg_marquardt_damping = 20.0;

        /** Max distance for ICP correspondences, as a multiplier of the *effective* ICP resolution
         *  (effective_scan_voxel_size()) rather than a fixed value in meters. Was a static
         *  max_correspondence_distance (m) before -- that stayed constant regardless of
         *  icp_voxel_multiplier/preprocess_voxel_size, so coarsening the ICP resolution (e.g. via
         *  use_decoupled_downsampling) could shrink this well below the
         *  actual spacing between ICP keypoints, starving ICP of valid correspondences in
         *  sparser/open scenes -- observed directly (2026-08-09 InnerCity1/ForestRoad1/Marketplace1
         *  A/B): fixing the acceptance radius to 0.25 m at icp_voxel_multiplier=4 (effective 1.0 m
         *  resolution) left Marketplace1's APE at 8.88 m with high run-to-run variance (+-7.14 m);
         *  scaling the radius to the resolution (1.0 m, i.e. multiplier=1.0) dropped it to 3.41 m
         *  with far tighter variance, while InnerCity1/ForestRoad1 were unaffected. Default 1.0 (one
         *  full effective-voxel width). */
        double max_correspondence_distance_multiplier = 1.0;

        /** Thread count for data association (0 = automatic). */
        int max_num_threads = 0;

        /** Thread cap for preprocess()'s own parallel work (the decoupled scan indexer, when
         *  active), isolated into a dedicated tbb::task_arena instead of drawing on the same pool
         *  align_and_update()'s ICP parallel_reduce uses. 0 (default) disables the dedicated arena
         *  entirely -- preprocess() runs inline on whatever pool
         *  tbb::global_control(max_num_threads) already set up process-wide, identical to
         *  pre-existing behavior.
         *
         *  Motivation (glim-inspired, Task 39/40 investigation): under Task 34's two-thread
         *  pipelining, preprocess() for scan N+1 can run concurrently with align_and_update() for
         *  scan N on a second thread. Without this flag, both threads' parallel regions draw on the
         *  *same* max_num_threads-capped TBB pool, so enabling a parallel preprocessing stage lets
         *  it directly compete with ICP's own parallel_reduce for
         *  the same worker threads during their overlap window -- measured to cost far more in
         *  align/ICP time than it saves in preprocess time (see
         *  reports/phase_timing_benchmark.md's Task 39 "Follow-up"). glim avoids this by giving its
         *  own preprocessing stage a dedicated, small tbb::task_arena (CloudPreprocessorParams::
         *  num_threads, default 2), structurally unable to compete with the odometry stage's own
         *  (OpenMP, separately-pooled) parallelism. Setting this to a small value (e.g. 2-4) mirrors
         *  that isolation for cio_lio. */
        int preprocess_num_threads = 0;

        /** Enable initialization phase. */
        bool initialization_phase = false;

        /** Restrict ICP correspondence search to the query point's own cell instead of the surrounding 27. */
        bool single_cell_search = true;

        /** Maximum allowed translation delta from the ICP prior before rejecting the update. */
        double max_pose_delta = 1.0;

        /** Task 30, Option 2: bucket per-point timestamps within this epsilon (s) before computing the
         *  relative deskewing pose, so the expensive per-point Lie-group exponential map is evaluated
         *  once per bucket instead of once per point. 0.0 disables bucketing (the original per-point
         *  behavior). Default 0.001s (Task 32): picked via a 3-way pilot on InnerCity1 comparing 0.0/
         *  0.001/0.005 on top of deskew-after-downsample (Task 41: the only ordering, no longer a
         *  choice) -- 0.001 and 0.005 gave essentially the same deskew_time_ms reduction (~1.75ms ->
         *  ~0.65ms mean) but 0.005 showed roughly double the frame-RPE std (0.019 vs 0.009), so the
         *  smaller, equally effective value was chosen. */
        double deskew_time_bucket_eps = 0.001;

        /** Selects ReduceStrategy::FirstWins (keep whichever point is encountered first per voxel)
         *  instead of ClosestToCenter (keep the point closest to the voxel center) for whichever
         *  downsampler is actually in use -- the plain hash-map based voxel_down_sample (used when
         *  use_decoupled_downsampling is off) or the decoupled scan indexer's base pass, both honor
         *  this flag as of Task 32. FirstWins skips the per-point distance computation entirely,
         *  and -- since deskewing always happens after downsampling (Task 41: no longer a choice) --
         *  also avoids relying on "distance to voxel center" computed in the raw, still-skewed scan
         *  frame, where that distance isn't necessarily meaningful once the surviving point is later
         *  deskewed (see Task 32's follow-up investigation for the motivating case: this was found
         *  while explaining why align/ICP time increased after deskew-after-downsample became the
         *  default). For use_decoupled_downsampling specifically, FirstWins is also recommended for
         *  a second, independent reason: it composes exactly across the two-level indexer
         *  (bit-identical to a flat single-pass FirstWins at ICP resolution), while ClosestToCenter
         *  does not (see DecoupledScanIndexer's class doc comment). */
        bool use_first_wins_reduce = true;

        /** The finest voxel resolution, at which DecoupledScanIndexer's shared base pass
         *  (representative-point selection) runs over filtered_frame. Only meaningful when
         *  use_decoupled_downsampling is set. See effective_scan_voxel_size(). */
        double preprocess_voxel_size = 1.0;

        /** Only meaningful when use_decoupled_downsampling is set. scan_voxel_size (the ICP
         *  keypoint downsampling resolution) becomes preprocess_voxel_size * icp_voxel_multiplier.
         *  Must be a positive integer. See effective_scan_voxel_size(). */
        int icp_voxel_multiplier = 1;

        /** Task 44: decouples ICP keypoint resolution from map input resolution in the flat
         *  pipeline. DecoupledScanIndexer runs one shared base pass over filtered_frame at
         *  preprocess_voxel_size, then a cheap regroup to icp_voxel_multiplier resolution for ICP
         *  keypoints; the base pass's own (denser) output feeds the map directly, through
         *  BonxaiLocalMap's existing plain per-point incremental path (map.update()) -- voxel_size
         *  (the map's own Bonxai grid resolution) stays an independent value, exactly as when this
         *  flag is off.
         *
         *  Why this exists (Task 39-46's investigation): with this flag off, one downsampled point
         *  stream feeds *both* ICP and the map (scan_voxel_size determines both at once) -- there is
         *  no way to give the map a genuinely denser input than what ICP consumes without deskewing
         *  the full raw scan (the cost Task 30 eliminated). BonxaiLocalMap::add_points()'s own
         *  incremental Welford loop already handles "several points landing in the same map voxel"
         *  correctly on its own, so no separate Gaussian aggregation step is needed to get that
         *  benefit, only a denser point *stream* reaching it. Validated (2026-08-09, InnerCity1/
         *  ForestRoad1/Marketplace1, preprocess_voxel_size=0.25/icp_voxel_multiplier=4): -68%
         *  cpu_usage_mean vs. the coupled flat pipeline at matching ICP resolution, accuracy within
         *  noise on two of three bags (see max_correspondence_distance_multiplier's doc comment for
         *  the one real accuracy fix this mode needed). This is the recommended flat-pipeline
         *  configuration; default off preserves the simpler single-resolution pipeline for anyone
         *  not tuning for this trade-off. */
        bool use_decoupled_downsampling = false;

        // --- Map A cell model (TASK.md, Tasks 57-59 and 64): planes and gaussians. Defaults are map_A_final.yaml's. ---
        /** Point noise sigma [m], added to the plane's smallest variance or to the gaussian's covariance. */
        double residual_sigma = 0.01;
        /** Plane information 1 / (lambda0 + sigma^2) (true) or 1 / max(lambda0, 1e-6) (false). */
        bool quad_n_floor = true;
        /** Thickness threshold tau [m]: a cell is a gaussian when lambda0 - 1e-4 > tau^2, else a plane. */
        double quad_n_cls = 0.03;
        /** Task 85: > 0, a plane must also have lambda1 - 1e-4 > quad_n_cls_second^2 [m], else it is a gaussian. */
        double quad_n_cls_second = 0.0;
        /** Task 85: > 0, relative rule: a plane must also have lambda1 > quad_n_ratio * lambda0, else it is a gaussian. */
        double quad_n_ratio = 0.0;
        /** After ICP the map receives every deskewed point in [min_range, max_range], not only keypoints. */
        bool map_all_points = false;
        /** The n points a scan puts in one cell weigh min(1, 1/n) each. */
        bool map_scan_weight = true;
        /** Scans a cell must have seen before it is an ICP correspondence. */
        int map_min_scans = 5;
        /** Stop ICP half way through a 2-cycle (two consecutive, nearly opposite steps below 1e-3). */
        bool icp_cycle_stop = false;
        /** Remove far cells every k map updates (approximate, §6.2 #9). */
        int map_clip_every = 1;
        /** > 0: Geman-McClure weight 1 / (1 + m^2 / k^2)^2 with this scale k on the squared Mahalanobis residual
         *  m^2 of each correspondence; 0 disables it. */
        double quad_n_robust = 3.0;

        // --- Pose covariance (TASK.md, Tasks 65-73; benchmark/covariance/Covarianza_livelli_e_piano.md). Off by
        // default; computing it never changes the trajectory. ---
        /** Per-scan pose covariance into lidar_state.pose_covariance and last_pose_cov (level L0: registration). */
        bool pose_cov = false;
        /** Point noise sigma [m] of the registration information H0 (not the ICP's residual_sigma). */
        double pose_cov_sigma = 0.05;
        /** Variance given to the pose directions the scan does not observe. */
        double pose_cov_cap = 100.0;
        /** Level L1 (Task 66): add the covariance of the IMU errors propagated by the deskew. */
        bool pose_cov_imu = false;
        /** IMU-LiDAR time offset sigma [s] of L1. */
        double pose_cov_dt_sigma = 0.003;
        /** Sigma [m/s] of the start-of-scan velocity the deskew integrates from. */
        double pose_cov_vel_sigma = 0.05;
        /** Gyroscope / accelerometer white-noise densities [rad/s/sqrt(Hz)], [m/s^2/sqrt(Hz)] and gyroscope bias
         *  sigma [rad/s] of L1, calibrated on Odyssey InnerCity1 (see DeskewNoise). */
        double imu_gyro_noise_density = 3.5e-5;
        double imu_acc_noise_density = 2.0e-3;
        double imu_gyro_bias_sigma = 1.3e-3;
        // Levels L2 (coherence between scan and cells, Tasks 67-68) and L3 (sector sandwich, Task 70) were removed in
        // Task 73: the final level is L0 + L1 + L5.
        /** Level L5 (Task 72): drift covariances over the last pose_cov_window_short and pose_cov_window_long
         *  scans (last_pose_cov.drift_short / drift_long); they do not change lidar_state.pose_covariance. */
        bool pose_cov_windows = false;
        int pose_cov_window_short = 10;
        int pose_cov_window_long = 50;
        /** Task 75: systematic drift per metre travelled in the L5 windows, the sigma of a body-frame bias unknown
         *  and constant over each window (PoseCovWindow): translation [m/m, isotropic] and roll / pitch / yaw
         *  [rad/m]. Zero keeps the windows as in Task 72. */
        double pose_cov_drift_trans = 0.0;
        double pose_cov_drift_roll = 0.0;
        double pose_cov_drift_pitch = 0.0;
        double pose_cov_drift_yaw = 0.0;
        /** Diagnostics of the pose covariance (Task 73): H0 without the robust weight and the window timer in
         *  last_pose_cov. The covariance itself does not change. */
        bool pose_cov_debug = false;
        /** Pose covariance I3 (Task 73): reuse the cells the ICP's last iteration associated with each keypoint
         *  instead of searching the map again at the final pose. That iteration ran one step before the final pose,
         *  so a point near a cell border may belong to another cell: the covariance changes slightly, the
         *  trajectory not at all. */
        bool pose_cov_icp_associations = false;
        /** Task 81: the cells a registered scan touches also receive the uncertainty of its alignment,
         *  map_alignment_sector_scale^2 times the scan's pose covariance (L0 + L1, needs pose_cov), propagated to
         *  each of its points (BonxaiLocalMap::update() with a covariance): it widens the spread the cell's ICP
         *  information inverts, so the trajectory changes. */
        bool map_alignment_sector = false;
        /** Factor on the sigma of the pose covariance the cells receive (1: the covariance itself). */
        double map_alignment_sector_scale = 1.0;
        /** Task 83: a registered scan enters the map only from a new viewpoint, i.e. if its map pose moved by at least
         *  map_update_min_translation [m] or turned by at least map_update_min_rotation [deg] since the last scan that
         *  entered it (the first scan always enters). At rest the cells otherwise keep receiving the same rings from
         *  the same place and learn the laser cones instead of the surfaces, which holds a sparse LiDAR (16-32 rings)
         *  at its rest pose once the vehicle starts. Zero disables a threshold; both zero (default): every registered
         *  scan enters the map. */
        double map_update_min_translation = 0.0;
        double map_update_min_rotation = 0.0;
        /** Task 87: the first map_update_warmup_scans scans that enter the map do so whatever the viewpoint gate. At a
         *  moving start the estimate believes itself almost still (velocity 0), the gate holds the scans back, the
         *  cells reach map_min_scans only after seconds and until then the ICP has no correspondence (the pose is
         *  the IMU prediction alone). Set it to map_min_scans; 0 (default): the gate applies from the second scan. */
        int map_update_warmup_scans = 0;
        /** Task 83: the velocity of the state, from which the next scan integrates the IMU, is the velocity at the end
         *  of the interval (the registered mean velocity plus the change the IMU integrated from the mean to the end
         *  of the interval) instead of the mean velocity over the interval. With the mean, a prediction the ICP does
         *  not correct follows half of the acceleration. */
        bool velocity_end_of_interval = false;
        /** Task 87: gain K in [0, 1] of a velocity filter. The velocity of the state becomes v_IMU + K (v_reg - v_IMU),
         *  with v_reg the registered velocity (the motion between the last two ICP poses, plus the end-of-interval
         *  offset with velocity_end_of_interval) and v_IMU the IMU prediction of the same velocity (end of the
         *  interval with velocity_end_of_interval, else the mean over it). The registered velocity carries the noise
         *  of two ICP poses into the next scan's initial guess and deskew; with K < 1 the IMU carries part of it.
         *  1 (default): no filter, the registered velocity. */
        double velocity_filter_gain = 1.0;
    };
    /** Configuration parameters. */
  Config config;

  /** Local map. */
  BonxaiLocalMap<CovarianceInformedCell> map;

  /** Current LiDAR state estimate. */
  State lidar_state;

  /** Output of preprocess(), consumed by align_and_update() (Task 34). Carries everything ICP/map-update needs
   *  so the two phases can run on different threads for different (adjacent) scans -- see preprocess()'s and
   *  align_and_update()'s doc comments for the concurrency contract this enables. */
  struct PreprocessedFrame {
    /** True only for the one-time first-scan bootstrap path: the map has already been seeded (if
     *  !initialization_phase) and lidar_state/imu_state/poses_with_timestamps already updated, entirely inside
     *  preprocess(). align_and_update() is then a no-op passthrough for this frame. */
    bool bootstrap = false;
    Nsec current_lidar_time{0};
    Sophus::SE3d initial_guess;
    /** Full-resolution (clipped, deskewed) scan; always returned to the caller as the deskewed/clipped
     *  frame. Under use_decoupled_downsampling, this is DecoupledScanIndexer's denser base-pass output
     *  (fine_points), fed to the map directly; otherwise it's identical to keypoints (Task 41:
     *  deskew-after-downsample is the only ordering, so there's only ever one resolution on that path). */
    Vector3dVector filtered_frame;
    /** ICP correspondence-search keypoints. */
    Vector3dVector keypoints;
    /** Every clipped, deskewed point of the scan -- filled only when config.map_all_points is set. */
    Vector3dVector map_points;
    /** Pose covariance L1 (config.pose_cov_imu): time of each keypoint relative to the end of the scan [s, <= 0],
     *  and what the deskew used from the IMU. */
    std::vector<double> keypoint_times;
    ScanImuStatistics imu_statistics;
    /** Task 83 (config.velocity_end_of_interval): IMU-integrated velocity at the end of the interval minus the mean
     *  velocity of the same IMU prediction, in the convention of State::velocity; zero otherwise. */
    Eigen::Vector3d velocity_end_offset = Eigen::Vector3d::Zero();
    /** Task 87 (config.velocity_filter_gain): the IMU prediction of the state velocity for this interval, in the
     *  convention of State::velocity; meaningful only if has_velocity_prediction (not on the initialization scan). */
    Eigen::Vector3d velocity_prediction = Eigen::Vector3d::Zero();
    bool has_velocity_prediction = false;
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
    double preprocess_time_ms = 0.0;
    double clip_time_ms = 0.0;
    double deskew_time_ms = 0.0;
    double downsample_time_ms = 0.0;
    double decoupled_preprocess_time_ms = 0.0;
    double map_deskew_time_ms = 0.0;
    cio_lio::map::DecoupledPreprocessResult::Timing decoupled_timing;
#endif
  };

#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
  struct ICPDebugInfo {
    Nsec lidar_time{0};
    Sophus::SE3d initial_guess;
    Sophus::SE3d optimized_pose;
    Sophus::SE3d accepted_pose;
    bool accepted = false;
    double delta_norm = 0.0;
    /** Wall-clock time spent deskewing/clipping/downsampling the scan (ms), i.e.
     *  clip_time_ms + deskew_time_ms + downsample_time_ms. Investigation-only, Task 22. */
    double preprocess_time_ms = 0.0;
    /** Wall-clock time spent range-clipping the scan (ms). Investigation-only, Task 30. */
    double clip_time_ms = 0.0;
    /** Wall-clock time spent deskewing the scan (ms). Investigation-only, Task 30. */
    double deskew_time_ms = 0.0;
    /** Wall-clock time spent voxel-downsampling the scan (ms). Investigation-only, Task 30. */
    double downsample_time_ms = 0.0;
    /** Wall-clock time spent in the ICP registration loop (ms). Investigation-only, Task 22. */
    double icp_time_ms = 0.0;
    /** Wall-clock time spent updating the persistent map (add_points + remove_points_far_from_location +
     *  periodic release_unused_memory), i.e. the map.update() call after ICP. Investigation-only. */
    double map_update_time_ms = 0.0;
    /** Wall-clock time spent in DecoupledScanIndexer::compute() (base pass + ICP regroup), only
     *  non-zero when config.use_decoupled_downsampling is set -- otherwise 0.0. Replaces
     *  downsample_time_ms on that path (stays 0.0 then, since downsample_scan() doesn't run).
     *  Investigation-only. */
    double decoupled_preprocess_time_ms = 0.0;
    /** Task 44: how many points actually reached ICP this scan (pre.keypoints.size()) / how many
     *  reached the map (pre.filtered_frame.size()) -- directly comparable to glim's fixed
     *  random_downsample_target budget (see reports/phase_timing_benchmark.md's glim analysis).
     *  Published as plain counts (via Float64, like every other debug topic), not a rate. */
    double keypoints_count = 0.0;
    double filtered_frame_count = 0.0;
    /** Task 58: deskew of every clipped point for the map (map_all_points), part of
     *  decoupled_preprocess_time_ms on the decoupled path. */
    double map_deskew_time_ms = 0.0;
    /** Task 58: ICP iterations this scan. */
    int icp_iterations = 0;
    /** Task 58: phase timing of map.update() (BonxaiLocalMap::lastUpdateTiming()) and map size after it. */
    cio_lio::map::MapUpdateTiming map_timing;
    double map_cell_count = 0.0;
    /** Task 58: steps of DecoupledScanIndexer::compute() (decoupled path only). */
    cio_lio::map::DecoupledPreprocessResult::Timing decoupled_timing;
  };

  std::optional<ICPDebugInfo> last_debug_info;
#endif

  /** Pose covariance terms of the last scan (config.pose_cov). valid is false when the scan was not registered;
   *  lidar_state.pose_covariance then holds pose_cov_cap * I. */
  PoseCovarianceTerms last_pose_cov;

  /** Task 80, diagnostics (cio_lio_bench map_poses:=): when set, the next map update inserts the scan at this pose
   *  instead of the estimated one, and clears it; it is cleared after every scan, whether the map was updated or
   *  not. The estimate, its prediction and the ICP are unchanged, so the map can be built from ground truth while the
   *  LIO keeps estimating (an "oracle" map that does not drift). Empty by default. Single-threaded use only: set it
   *  before register_scan(), with no preprocess() of a later scan running concurrently. */
  std::optional<Sophus::SE3d> map_pose_override;

  /** Task 83, diagnostics: whether the last scan entered the map (false for a scan held back by
   *  map_update_min_translation / map_update_min_rotation or not registered). */
  bool last_scan_mapped = false;

  /** IMU bias estimates when initialization is enabled. */
  ImuBias imu_bias;

  /** IMU measurement statistics since last LiDAR frame. */
  IntervalStats interval_stats;

  explicit LIO(const Config& config_);

  /** Add an IMU measurement expressed in the base frame. */
  void add_imu_measurement(const ImuControl& base_imu);
  /** Start-up attitude and body-frame velocity for a sequence that does not begin at rest; only
   *  effective before the first LiDAR scan. */
  void setInitialState(const Sophus::SO3d& attitude, const Eigen::Vector3d& velocity_body);

  /** Diagnostics only (ThreadedNode's stall watchdog): whether the internal state mutex could be taken right
   *  now. Uses try_lock, so it never blocks; the answer may be stale by the time it is read. */
  bool stateMutexFree();
  /** Diagnostics only: the state mutex's address, to match it against the futex a blocked thread waits on. */
  const void* stateMutexAddress() const { return &_state_mutex; }

  /**
   * Add an IMU measurement expressed in the IMU frame and transform it
   * to the base frame using the given extrinsic calibration.
   * @param extrinsic_imu2base Extrinsic transform from IMU to base frame.
   * @param raw_imu Raw IMU measurement.
   */
  void add_imu_measurement(const Sophus::SE3d& extrinsic_imu2base, const ImuControl& raw_imu);

  /**
   * Register a LiDAR scan, applying deskewing based on the initial motion guess
   * and clipping points beyond valid range.
   * @param scan Input raw point cloud.
   * @param timestamps Absolute timestamps corresponding to each scan point.
   * @return Deskewed and clipped point cloud.
   */
  Vector3dVector register_scan(const Vector3dVector& scan, const TimestampVector& timestamps);

  /**
   * Register a LiDAR scan for which the extrinsic calibration from lidar to base
   * has already been applied.
   * @param extrinsic_lidar2base Extrinsic from lidar to base frame.
   * @param scan Input raw point cloud.
   * @param timestamps Absolute timestamps corresponding to each scan point.
   * @return Deskewed and clipped scan in the original lidar frame.
   */
  Vector3dVector register_scan(const Sophus::SE3d& extrinsic_lidar2base,
                               const Vector3dVector& scan,
                               const TimestampVector& timestamps);

  /**
   * Task 34: first half of register_scan() -- clip/downsample/deskew (or, for the one-time first scan, the full
   * bootstrap path including its own map seeding), without touching the map or committing any pose beyond what
   * bootstrap itself commits. Exists so a caller (e.g. cio_lio_ros::ThreadedNode) can run this on a dedicated
   * worker thread decoupled from align_and_update().
   *
   * Concurrency contract: safe to call preprocess() for scan N+1 concurrently with align_and_update() for scan N
   * from a *different* thread. Not safe to call preprocess() concurrently with itself, or align_and_update()
   * concurrently with itself -- each phase must still be invoked strictly in scan order by a single caller
   * (thread). register_scan() below calls both phases back-to-back on one thread, so it remains fully safe for
   * any single-threaded/synchronous caller (tests, offline determinism, online_imu_rate_node).
   * @param scan Input raw point cloud.
   * @param timestamps Absolute timestamps corresponding to each scan point.
   * @return Preprocessed frame to pass to align_and_update().
   */
  PreprocessedFrame preprocess(const Vector3dVector& scan, const TimestampVector& timestamps);

  /**
   * Task 34: second half of register_scan() -- ICP alignment against the current map (skipped if the map is
   * still empty), pose-delta gating, lidar_state/imu_state/poses_with_timestamps commit, and the map update. A
   * no-op passthrough when pre.bootstrap is true (preprocess() already did everything for that one-time case).
   * See preprocess()'s doc comment for the concurrency contract.
   * @param pre Output of a matching preprocess() call for the same scan.
   * @return Deskewed and clipped point cloud (same value as pre.filtered_frame).
   */
  Vector3dVector align_and_update(const PreprocessedFrame& pre);

  /** Sequence of registered scan poses with corresponding timestamps. */
  std::vector<std::pair<Nsec, Sophus::SE3d>> poses_with_timestamps;

  /** Base-frame state propagated from IMU measurements. Runs ahead of `lidar_state` between scans; reset to the
   *  optimized lidar pose after each successful registration. Used for gravity compensation and for publishing
   *  IMU-rate odometry from the ROS wrapper.
   */
  State imu_state;

private:
  /**
   * Initialize internal odometry state using the given lidar timestamp.
   * @param lidar_time Current lidar timestamp.
   */
  void initialize(const Nsec lidar_time);

  /** First-scan path: stamps state, optionally seeds the map, logs the pose. */
  Vector3dVector bootstrap_first_scan(const Vector3dVector& scan, const Nsec current_lidar_time);

  /** True if odometry initialization has been completed. */
  bool _initialized = false;

  /** Timestamp of the most recent real IMU measurement. */
  Nsec _last_real_imu_time{0};

  /** Angular velocity of last true IMU measurement expressed in base frame. */
  Eigen::Vector3d _last_real_base_imu_ang_vel = Eigen::Vector3d::Zero();

  /** Task 34: guards the scan-to-scan scalar/State members that preprocess()/add_imu_measurement() and
   *  align_and_update() touch from different threads in the pipelined-caller pattern (lidar_state, imu_state,
   *  interval_stats, poses_with_timestamps, last_debug_info) -- held only briefly around those reads/writes,
   *  never around the expensive point-cloud work or ICP/map update, which never touch this state. Never
   *  contended in single-threaded/synchronous use
   *  (tests, offline determinism via register_scan()). Does NOT guard `map` -- align_and_update() is the only
   *  phase that touches it, so no new synchronization is needed there beyond BaseNode::local_map_mutex. */
  std::mutex _state_mutex;

  /** Pose covariance L5 (Task 72): drift windows over the last pose_cov_window_short / _long scans, fed with
   *  lidar_state.pose_covariance under _state_mutex; off (D = 0) unless pose_cov and pose_cov_windows. */
  PoseCovWindow m_drift_short;
  PoseCovWindow m_drift_long;
  /** Pose covariance I3 (Task 73, pose_cov_icp_associations): the cell of each keypoint in the ICP's last
   *  iteration, reused by the covariance pass instead of a new search; kept as a member so its storage is reused. */
  std::vector<const CovarianceInformedCell*> m_icp_cells;
  /** Task 83: map pose of the last scan that entered the map, for the viewpoint gate. */
  std::optional<Sophus::SE3d> m_last_map_pose;
  /** Task 87: scans that entered the map so far, for map_update_warmup_scans. */
  int m_mapped_scans = 0;
  /** Task 83: whether a scan registered at map_pose enters the map under the viewpoint gate. */
  bool newViewpoint(const Sophus::SE3d& map_pose) const;

  /** Task 45: raw IMU samples accumulated since the last LiDAR scan, populated by
   *  add_imu_measurement() alongside interval_stats, replayed by integrate_dense() in
   *  preprocess() to build the dense IMU-rate trajectory for the initial guess and
   *  deskewing. Reset alongside interval_stats at the same point in preprocess(). Never
   *  touched concurrently -- preprocess() is documented as unsafe to call concurrently
   *  with itself, so this persistent scratch member (like _decoupled_indexer below)
   *  needs no separate synchronization beyond that existing contract. */
  ImuSampleBuffer imu_sample_buffer;

  /** Task 45: dense IMU-rate trajectory computed once per scan by preprocess() (via
   *  integrate_dense()), consumed by preprocess_body's relative_pose_at_time functor for
   *  deskewing. Persistent scratch member reused via reset(), same rationale as
   *  imu_sample_buffer above. */
  DenseTrajectoryBuffer dense_traj_buffer;

  /** Only constructed when config.use_decoupled_downsampling is set. Owns its own reusable scratch
   *  buffers, so it must persist across calls rather than being constructed per-scan. */
  std::optional<DecoupledScanIndexer> _decoupled_indexer;

  /** Only constructed when config.preprocess_num_threads > 0 -- see that field's doc comment.
   *  preprocess()'s entire body executes inside this arena's execute() when present, isolating its
   *  own parallel work from the pool align_and_update()'s ICP parallel_reduce draws on. */
  std::optional<tbb::task_arena> _preprocess_arena;
    };

  /** Returns config.voxel_size, unconditionally -- the map's own Bonxai grid resolution is always
   *  an independent value, regardless of use_decoupled_downsampling. Used at map construction time
   *  (LIO::LIO()), the only call site that reads voxel_size. */
  double effective_voxel_size(const LIO::Config& config);

  /** Returns config.scan_voxel_size unchanged when config.use_decoupled_downsampling is false;
   *  otherwise returns config.preprocess_voxel_size * config.icp_voxel_multiplier. */
  double effective_scan_voxel_size(const LIO::Config& config);
} // namespace cio_lio::core