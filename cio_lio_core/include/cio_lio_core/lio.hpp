#pragma once
#include "cio_lio_map/bonxai_local_map.hpp"
#include "cio_lio_map/voxel_cell.hpp"
#include "cio_lio_map/covariance_informed_cell.hpp"
#include "cio_lio_map/sort_based_voxel_downsampler.hpp"
#include "cio_lio_map/util.hpp"
#include <optional>
namespace cio_lio::core  {
    using cio_lio::map::BonxaiLocalMap;
    using cio_lio::map::CovarianceInformedCell;
    using cio_lio::map::GRAVITY_MAG;
    using cio_lio::map::gravity;
    using cio_lio::map::ImuBias;
    using cio_lio::map::ImuControl;
    using cio_lio::map::IntervalStats;
    using cio_lio::map::localMapConfiguration;
    using cio_lio::map::Nsec;
    using cio_lio::map::SortBasedVoxelDownsampler;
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

        /** Max distance for correspondences (m). */
        double max_correspondence_distance = 0.5;

        /** Thread count for data association (0 = automatic). */
        int max_num_threads = 0;

        /** Enable initialization phase. */
        bool initialization_phase = false;

        /** Maximum expected jerk (m/s³). */
        double max_expected_jerk = 3;

        /** Minimum weight for orientation regularization. */
        double min_beta = 200;

        /** Restrict ICP correspondence search to the query point's own cell instead of the surrounding 27. */
        bool single_cell_search = true;

        /** Maximum allowed translation delta from the ICP prior before rejecting the update. */
        double max_pose_delta = 1.0;

        /** Task 30, Option 1: run range-clip + voxel-downsample on the raw scan first, then deskew only
         *  the surviving downsampled points, instead of deskewing the full-resolution scan before
         *  clip/downsample (the default, glim does the reordered version). */
        bool downsample_before_deskew = false;

        /** Task 30, Option 2: bucket per-point timestamps within this epsilon (s) before computing the
         *  relative deskewing pose, so the expensive per-point Lie-group exponential map is evaluated
         *  once per bucket instead of once per point. 0.0 (default) disables bucketing, i.e. the
         *  original per-point behavior. */
        double deskew_time_bucket_eps = 0.0;

        /** Task 30, Option 3 / Task 21: use the parallel sort-based voxel downsampler
         *  (SortBasedVoxelDownsampler) instead of the single-threaded hash-map based voxel_down_sample
         *  for scan downsampling. Same "closest point to voxel center" semantics either way. */
        bool use_sort_based_downsampler = false;

        /** Sort-based batched map insertion: packs a 63-bit key per point at the map's own
         *  voxel_size, sorts, then does one Bonxai accessor lookup per unique cell touched instead
         *  of one per point (see BonxaiLocalMap::add_points_sorted()). Default off, preserves the
         *  existing per-point insertion behavior. */
        bool use_sort_based_map_update = false;

        /** Express scan_voxel_size as a power-of-two ratio of voxel_size instead of an independent
         *  value -- see scan_voxel_log2_step. Default off, preserves scan_voxel_size as configured. */
        bool use_power_of_two_scan_voxel_size = false;

        /** Only meaningful when use_power_of_two_scan_voxel_size is set. The effective scan voxel
         *  size becomes voxel_size / 2^step for step >= 0 (finer than the map's own voxel_size), or
         *  voxel_size * 2^|step| for step < 0 (coarser). step = 0 means the same size as voxel_size.
         *  See effective_scan_voxel_size(). */
        int scan_voxel_log2_step = 0;

        /** Only meaningful when use_sort_based_downsampler is also set: use
         *  SortBasedVoxelDownsampler::ReduceStrategy::FirstWins (keep whichever point is encountered
         *  first per voxel) instead of ClosestToCenter (keep the point closest to the voxel center),
         *  skipping the per-point distance computation entirely. No effect on the hash-map based
         *  voxel_down_sample path (used when use_sort_based_downsampler is false), which has no
         *  notion of reduce strategy. */
        bool use_first_wins_reduce = false;
    };
    /** Configuration parameters. */
  Config config;

  /** Local map. */
  BonxaiLocalMap<CovarianceInformedCell> map;

  /** Current LiDAR state estimate. */
  State lidar_state;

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
  };

  std::optional<ICPDebugInfo> last_debug_info;
#endif

  /** IMU bias estimates when initialization is enabled. */
  ImuBias imu_bias;

  /** Mean body acceleration estimate. */
  Eigen::Vector3d mean_body_acceleration = Eigen::Vector3d::Zero();

  /** Covariance of body acceleration estimate. */
  Eigen::Matrix3d body_acceleration_covariance = Eigen::Matrix3d::Identity();

  /** IMU measurement statistics since last LiDAR frame. */
  IntervalStats interval_stats;

  explicit LIO(const Config& config_);

  /** Add an IMU measurement expressed in the base frame. */
  void add_imu_measurement(const ImuControl& base_imu);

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

  /** Average body acceleration and angular velocity over the IMU interval, with init-phase and no-IMU fallbacks. */
  std::pair<Eigen::Vector3d, Eigen::Vector3d> motion_priors_from_imu(const Nsec current_lidar_time);

  /** True if odometry initialization has been completed. */
  bool _initialized = false;

  /** Timestamp of the most recent real IMU measurement. */
  Nsec _last_real_imu_time{0};

  /** Angular velocity of last true IMU measurement expressed in base frame. */
  Eigen::Vector3d _last_real_base_imu_ang_vel = Eigen::Vector3d::Zero();

  /** Only constructed when config.use_sort_based_downsampler is set (Task 30, Option 3). Owns its own
   *  reusable scratch buffers, so it must persist across calls rather than being constructed per-scan. */
  std::optional<SortBasedVoxelDownsampler> _sort_based_downsampler;
    };

  /** Returns config.scan_voxel_size unchanged when config.use_power_of_two_scan_voxel_size is false;
   *  otherwise returns config.voxel_size scaled by the power-of-two ratio config.scan_voxel_log2_step
   *  encodes (see LIO::Config::scan_voxel_log2_step's doc comment for the exact sign convention). */
  double effective_scan_voxel_size(const LIO::Config& config);
} // namespace cio_lio::core