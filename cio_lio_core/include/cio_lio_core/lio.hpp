#pragma once
#include "cio_lio_map/bonxai_local_map.hpp"
#include "cio_lio_map/voxel_cell.hpp"
#include "cio_lio_map/covariance_informed_cell.hpp"
#include "cio_lio_map/hierarchical_voxel_index.hpp"
#include "cio_lio_map/sort_based_voxel_downsampler.hpp"
#include "cio_lio_map/util.hpp"
#include "cio_lio_map/voxel_gaussian_aggregator.hpp"
#include <optional>
namespace cio_lio::core  {
    using cio_lio::map::BonxaiLocalMap;
    using cio_lio::map::CovarianceInformedCell;
    using cio_lio::map::GRAVITY_MAG;
    using cio_lio::map::gravity;
    using cio_lio::map::HierarchicalPreprocessResult;
    using cio_lio::map::HierarchicalScanIndexer;
    using cio_lio::map::ImuBias;
    using cio_lio::map::ImuControl;
    using cio_lio::map::IntervalStats;
    using cio_lio::map::localMapConfiguration;
    using cio_lio::map::Nsec;
    using cio_lio::map::ReduceStrategy;
    using cio_lio::map::SortBasedVoxelDownsampler;
    using cio_lio::map::square;
    using cio_lio::map::State;
    using cio_lio::map::TimestampVector;
    using cio_lio::map::to_seconds;
    using cio_lio::map::Vector3dVector;
    using cio_lio::map::visualizeInformation;
    using cio_lio::map::VoxelGaussian;
    using cio_lio::map::VoxelGaussianAggregator;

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
         *  clip/downsample. Default true (Task 32): deskewing points that downsampling then discards
         *  is pure waste -- Task 30 measured no RPE regression and a ~52% preprocess-time reduction
         *  from this reordering (glim does the reordered version too). Set false to restore the old
         *  deskew-first order. */
        bool downsample_before_deskew = true;

        /** Task 30, Option 2: bucket per-point timestamps within this epsilon (s) before computing the
         *  relative deskewing pose, so the expensive per-point Lie-group exponential map is evaluated
         *  once per bucket instead of once per point. 0.0 disables bucketing (the original per-point
         *  behavior). Default 0.001s (Task 32): picked via a 3-way pilot on InnerCity1 comparing 0.0/
         *  0.001/0.005 on top of the new downsample_before_deskew=true default -- 0.001 and 0.005 gave
         *  essentially the same deskew_time_ms reduction (~1.75ms -> ~0.65ms mean) but 0.005 showed
         *  roughly double the frame-RPE std (0.019 vs 0.009), so the smaller, equally effective value
         *  was chosen. */
        double deskew_time_bucket_eps = 0.001;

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

        /** Selects ReduceStrategy::FirstWins (keep whichever point is encountered first per voxel)
         *  instead of ClosestToCenter (keep the point closest to the voxel center) for whichever
         *  downsampler is actually in use -- the plain hash-map based voxel_down_sample (used when
         *  neither use_sort_based_downsampler nor use_hierarchical_voxel_sizes is set), the
         *  sort-based one, or the hierarchical indexer's base pass, all honor this flag as of Task
         *  32 (previously it had no effect on the hash-map path). FirstWins skips the per-point
         *  distance computation entirely, and -- under Config::downsample_before_deskew -- also
         *  avoids relying on "distance to voxel center" computed in the raw, still-skewed scan
         *  frame, where that distance isn't necessarily meaningful once the surviving point is
         *  later deskewed (see Task 32's follow-up investigation for the motivating case: this was
         *  found while explaining why align/ICP time increased after downsample_before_deskew
         *  became the default). For use_hierarchical_voxel_sizes specifically, FirstWins is also
         *  recommended for a second, independent reason: it composes exactly across the voxel
         *  hierarchy (bit-identical to a flat single-pass FirstWins at ICP resolution), while
         *  ClosestToCenter does not (see HierarchicalScanIndexer's class doc comment). */
        bool use_first_wins_reduce = true;

        /** Per-scan Gaussian map input: instead of feeding the map one representative point per
         *  voxel (the ICP keypoints), compute one VoxelGaussian (mean, covariance, count) per
         *  occupied scan-voxel from the dense, pre-downsample filtered_frame, transform the
         *  resulting Gaussian as a single unit into map frame, and merge it directly into the
         *  corresponding map cell (BonxaiLocalMap::update_with_gaussians()). Does not affect ICP:
         *  keypoints are computed exactly as before and used unchanged for registration, this only
         *  changes what update()s the map afterwards. No effect when downsample_before_deskew is
         *  set, since filtered_frame is then identical to keypoints (already ~1 point/voxel,
         *  nothing left to aggregate).
         *
         *  NOT a performance optimization, measured: map_input (keypoints) was already ~1
         *  representative point per occupied voxel *before* this flag existed, so the number of
         *  items reaching BonxaiLocalMap::update()/update_with_gaussians() is the same either way --
         *  this flag changes what each item *represents* (a full per-voxel Gaussian instead of one
         *  point), not how many there are. The Gaussian pass itself (a full Welford
         *  mean/covariance-sum reduction over every point in filtered_frame, ~10-20x denser than
         *  keypoints) costs real, measured time on top of downsampling, not instead of it -- pilot
         *  benchmark on InnerCity1 (see reports/map_update_batching.md) measured
         *  gaussian_aggregation_time_ms ~5.9ms/scan against only a ~1.8% map_update_time_ms
         *  reduction, i.e. a net increase in total per-scan cost. The actual value proposition is
         *  map *quality* -- every cell's mean/covariance reflects the full local point density
         *  instead of a single representative sample -- not speed. Enable only if that accuracy
         *  trade-off is wanted; do not enable expecting a computational cost reduction.
         *
         *  Accuracy trade-off, separately: voxel membership is decided in the scan's own frame,
         *  before the Gaussian is transformed as a unit -- an axis-aligned voxel grid isn't
         *  rotation-invariant (nor invariant to a translation that isn't an exact multiple of
         *  voxel_size), so this only exactly reproduces per-point map insertion at pose == identity.
         *  For the small pose deltas ICP produces scan-to-scan the discrepancy is small in practice
         *  (see BonxaiLocalMap::update_with_gaussians()'s doc comment), but this is deliberately not
         *  the same thing glim's own GaussianVoxel accumulation does (it transforms every point
         *  individually before binning by voxel, specifically to avoid this issue -- see the
         *  project plan's research notes). Default off. */
        bool use_per_scan_gaussian_map_input = false;

        /** Hierarchical voxel sizing: expresses voxel_size (map) and scan_voxel_size (ICP
         *  downsampling) as independent integer multiples of a finer preprocess_voxel_size (see
         *  that field, map_voxel_multiplier, icp_voxel_multiplier below), and replaces both of the
         *  existing full per-scan passes -- downsample_scan()/SortBasedVoxelDownsampler (ICP
         *  keypoints) and VoxelGaussianAggregator::compute() (map-input Gaussians, under
         *  use_per_scan_gaussian_map_input) -- with a single shared base pass over filtered_frame
         *  at preprocess resolution, plus two cheap regroups over the (much smaller) per-preprocess-
         *  voxel output that derive the ICP keypoints and the map-input Gaussians respectively
         *  (see HierarchicalScanIndexer). This exists because a benchmark found
         *  use_per_scan_gaussian_map_input's Gaussian pass costs far more than it saves precisely
         *  because it duplicates work the (separate) downsampling pass already does over the same
         *  points -- this flag removes that duplication instead of paying for it twice.
         *
         *  Takes precedence over, and makes redundant, use_sort_based_downsampler and
         *  use_per_scan_gaussian_map_input when set (those two flags describe exactly the
         *  two-separate-passes behavior this one replaces) -- set this flag alone, do not combine
         *  it with either of those.
         *
         *  Entirely scan-frame, no new rotation caveat: the base pass and both regroups happen
         *  before any pose transform, on nested axis-aligned grids sharing the same origin --
         *  exactly related by integer floor-division regardless of frame, unlike a rotation across
         *  frames. The existing rotation-approximation caveat on transforming a Gaussian as a unit
         *  (see use_per_scan_gaussian_map_input's own doc comment / BonxaiLocalMap::
         *  update_with_gaussians()) still applies, unchanged, at the final map-insertion step.
         *
         *  ReduceStrategy asymmetry (see HierarchicalScanIndexer's class doc comment for the full
         *  argument): FirstWins composes exactly across the hierarchy (bit-identical to a flat
         *  single-pass FirstWins at ICP resolution); ClosestToCenter does not (still a real
         *  observed point, but not guaranteed the same one a flat pass would pick). FirstWins is
         *  therefore the recommended strategy for this path specifically. Default off. */
        bool use_hierarchical_voxel_sizes = false;

        /** Only meaningful when use_hierarchical_voxel_sizes is set. The finest voxel resolution,
         *  at which the single shared base pass (Welford aggregation + representative-point
         *  selection) runs over filtered_frame. voxel_size and scan_voxel_size become derived
         *  quantities (see map_voxel_multiplier/icp_voxel_multiplier, effective_voxel_size(),
         *  effective_scan_voxel_size()) instead of independent values. */
        double preprocess_voxel_size = 1.0;

        /** Only meaningful when use_hierarchical_voxel_sizes is set. voxel_size (the map's own
         *  Bonxai grid resolution) becomes preprocess_voxel_size * map_voxel_multiplier. Must be a
         *  positive integer. See effective_voxel_size(). */
        int map_voxel_multiplier = 1;

        /** Only meaningful when use_hierarchical_voxel_sizes is set. scan_voxel_size (the ICP
         *  keypoint downsampling resolution) becomes preprocess_voxel_size * icp_voxel_multiplier.
         *  Must be a positive integer, independent of map_voxel_multiplier -- one is not required
         *  to be a multiple of the other, both are independently derived from
         *  preprocess_voxel_size. See effective_scan_voxel_size(). */
        int icp_voxel_multiplier = 1;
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
    /** Wall-clock time spent computing per-scan-voxel Gaussians from filtered_frame
     *  (VoxelGaussianAggregator::compute()), only non-zero when config.use_per_scan_gaussian_map_input
     *  is set -- otherwise 0.0. Not included in downsample_time_ms/preprocess_time_ms: it happens
     *  alongside downsampling, not instead of it (both consume filtered_frame independently).
     *  Investigation-only. */
    double gaussian_aggregation_time_ms = 0.0;
    /** Wall-clock time spent in HierarchicalScanIndexer::compute() (base pass + both regroups),
     *  only non-zero when config.use_hierarchical_voxel_sizes is set -- otherwise 0.0. Replaces
     *  downsample_time_ms and gaussian_aggregation_time_ms on that path (both stay 0.0 then, since
     *  neither downsample_scan() nor VoxelGaussianAggregator::compute() run). Investigation-only. */
    double hierarchical_preprocess_time_ms = 0.0;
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

  /** Only constructed when config.use_per_scan_gaussian_map_input is set. Owns its own reusable
   *  scratch buffers, so it must persist across calls rather than being constructed per-scan. */
  std::optional<VoxelGaussianAggregator> _gaussian_aggregator;

  /** Only constructed when config.use_hierarchical_voxel_sizes is set. Owns its own reusable
   *  scratch buffers, so it must persist across calls rather than being constructed per-scan. */
  std::optional<HierarchicalScanIndexer> _hierarchical_indexer;
    };

  /** Returns config.voxel_size unchanged when config.use_hierarchical_voxel_sizes is false;
   *  otherwise returns config.preprocess_voxel_size * config.map_voxel_multiplier. Used at map
   *  construction time (LIO::LIO()), the only call site that reads voxel_size. */
  double effective_voxel_size(const LIO::Config& config);

  /** Returns config.scan_voxel_size unchanged when neither config.use_power_of_two_scan_voxel_size
   *  nor config.use_hierarchical_voxel_sizes is set; otherwise returns config.voxel_size scaled by
   *  the power-of-two ratio config.scan_voxel_log2_step encodes (see LIO::Config::
   *  scan_voxel_log2_step's doc comment for the exact sign convention), or
   *  config.preprocess_voxel_size * config.icp_voxel_multiplier if use_hierarchical_voxel_sizes is
   *  set (which takes precedence if both flags are set -- see use_hierarchical_voxel_sizes's doc
   *  comment). */
  double effective_scan_voxel_size(const LIO::Config& config);
} // namespace cio_lio::core