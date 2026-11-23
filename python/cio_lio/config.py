# MIT License
#
# Copyright (c) 2025 Jacopo Cioni.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# TODO: extend the documentation to include pipeline config information, and perhaps the LIO config.
"""
The C++ backend (`cio_lio::core::process_timestamps`) tries to automatically
decide whether a LiDAR timestamp sequence is **absolute** (already aligned to
wall-clock time) or **relative** (offsets that must be shifted by the message
header time). If the data cannot be confidently classified as either, a
`std::runtime_error` is thrown:

.. code-block::

    Runtime Error: TimestampProcessingConfig does not cover this particular
    case of data. Please investigate, modify the config, or open an issue.


When this error occurs, you can potentially adjust the `timestamps` section of your
configuration file to fix the issue. Specifying one of `force_absolute` or `force_relative` should do the trick.

Example (default configuration)
-------------------------------

.. code-block:: yaml

    your other configuration keys here
    timestamps:
      multiplier_to_seconds: 0.0
      force_absolute: false
      force_relative: false

Description of parameters
--------------------------

- ``multiplier_to_seconds``:

    Factor applied to raw timestamp values to convert them to seconds.
    Seconds and nanoseconds are detected automatically when this is 0.0 (default).
    Specify this for any other case.
    For example, if timestamps are in microseconds, use ``1e-6``.

- ``force_absolute``:

    If set, timestamps are always treated as absolute, bypassing heuristics.

- ``force_relative``:

    If set, timestamps are always interpreted as relative to the LiDAR message header time, bypassing heuristics.

.. note::

    First, absolute timestamps are checked for. Then, relative. If the heuristics are still not satisfied, then the above described error is thrown.
"""

from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .cio_lio_core_pybind import (
    _LIOConfig,
    _TimestampProcessingConfig,
)
from .util import error_and_exit


@dataclass
class TimestampConfig:
    multiplier_to_seconds: float = 0.0
    force_absolute: bool = False
    force_relative: bool = False

    def to_pybind(self) -> _TimestampProcessingConfig:
        cfg = _TimestampProcessingConfig()
        for field in fields(self):
            setattr(cfg, field.name, getattr(self, field.name))
        return cfg

    def to_dict(self):
        return asdict(self)


@dataclass
class LIOConfig:
    """
    LIO configuration options.

    Parameters
    ----------
    deskew : bool, default True
        If True, perform scan deskewing.
    max_iterations : int, default 100
        Maximum optimization iterations for scan matching.
    voxel_size : float, default 1.0
        Size of map voxels (meters).
    scan_voxel_size : float, default 1.0
        Size of voxels used to downsample the incoming scan (meters), independent from voxel_size.
    max_points_per_voxel : int, default 20
        Maximum points stored per voxel.
    max_range : float, default 100.0
        Max usable range of lidar (meters).
    min_range : float, default 1.0
        Minimum usable range of lidar (meters).
    convergence_criterion : float, default 1e-5
        Convergence threshold for optimization.
    max_correspondence_distance_multiplier : float, default 1.0
        Max distance for associating points, as a multiplier of the effective ICP resolution
        (preprocess_voxel_size * icp_voxel_multiplier under decoupled downsampling,
        scan_voxel_size otherwise) rather than a fixed value in meters.
    max_num_threads : int, default 0
        Max thread count (0 = autodetect).
    initialization_phase : bool, default False
        Whether to initialize on the first two lidar message.
    single_cell_search : bool, default True
        Restrict ICP correspondence search to the query point's own voxel cell instead of the surrounding 27.
    max_pose_delta : float, default 1.0
        Maximum allowed translation delta from the initial guess before skipping map updates for the current scan.
    deskew_time_bucket_eps : float, default 0.0
        Task 30, Option 2. Bucket per-point timestamps within this epsilon (seconds) before computing
        the relative deskewing pose, so the expensive per-point pose computation runs once per bucket
        instead of once per point. 0.0 (default) disables bucketing.
    use_first_wins_reduce : bool, default False
        Keep whichever point is encountered first per voxel instead of the one closest to the
        voxel center, skipping the per-point distance computation.
    use_decoupled_downsampling : bool, default False
        Expresses scan_voxel_size (ICP keypoint resolution) as an integer multiple of a finer
        preprocess_voxel_size (map resolution), and replaces the separate downsampling passes with
        one shared base pass plus a cheap regroup for ICP. Validated to cut CPU usage by ~68% with
        no localization accuracy penalty (see icp_voxel_multiplier/preprocess_voxel_size below) --
        recommended over the flat single-voxel_size pipeline.
    preprocess_voxel_size : float, default 1.0
        Only used when use_decoupled_downsampling is set. The finest voxel resolution, at which the
        shared base pass runs and which becomes the map's own voxel_size.
    icp_voxel_multiplier : int, default 1
        Only used when use_decoupled_downsampling is set. scan_voxel_size (ICP keypoint resolution)
        becomes preprocess_voxel_size * icp_voxel_multiplier. Must be a positive integer.
    """

    deskew: bool = True
    max_iterations: int = 100
    voxel_size: float = 1.0
    scan_voxel_size: float = 1.0
    max_points_per_voxel: int = 20
    max_range: float = 100.0
    min_range: float = 1.0
    convergence_criterion: float = 1e-5
    max_correspondence_distance_multiplier: float = 1.0
    max_num_threads: int = 0
    initialization_phase: bool = False
    single_cell_search: bool = True
    max_pose_delta: float = 1.0
    deskew_time_bucket_eps: float = 0.0
    use_first_wins_reduce: bool = False
    use_decoupled_downsampling: bool = False
    preprocess_voxel_size: float = 1.0
    icp_voxel_multiplier: int = 1
    # Map A cell model (planes and gaussians), defaults as in map_A_final.yaml; see LIO::Config.
    residual_sigma: float = 0.01
    quad_n_floor: bool = True
    quad_n_cls: float = 0.03
    quad_n_cls_second: float = 0.0
    quad_n_ratio: float = 0.0
    map_all_points: bool = False
    map_scan_weight: bool = True
    map_min_scans: int = 5
    icp_cycle_stop: bool = False
    map_clip_every: int = 1
    quad_n_robust: float = 3.0
    # Pose covariance (TASK.md Task 65), off by default; see LIO::Config.
    pose_cov: bool = False
    pose_cov_sigma: float = 0.05
    pose_cov_cap: float = 100.0
    pose_cov_imu: bool = False
    pose_cov_dt_sigma: float = 0.003
    pose_cov_vel_sigma: float = 0.05
    imu_gyro_noise_density: float = 3.5e-5
    imu_acc_noise_density: float = 2.0e-3
    imu_gyro_bias_sigma: float = 1.3e-3
    pose_cov_windows: bool = False
    pose_cov_window_short: int = 10
    pose_cov_window_long: int = 50
    pose_cov_drift_trans: float = 0.0
    pose_cov_drift_roll: float = 0.0
    pose_cov_drift_pitch: float = 0.0
    pose_cov_drift_yaw: float = 0.0
    pose_cov_debug: bool = False
    pose_cov_icp_associations: bool = False
    map_alignment_sector: bool = False
    map_alignment_sector_scale: float = 1.0
    # Task 83: viewpoint gate on the map update and end-of-interval velocity, off by default.
    map_update_min_translation: float = 0.0
    map_update_min_rotation: float = 0.0
    velocity_end_of_interval: bool = False
    # Task 87: velocity filter gain (1: the registered velocity, no filter) and map warm-up without the viewpoint gate.
    velocity_filter_gain: float = 1.0
    map_update_warmup_scans: int = 0

    def to_pybind(self) -> _LIOConfig:
        cfg = _LIOConfig()
        for field in fields(self):
            setattr(cfg, field.name, getattr(self, field.name))
        return cfg

    def to_dict(self):
        return asdict(self)


@dataclass
class PipelineConfig:
    """
    Configuration for the LIOPipeline, wrapping both LIO- and timestamp-related configs.

    Parameters
    ----------
    lio : dict or LIOConfig
    timestamps : dict or TimestampProcessingConfig
        Configuration for timestamp preprocessing.
    extrinsic_imu2base : np.ndarray[4,4] or None, optional
        Extrinsic transform from IMU frame to base frame.
    extrinsic_lidar2base : np.ndarray[4,4] or None, optional
        Extrinsic transform from lidar frame to base frame.
    viz : bool, default False
        Enable visualization using rerun.
    dump_deskewed_scans : bool, default False
        Save deskewed scans to disk.
    log_dir : Path, default "results"
        Directory to store trajectory results.
    run_name : str, default "cio_lio_run"
        Name of the current run.
    """

    lio: LIOConfig | None = None
    timestamps: TimestampConfig | None = None
    extrinsic_imu2base_quat_xyzw_xyz: list | None = None
    extrinsic_lidar2base_quat_xyzw_xyz: list | None = None
    viz: bool = False
    dump_deskewed_scans: bool = False
    log_dir: Path = Path("results")
    run_name: str | None = None

    def __post_init__(self):
        if self.lio is None:
            self.lio = LIOConfig()
        if self.timestamps is None:
            self.timestamps = TimestampConfig()
        self.log_dir = Path(self.log_dir)

    @classmethod
    def from_dict(cls, args: dict):
        lio_args = args.pop("lio", {})
        ts_args = args.pop("timestamps", {})

        pipeline_args = {}
        for field in fields(cls):
            fname = field.name
            if fname in ("lio", "timestamps"):
                continue
            if fname in args:
                pipeline_args[fname] = args.pop(fname)

        lio_valid_names = [f.name for f in fields(LIOConfig)]
        for arg in args:
            if arg not in lio_valid_names:
                error_and_exit(
                    "Config argument", arg, "is not a valid key. Please remove."
                )
        lio_args.update(args)

        return cls(
            lio=LIOConfig(**lio_args),
            timestamps=TimestampConfig(**ts_args),
            **pipeline_args,
        )

    def to_dict(self):
        res = asdict(self)
        res["log_dir"] = res["log_dir"].as_posix()
        return res
