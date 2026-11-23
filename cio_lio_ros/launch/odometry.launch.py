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

from pathlib import Path

import launch_ros.actions
import yaml
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

offline_only_parameters = [
    {
        "name": "bag_path",
        "default": "",
        "description": "[offline only] ROS bag path to process (required)",
        "required": True,
    },
    {
        "name": "skip_to_time",
        "default": "0.0",
        "type": "float",
        "description": "[offline only] Skip to timestamp in the bag (seconds)",
    },
]

configurable_parameters = [
    {
        "name": "imu_topic",
        "default": "",
        "description": "IMU input topic (required)",
        "required": True,
    },
    {
        "name": "lidar_topic",
        "default": "",
        "description": "LiDAR pointcloud topic (required)",
        "required": True,
    },
    {
        "name": "imu_frame",
        "default": "",
        "description": "IMU frame, can be left empty if message frame id is to be used",
    },
    {
        "name": "lidar_frame",
        "default": "",
        "description": "LiDAR frame, can be left empty if message frame id is to be used",
    },
    {
        "name": "base_frame",
        "default": "",
        "description": "Robot base frame, or the frame of estimation for odometry (required)",
        "required": True,
    },
    {
        "name": "odom_frame",
        "default": "odom",
        "description": "Odom frame id, used for publishing the tf from base frame to odom frame",
    },
    {
        "name": "odom_topic",
        "default": "cio_lio/odom",
        "description": "Odometry topic name",
    },
    {
        "name": "invert_odom_tf",
        "default": "False",
        "type": "bool",
        "description": "Invert odometry transform if required so that the base frame is the parent and odom frame is the child in the TF tree",
    },
    {
        "name": "publish_local_map",
        "default": "False",
        "type": "bool",
        "description": "Publish local map",
    },
    {
        "name": "map_topic",
        "default": "cio_lio/local_map",
        "description": "Local map topic. Published if publish_local_map is true",
    },
    {
        "name": "publish_map_after",
        "default": "1.0",
        "type": "float",
        "description": "Seconds between each local map publishing",
    },
    {
        "name": "publish_lidar_acceleration",
        "default": "False",
        "type": "bool",
        "description": "Publish the linear acceleration of the `base_frame` expressed in `base_frame` coordinates. Note that this acceleration can be quite noisy, as it is essentially a double time derivative of the pose update from the lidar scan registration (similar to the twist/velocity in the odometry topic). The topic name is cio_lio/lidar_acceleration.",
    },
    # lio parameters
    {
        "name": "deskew",
        "default": "True",
        "type": "bool",
        "description": "Deskew the point cloud before registration, requires timestamps in the Lidar messages",
    },
    {
        "name": "voxel_size",
        "default": "1.0",
        "type": "float",
        "description": "Voxel size for the local map (meters) used for odometry",
    },
    {
        "name": "scan_voxel_size",
        "default": "1.0",
        "type": "float",
        "description": "Voxel size used to downsample the incoming scan (meters), independent from voxel_size",
    },
    {
        "name": "max_points_per_voxel",
        "default": "20",
        "type": "int",
        "description": "Max points per voxel",
    },
    {
        "name": "max_range",
        "default": "100.0",
        "type": "float",
        "description": "Max valid LiDAR range (meters)",
    },
    {
        "name": "min_range",
        "default": "1.0",
        "type": "float",
        "description": "Min valid LiDAR range (meters)",
    },
    {
        "name": "max_correspondence_distance_multiplier",
        "default": "1.0",
        "type": "float",
        "description": "ICP correspondence distance threshold, as a multiplier of the effective "
                        "ICP resolution (preprocess_voxel_size * icp_voxel_multiplier under "
                        "hierarchical/decoupled modes, scan_voxel_size otherwise) rather than a "
                        "fixed value in meters",
    },
    {
        "name": "convergence_criterion",
        "default": "0.00001",
        "type": "float",
        "description": "Optimization stopping condition for ICP",
    },
    {
        "name": "max_num_threads",
        "default": "0",
        "type": "int",
        "description": "Number of threads used for data association in ICP",
    },
    {
        "name": "preprocess_num_threads",
        "default": "0",
        "type": "int",
        "description": "Task 39/40: thread cap for preprocess()'s own parallel work (the decoupled scan indexer, when active), isolated into its own dedicated tbb::task_arena instead of sharing the pool align_and_update()'s ICP parallel_reduce uses. 0 disables the dedicated arena (preprocess() runs inline on the shared max_num_threads pool, the pre-existing behavior).",
    },
    {
        "name": "publish_deskewed_scan",
        "default": "false",
        "type": "bool",
        "description": "Publish deskewed scan for visualization",
    },
    {
        "name": "deskewed_scan_topic",
        "default": "cio_lio/frame",
        "description": "Deskewed scan topic. Published if publish_deskewed_scan is true",
    },
    {
        "name": "initialization_phase",
        "default": "false",
        "type": "bool",
        "description": "Use the IMU data between the first two frames to initialize IMU bias and system orientation. Assumes the system is at rest between these two frames. WARNING: If this is enabled, but the odometry starts while the system is in motion, the odometry will likely not work as expected. But I highly recommended enabling this while ensuring the system starts from rest.",
    },
    {
        "name": "max_iterations",
        "default": "100",
        "type": "int",
        "description": "Max ICP iterations",
    },
    {
        "name": "single_cell_search",
        "default": "true",
        "type": "bool",
        "description": "Restrict ICP correspondence search to the query point's own voxel cell instead of the surrounding 27.",
    },
    {
        "name": "max_pose_delta",
        "default": "1.0",
        "type": "float",
        "description": "Maximum allowed translation delta from the IMU-based initial guess before skipping map updates for the current scan.",
    },
    {
        "name": "deskew_time_bucket_eps",
        "default": "0.0",
        "type": "float",
        "description": "Task 30, Option 2: bucket per-point timestamps within this epsilon (s) before computing the relative deskewing pose, so it's computed once per bucket instead of once per point. 0.0 disables bucketing.",
    },
    {
        "name": "use_first_wins_reduce",
        "default": "false",
        "type": "bool",
        "description": "Keep whichever point is encountered first per voxel instead of the one closest to the voxel center, skipping the per-point distance computation. Recommended when use_decoupled_downsampling is set, see that flag's description.",
    },
    {
        "name": "use_decoupled_downsampling",
        "default": "false",
        "type": "bool",
        "description": "Task 44: decouples ICP keypoint resolution from map input resolution in the flat pipeline. DecoupledScanIndexer runs one shared base pass over the scan at preprocess_voxel_size, then a cheap regroup to icp_voxel_multiplier resolution for ICP keypoints; the map is fed the denser base-pass output directly through its existing plain per-point path (voxel_size, the map's own grid resolution, stays independent). Validated (2026-08-09): -68% cpu_usage_mean vs. the coupled flat pipeline at matching ICP resolution -- the recommended flat-pipeline configuration.",
    },
    {
        "name": "preprocess_voxel_size",
        "default": "1.0",
        "type": "float",
        "description": "Only used when use_decoupled_downsampling is set. The finest voxel resolution, at which DecoupledScanIndexer's shared base pass runs. scan_voxel_size (ICP) becomes derived from this times icp_voxel_multiplier -- voxel_size (the map) stays independent.",
    },
    {
        "name": "icp_voxel_multiplier",
        "default": "1",
        "type": "int",
        "description": "Only used when use_decoupled_downsampling is set. scan_voxel_size becomes preprocess_voxel_size * icp_voxel_multiplier. Must be a positive integer.",
    },
    {
        "name": "init_truth_topic",
        "default": "",
        "type": "string",
        "description": "Ground-truth PoseStamped topic used once at start-up for attitude and body velocity (sequences that do not start at rest). Empty = static initialization_phase.",
    },
    {
        "name": "residual_sigma",
        "default": "0.01",
        "type": "float",
        "description": "Map A cells: point noise sigma [m] added to the plane's smallest variance or to the gaussian's covariance.",
    },
    {
        "name": "quad_n_floor",
        "default": "true",
        "type": "bool",
        "description": "Map A cells: plane information n n'/(lambda0 + sigma^2) (noise floor).",
    },
    {
        "name": "quad_n_cls",
        "default": "0.03",
        "type": "float",
        "description": "Map A cells: thickness threshold tau [m]; a cell is a gaussian when lambda0 - 1e-4 > tau^2, else a plane.",
    },
    {
        "name": "quad_n_cls_second",
        "default": "0.0",
        "type": "float",
        "description": "Map A cells (Task 85): > 0, a plane must also have lambda1 - 1e-4 > value^2 [m], else it is a gaussian; 0 disables.",
    },
    {
        "name": "quad_n_ratio",
        "default": "0.0",
        "type": "float",
        "description": "Map A cells (Task 85): > 0, relative rule, a plane must also have lambda1 > value * lambda0, else it is a gaussian; 0 disables.",
    },
    {
        "name": "map_all_points",
        "default": "false",
        "type": "bool",
        "description": "After ICP the map receives every deskewed point, not only keypoints.",
    },
    {
        "name": "map_scan_weight",
        "default": "true",
        "type": "bool",
        "description": "The n points of a scan in one cell weigh min(1, 1/n) each.",
    },
    {
        "name": "map_min_scans",
        "default": "5",
        "type": "int",
        "description": "A cell joins ICP only after this many scans.",
    },
    {
        "name": "icp_cycle_stop",
        "default": "false",
        "type": "bool",
        "description": "Stop ICP half way through a 2-cycle of small opposite steps.",
    },
    {
        "name": "map_clip_every",
        "default": "1",
        "type": "int",
        "description": "Remove far cells every k map updates (approximate when > 1).",
    },
    {
        "name": "debug_watchdog_s",
        "default": "0.0",
        "type": "float",
        "description": "Online node: report thread phases and held locks after this many seconds without a "
        "finished scan (0 = off).",
    },
    {
        "name": "lidar_reliable_qos",
        "default": "false",
        "type": "bool",
        "description": "Online nodes: subscribe to the LiDAR with reliable instead of best-effort QoS. Lost "
        "fragments of large clouds are then sent again (with best effort, bag replays lose a few clouds and "
        "can stop receiving any, TASK.md Task 61), but only reliable publishers such as ros2 bag play match.",
    },
    {
        "name": "quad_n_robust",
        "default": "3.0",
        "type": "float",
        "description": "Geman-McClure scale k on the squared Mahalanobis residual, weight 1 / (1 + m^2/k^2)^2 (0 = off).",
    },
    {
        "name": "pose_cov",
        "default": "false",
        "type": "bool",
        "description": "Per-scan pose covariance in the odometry message (TASK.md Task 65; never changes the trajectory).",
    },
    {
        "name": "pose_cov_sigma",
        "default": "0.05",
        "type": "float",
        "description": "Point noise sigma [m] of the pose covariance's registration information.",
    },
    {
        "name": "pose_cov_cap",
        "default": "100.0",
        "type": "float",
        "description": "Variance of the pose directions the scan does not observe.",
    },
    {
        "name": "pose_cov_imu",
        "default": "false",
        "type": "bool",
        "description": "Pose covariance L1: add the IMU errors propagated by the deskew (Task 66).",
    },
    {
        "name": "pose_cov_dt_sigma",
        "default": "0.003",
        "type": "float",
        "description": "L1: IMU-LiDAR time offset sigma [s].",
    },
    {
        "name": "pose_cov_vel_sigma",
        "default": "0.05",
        "type": "float",
        "description": "L1: sigma [m/s] of the velocity the deskew integrates from.",
    },
    {
        "name": "imu_gyro_noise_density",
        "default": "3.5e-5",
        "type": "float",
        "description": "L1: gyroscope white-noise density [rad/s/sqrt(Hz)].",
    },
    {
        "name": "imu_acc_noise_density",
        "default": "2.0e-3",
        "type": "float",
        "description": "L1: accelerometer white-noise density [m/s^2/sqrt(Hz)].",
    },
    {
        "name": "imu_gyro_bias_sigma",
        "default": "1.3e-3",
        "type": "float",
        "description": "L1: gyroscope bias sigma [rad/s].",
    },
    {
        "name": "pose_cov_windows",
        "default": "false",
        "type": "bool",
        "description": "Pose covariance L5: drift covariances over the last pose_cov_window_short/_long scans (Task 72).",
    },
    {
        "name": "pose_cov_window_short",
        "default": "10",
        "type": "int",
        "description": "L5: scans of the short drift window.",
    },
    {
        "name": "pose_cov_window_long",
        "default": "50",
        "type": "int",
        "description": "L5: scans of the long drift window.",
    },
    {
        "name": "pose_cov_drift_trans",
        "default": "0.0",
        "type": "float",
        "description": "L5: sigma of the windows' systematic translation drift per metre travelled [m/m] (Task 75).",
    },
    {
        "name": "pose_cov_drift_roll",
        "default": "0.0",
        "type": "float",
        "description": "L5: sigma of the windows' systematic roll drift per metre travelled [rad/m] (Task 75).",
    },
    {
        "name": "pose_cov_drift_pitch",
        "default": "0.0",
        "type": "float",
        "description": "L5: sigma of the windows' systematic pitch drift per metre travelled [rad/m] (Task 75).",
    },
    {
        "name": "pose_cov_drift_yaw",
        "default": "0.0",
        "type": "float",
        "description": "L5: sigma of the windows' systematic yaw drift per metre travelled [rad/m] (Task 75).",
    },
    {
        "name": "pose_cov_debug",
        "default": "false",
        "type": "bool",
        "description": "Pose covariance diagnostics: H0 without the robust weight and the window timer (Task 73).",
    },
    {
        "name": "pose_cov_icp_associations",
        "default": "false",
        "type": "bool",
        "description": "Pose covariance I3: reuse the ICP's last associations instead of a new map search (Task 73).",
    },
    {
        "name": "map_alignment_sector",
        "default": "false",
        "type": "bool",
        "description": "Cells receive the scan's alignment covariance, which widens their ICP spread (Task 81).",
    },
    {
        "name": "map_alignment_sector_scale",
        "default": "1.0",
        "type": "float",
        "description": "Factor on the sigma of the alignment covariance the cells receive (Task 81).",
    },
    {
        "name": "map_update_min_translation",
        "default": "0.0",
        "type": "float",
        "description": "A scan enters the map only after moving this far [m] since the last one that did; 0 disables (Task 83).",
    },
    {
        "name": "map_update_min_rotation",
        "default": "0.0",
        "type": "float",
        "description": "Or after turning this much [deg] since the last one that did; 0 disables (Task 83).",
    },
    {
        "name": "velocity_end_of_interval",
        "default": "false",
        "type": "bool",
        "description": "The IMU integration starts from the velocity at the end of the interval, not the mean (Task 83).",
    },
    {
        "name": "velocity_filter_gain",
        "default": "1.0",
        "type": "float",
        "description": "Velocity filter gain K: v = v_IMU + K (v_registered - v_IMU); 1 keeps the registered velocity (Task 87).",
    },
    {
        "name": "map_update_warmup_scans",
        "default": "0",
        "type": "int",
        "description": "The first N scans that enter the map ignore the viewpoint gate; set it to map_min_scans (Task 87).",
    },
    # lidar per-point timestamp processing parameters
    {
        "name": "lidar_timestamps.multiplier_to_seconds",
        "default": "0.0",
        "type": "float",
        "description": "Multiplier to convert per-point raw timestamps to seconds. Default 0.0 tries to automatically handle seconds or nanoseconds. Specify for any other, e.g., if timestamps are in microseconds, set to 1e-6.",
    },
    {
        "name": "lidar_timestamps.force_absolute",
        "default": "false",
        "type": "bool",
        "description": "Force treat per-point timestamps as absolute times (wall-clock), bypassing heuristic detection.",
    },
    {
        "name": "lidar_timestamps.force_relative",
        "default": "false",
        "type": "bool",
        "description": "Force treat per-point timestamps as offsets relative to each message's header time.",
    },
    # threaded node specific parameters
    {
        "name": "async.max_lidar_buffer_size",
        "default": "50",
        "type": "int",
        "description": "[threaded only] Max lidar frames buffered before older frames are dropped.",
    },
    # seq-pipeline-specific parameters (online with odom_at_imu_rate:=true)
    {
        "name": "seq.odom_at_imu_rate_topic",
        "default": "cio_lio/odom_at_imu_rate",
        "description": "[online seq only] Topic for IMU-rate odometry. Used when odom_at_imu_rate:=true.",
    },
    {
        "name": "seq.tf_at_imu_rate",
        "default": "false",
        "type": "bool",
        "description": "[online seq only] Publish base->odom TF at IMU rate instead of LiDAR rate. Used when odom_at_imu_rate:=true.",
    },
    # ros params
    {
        "name": "mode",
        "default": "online",
        "description": "Launch mode: 'online' (subscribe to live topics) or 'offline' (drain a rosbag at full speed).",
    },
    {
        "name": "odom_at_imu_rate",
        "default": "false",
        "type": "bool",
        "description": "When true (and mode:=online), launch the sequential variant which additionally publishes IMU-rate odometry on seq.odom_at_imu_rate_topic. Has no effect when mode:=offline.",
    },
    {
        "name": "config_file",
        "default": "",
        "description": "YAML config file to load parameters from",
    },
    {
        "name": "dump_results",
        "default": "false",
        "type": "bool",
        "description": "Dump the odometry configuration and trajectory to a <results_dir>/<run_name> folder. The folder name includes an index that is incremented automatically to prevent accidental overwrites.",
    },
    {
        "name": "results_dir",
        "default": "results",
        "description": "When the odometry node exists, this is the folder used for dumping odometry configuration and trajectory up to that point. See `dump_results` which has to be true.",
    },
    {
        "name": "run_name",
        "default": "cio_lio_odometry_run",
        "description": "Run name, used when saving results to <results_dir>. See `dump_results` which has to be true.",
    },
    {
        "name": "rviz",
        "default": "false",
        "type": "bool",
        "description": "Launch RViz simultaneously",
    },
    {
        "name": "rviz_config_file",
        "default": "config/default.rviz",
        "description": "RViz config file path. If it's not the default value, note that it will be passed to rviz as is.",
    },
    {
        "name": "log_level",
        "default": "info",
        "description": "ROS Log level [DEBUG|INFO|WARN|ERROR|FATAL]",
    },
] + offline_only_parameters


def declare_configurable_parameters(parameters):
    return [
        DeclareLaunchArgument(
            param["name"],
            default_value=param["default"],
            description=param.get("description", ""),
        )
        for param in parameters
    ]


def auto_cast_params(params, param_defs):
    """
    Because for some reason, I cannot use a raw bool in configurable parameters dict
    because of how DeclareLaunchArgument seems to work, so i have to write it as a string.
    But then my node expects a bool so I need to explicitly cast it the string to bool again...
    There must be a simpler way to do all this...
    """
    out = {}
    for p in param_defs:
        name = p["name"]
        if name in params:
            v = params.get(name)
            tp = p.get("type", None)
            if tp == "bool":
                out[name] = str(v).lower() == "true"
            elif tp == "int":
                out[name] = int(v)
            elif tp == "float":
                out[name] = float(v)
            else:
                out[name] = v
    return out


def get_configured_cli_parameters(configurable_parameters, context):
    "Return only CLI parameters that were explicitly set by the user"
    explicit_params = {
        arg.split(":=")[0] for arg in getattr(context, "argv", []) if ":=" in arg
    }
    cli_params = {}
    for param in configurable_parameters:
        name = param["name"]
        if name in explicit_params:
            cli_params[name] = LaunchConfiguration(name).perform(context)
    return auto_cast_params(cli_params, configurable_parameters)


def get_config_file_parameters(context):
    config_file = LaunchConfiguration("config_file").perform(context)
    if config_file == "":
        return {}
    with open(config_file, "r") as f:
        return yaml.safe_load(f)


def merge_and_validate_parameters(
    cli_params: dict,
    file_params: dict,
    mode: str,
    odom_at_imu_rate: bool,
) -> dict:
    """
    Merge CLI and file parameters:
      - CLI overrides file values only if non-empty
      - Validate required params are provided (depending on mode)
    """
    merged = {}

    merged.update(file_params)

    # override with cli only if non-empty
    for k, v in cli_params.items():
        if v not in ("", None):
            merged[k] = v

    # mode + flag determines which pipeline runs
    is_offline = mode == "offline"
    is_seq = mode == "online" and odom_at_imu_rate
    is_async = not is_seq  # offline + online-without-flag both run async

    missing = []
    for param in configurable_parameters:
        name = param["name"]

        # offline-only params are required only in offline mode
        if not is_offline and param in offline_only_parameters:
            continue

        if param.get("required", False):
            if name not in merged or not merged.get(name):
                missing.append(name)

    if missing:
        print("\n\n" + "=" * 40)
        print("[ERROR] missing required parameter(s):")
        print(", ".join(missing))
        print("Please provide them via cli (param:=value) or a config file.")
        print("=" * 40 + "\n\n")
        import sys

        sys.exit(1)

    # warn if odom_at_imu_rate=true is paired with offline (no offline seq variant)
    if is_offline and odom_at_imu_rate:
        print(
            "[WARN] odom_at_imu_rate:=true has no effect with mode:=offline; "
            "running the async offline pipeline."
        )

    # warn about parameters that won't take effect for the chosen pipeline
    if not is_seq:
        leaked_seq = [p for p in merged if p.startswith("seq.")]
        if leaked_seq:
            print(f"[WARN] seq.* params ignored (not running seq pipeline): {leaked_seq}")
    if not is_async:
        leaked_async = [p for p in merged if p.startswith("async.")]
        if leaked_async:
            print(f"[WARN] async.* params ignored (not running async pipeline): {leaked_async}")

    # warn about legacy lts_* keys
    legacy_lts = [p for p in merged if p.startswith("lts_")]
    if legacy_lts:
        print(
            f"[WARN] Legacy lidar timestamp parameters {legacy_lts} are ignored. "
            "Rename them to 'lidar_timestamps.<suffix>' (e.g. lts_force_absolute "
            "-> lidar_timestamps.force_absolute)."
        )

    # Check extrinsics
    extrinsic_params = [
        "extrinsic_lidar2base_quat_xyzw_xyz",
        "extrinsic_imu2base_quat_xyzw_xyz",
    ]
    extrinsic_set = [
        p in merged and merged[p] not in ("", None) for p in extrinsic_params
    ]
    if any(extrinsic_set) and not all(extrinsic_set):
        print("\n\n" + "=" * 40)
        print("[ERROR] extrinsic parameters incomplete:")
        print(
            "If one of {} is specified, both must be provided.".format(
                ", ".join(extrinsic_params)
            )
        )
        print(
            "Please provide them via a config file. If you only need one, then explicitly set the other to identity."
        )
        print("=" * 40 + "\n\n")
        import sys

        sys.exit(1)

    return merged


def prepare_rviz_config(rviz_config_file: Path, parameters: dict) -> Path:
    """
    Decide which RViz config to use.
    If rviz_config_file is not the default, just return it.
    Otherwise, patch the default config with base_frame.
    """
    default_config = Path("config/default.rviz")

    # If user provided a custom config, just return it unchanged
    if rviz_config_file != default_config:
        return rviz_config_file

    rviz_config_file = Path(get_package_share_directory("cio_lio_ros")) / rviz_config_file

    base_frame = parameters.get("base_frame", "")
    odom_frame = parameters.get("odom_frame", "")
    if not base_frame and not odom_frame:
        return rviz_config_file  # no override needed

    # Load default config
    with open(rviz_config_file, "r") as f:
        rviz_cfg = yaml.safe_load(f)

    try:
        # Patch whichever frame is specified
        if base_frame:
            rviz_cfg["Visualization Manager"]["Views"]["Current"][
                "Target Frame"
            ] = base_frame
        if odom_frame:
            rviz_cfg["Visualization Manager"]["Global Options"][
                "Fixed Frame"
            ] = odom_frame
    except Exception as e:
        raise RuntimeError(
            f"Could not patch RViz config with frames (base_frame={base_frame}, odom_frame={odom_frame}): {e}"
        )

    # Write to a temp file
    import tempfile

    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".rviz", delete=False)
    yaml.safe_dump(rviz_cfg, tmp)
    tmp.flush()
    # since its the default rviz config file, we also want to viz the deskewed scan and local map
    parameters["publish_deskewed_scan"] = True
    parameters["publish_local_map"] = True

    return Path(tmp.name)


def launch_setup(context, *args, **kwargs):
    mode = LaunchConfiguration("mode").perform(context).lower()
    odom_at_imu_rate = (
        LaunchConfiguration("odom_at_imu_rate").perform(context).lower() == "true"
    )

    # Prepare parameters
    cli_params = get_configured_cli_parameters(configurable_parameters, context=context)
    params_from_file = get_config_file_parameters(context)
    final_params = merge_and_validate_parameters(
        cli_params=cli_params,
        file_params=params_from_file,
        mode=mode,
        odom_at_imu_rate=odom_at_imu_rate,
    )

    print("\n" + "=" * 40 + "\n")
    print("Using Launch configuration:\n")
    print(yaml.dump(final_params, sort_keys=False, default_flow_style=False, indent=4))
    print("=" * 40 + "\n")

    rviz_enabled = LaunchConfiguration("rviz").perform(context).lower() == "true"
    print(f"RViz enabled: {rviz_enabled}")
    if rviz_enabled:
        rviz_config_file = prepare_rviz_config(
            Path(LaunchConfiguration("rviz_config_file").perform(context)),
            final_params,
        )

    if mode == "online":
        node_executable = "online_imu_rate_node" if odom_at_imu_rate else "online_node"
    elif mode == "offline":
        node_executable = "cio_lio_offline_node"
    else:
        raise RuntimeError(f"Unknown mode '{mode}'. Valid: online | offline.")

    nodes = [
        launch_ros.actions.Node(
            package="cio_lio_ros",
            executable=node_executable,
            parameters=[final_params],
            output="screen",
            arguments=[
                "--ros-args",
                "--log-level",
                LaunchConfiguration("log_level"),
            ],
            emulate_tty=True,
        )
    ]

    if rviz_enabled:
        nodes.append(
            launch_ros.actions.Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=["-d", rviz_config_file.as_posix()],
                output="screen",
            )
        )

    return nodes


def generate_launch_description():
    return LaunchDescription(
        declare_configurable_parameters(configurable_parameters)
        + [OpaqueFunction(function=launch_setup)]
    )
