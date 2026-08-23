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

# Task 47: launch file for windowed_online_node (core::WindowedLIO), the new multi-scan sliding-
# window registration mode -- a smaller, single-mode counterpart to odometry.launch.py (which
# drives core::LIO and supports online/offline/rviz/dump_results/imu-rate variants). Deliberately
# not merged into odometry.launch.py's machinery: this node has none of those variants, and
# reusing that file's mode-selection/offline/rviz logic for a single always-online node would add
# more indirection than it saves. See the implementation plan's Phase 8 for the full scope cut.

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

configurable_parameters = [
    {"name": "imu_topic", "default": "", "description": "IMU input topic (required)", "required": True},
    {"name": "lidar_topic", "default": "", "description": "LiDAR pointcloud topic (required)", "required": True},
    {"name": "lidar_frame", "default": "", "description": "LiDAR frame, can be left empty if message frame id is to be used"},
    {"name": "base_frame", "default": "", "description": "Robot base frame, or the frame of estimation for odometry (required)", "required": True},
    {"name": "odom_frame", "default": "odom", "description": "Odom frame id, used for publishing the tf from base frame to odom frame"},
    {"name": "odom_topic", "default": "cio_lio_windowed/odom", "description": "Odometry topic name"},
    {"name": "invert_odom_tf", "default": "False", "type": "bool", "description": "Invert odometry transform so base frame is parent and odom frame is child in the TF tree"},
    {"name": "extrinsic_imu2base_quat_xyzw_xyz", "default": "", "description": "IMU-to-base extrinsic as [qx,qy,qz,qw,x,y,z]. Empty = identity."},
    {"name": "extrinsic_lidar2base_quat_xyzw_xyz", "default": "", "description": "LiDAR-to-base extrinsic as [qx,qy,qz,qw,x,y,z]. Empty = identity."},
    # WindowedLIO parameters
    {"name": "deskew", "default": "True", "type": "bool", "description": "Deskew the point cloud before registration, requires timestamps in the LiDAR messages"},
    {"name": "voxel_size", "default": "1.0", "type": "float", "description": "Voxel resolution (m) shared by the persistent map, per-scan local binning, and window-voxel correspondence"},
    {"name": "scan_voxel_size", "default": "1.0", "type": "float", "description": "Voxel size used to downsample the incoming scan (m) before it enters the window"},
    {"name": "max_range", "default": "100.0", "type": "float", "description": "Max valid LiDAR range (meters)"},
    {"name": "min_range", "default": "1.0", "type": "float", "description": "Min valid LiDAR range (meters)"},
    {"name": "single_cell_search", "default": "true", "type": "bool", "description": "Restrict the persistent map's per-voxel lookup to the query point's own voxel cell"},
    {"name": "deskew_time_bucket_eps", "default": "0.001", "type": "float", "description": "Bucket per-point timestamps within this epsilon (s) before computing the relative deskewing pose. 0.0 disables bucketing."},
    {"name": "use_first_wins_reduce", "default": "true", "type": "bool", "description": "Keep whichever point is encountered first per voxel instead of the one closest to the voxel center when downsampling"},
    {"name": "window_size", "default": "5", "type": "int", "description": "Number of scans jointly optimized in the sliding window"},
    {"name": "max_outer_iterations", "default": "10", "type": "int", "description": "Windowed solver: outer re-fusion iterations"},
    {"name": "max_inner_iterations_per_scan", "default": "5", "type": "int", "description": "Windowed solver: per-scan inner Gauss-Newton iterations against a fixed leave-one-out target"},
    {"name": "convergence_criterion", "default": "0.0001", "type": "float", "description": "Windowed solver stopping condition"},
    {"name": "min_points_per_voxel", "default": "2", "type": "int", "description": "Minimum total point count (window + persistent map) a voxel's fused evidence must have to contribute a residual term"},
    {"name": "levenberg_marquardt_damping", "default": "200.0", "type": "float", "description": "Fixed LM-style damping added to each inner GN solve's Hessian diagonal"},
    {"name": "max_step_norm", "default": "1.0", "type": "float", "description": "Hard cap on a single inner GN step's tangent-space norm (rejects the step outright if exceeded)"},
    {"name": "max_total_pose_delta", "default": "2.0", "type": "float", "description": "Hard cap on a scan's cumulative pose change within one solve_window() call (reverts to the call-start pose if exceeded)"},
    {"name": "imu_translation_weight", "default": "0.0", "type": "float", "description": "Isotropic weight for the IMU-preintegrated relative-translation factor between a scan and its window neighbors (0.0 disables it)"},
    {"name": "imu_rotation_weight", "default": "0.0", "type": "float", "description": "Isotropic weight for the matching IMU-preintegrated relative-rotation factor (0.0 disables it)"},
    {"name": "estimate_initial_bias", "default": "true", "type": "bool", "description": "Estimate initial gyroscope/accelerometer bias and gravity direction from IMU samples before the first scan, assuming a static platform (Task 51: set false to test whether a non-static bootstrap is causing divergence)"},
    {"name": "dilute_point_residual_by_count", "default": "true", "type": "bool", "description": "Divide the point-vs-map residual's H/b contribution by the scan's total point-term count (Task 50: set false to test DMSA-style undiluted weighting)"},
    {"name": "filter_dynamic_voxels", "default": "false", "type": "bool", "description": "Exclude points whose voxel is currently classified dynamic (window_aggregate_ spread grown since the previous register_scan() call) from the residual terms AND from persistent-map fusion at eviction (Task 52)"},
    {"name": "search_map_neighbors_if_empty", "default": "false", "type": "bool", "description": "If a point's exact voxel has no persistent-map entry, fall back to the closest of its 26 neighbors instead of leaving that point with no map anchor at all"},
    {"name": "cost_verified_line_search", "default": "false", "type": "bool", "description": "DMSA-style backtracking line search -- verify a GN step actually reduces cost before applying it, instead of applying it unconditionally"},
    {"name": "use_alternating_optimizer", "default": "false", "type": "bool", "description": "Task 53: use the two-stage alternating optimizer (Stage A: intra-window; Stage B: window-to-map) instead of the default single-stage solve_window() -- independently selectable for A/B comparison, not a replacement"},
    {"name": "alternating_min_contributors", "default": "2", "type": "int", "description": "Task 53 Stage A: minimum number of DISTINCT contributing scans a voxel needs to be used (leave-one-out replacement guard) -- only used if use_alternating_optimizer is true"},
    {"name": "alternating_min_map_points", "default": "5", "type": "int", "description": "Task 53 Stage B: minimum persistent-map point count a voxel needs to be used -- only used if use_alternating_optimizer is true"},
    {"name": "alternating_damping_multiplier_step", "default": "2.0", "type": "float", "description": "Task 53: LM damping multiplier applied per consecutive non-decreasing outer iteration (oscillation mitigation) -- only used if use_alternating_optimizer is true"},
    {"name": "alternating_max_damping_multiplier", "default": "32.0", "type": "float", "description": "Task 53: cap on the oscillation-mitigation damping multiplier above -- only used if use_alternating_optimizer is true"},
    {"name": "publish_window_points", "default": "false", "type": "bool", "description": "Publish every point currently held by every in-window scan as a PointCloud2 (intensity=1.0 dynamic / 0.0 static) at each register_scan() call (Task 52)"},
    {"name": "window_points_topic", "default": "cio_lio_windowed/window_points", "description": "Topic name for the window-points PointCloud2 (only published if publish_window_points is true)"},
    # lidar per-point timestamp processing parameters
    {"name": "lidar_timestamps.multiplier_to_seconds", "default": "0.0", "type": "float", "description": "Multiplier to convert per-point raw timestamps to seconds. 0.0 tries to auto-detect."},
    {"name": "lidar_timestamps.force_absolute", "default": "false", "type": "bool", "description": "Force treat per-point timestamps as absolute times."},
    {"name": "lidar_timestamps.force_relative", "default": "false", "type": "bool", "description": "Force treat per-point timestamps as offsets relative to each message's header time."},
    {"name": "config_file", "default": "", "description": "YAML config file to load parameters from"},
    {"name": "log_level", "default": "info", "description": "ROS Log level [DEBUG|INFO|WARN|ERROR|FATAL]"},
]


def declare_configurable_parameters(parameters):
    return [
        DeclareLaunchArgument(p["name"], default_value=p["default"], description=p.get("description", ""))
        for p in parameters
    ]


def auto_cast_params(params, param_defs):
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


def get_configured_cli_parameters(context):
    explicit_params = {arg.split(":=")[0] for arg in getattr(context, "argv", []) if ":=" in arg}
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


def merge_and_validate_parameters(cli_params: dict, file_params: dict) -> dict:
    merged = {}
    merged.update(file_params)
    for k, v in cli_params.items():
        if v not in ("", None):
            merged[k] = v

    missing = [p["name"] for p in configurable_parameters if p.get("required", False) and not merged.get(p["name"])]
    if missing:
        print("\n\n" + "=" * 40)
        print("[ERROR] missing required parameter(s):")
        print(", ".join(missing))
        print("Please provide them via cli (param:=value) or a config file.")
        print("=" * 40 + "\n\n")
        import sys

        sys.exit(1)

    extrinsic_params = ["extrinsic_lidar2base_quat_xyzw_xyz", "extrinsic_imu2base_quat_xyzw_xyz"]
    extrinsic_set = [p in merged and merged[p] not in ("", None) for p in extrinsic_params]
    if any(extrinsic_set) and not all(extrinsic_set):
        print("\n\n" + "=" * 40)
        print("[ERROR] extrinsic parameters incomplete: if one of {} is specified, both must be.".format(
            ", ".join(extrinsic_params)))
        print("=" * 40 + "\n\n")
        import sys

        sys.exit(1)

    return merged


def launch_setup(context, *args, **kwargs):
    cli_params = get_configured_cli_parameters(context=context)
    params_from_file = get_config_file_parameters(context)
    final_params = merge_and_validate_parameters(cli_params, params_from_file)

    print("\n" + "=" * 40 + "\n")
    print("Using windowed_online_node launch configuration:\n")
    print(yaml.dump(final_params, sort_keys=False, default_flow_style=False, indent=4))
    print("=" * 40 + "\n")

    import launch_ros.actions

    return [
        launch_ros.actions.Node(
            package="cio_lio_ros",
            executable="windowed_online_node",
            parameters=[final_params],
            output="screen",
            arguments=["--ros-args", "--log-level", LaunchConfiguration("log_level")],
            emulate_tty=True,
        )
    ]


def generate_launch_description():
    return LaunchDescription(
        declare_configurable_parameters(configurable_parameters) + [OpaqueFunction(function=launch_setup)]
    )
