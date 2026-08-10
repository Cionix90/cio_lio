# CIO-LIO

### LiDAR-Inertial Odometry with covariance-aware voxel mapping

A fork of [RKO-LIO](https://github.com/PRBonn/rko_lio), extended with a [Bonxai](https://github.com/facontidavide/Bonxai)-backed local map that tracks per-voxel covariance (`BonxaiLocalMap<CovarianceInformedCell>`), plus a ROS2 message definition and RViz plugin (`cio_lio_msgs`, `cio_lio_rviz`) to visualize it.

[![GitHub License](https://img.shields.io/github/license/Cionix90/cio_lio)](/LICENSE) [![GitHub last commit](https://img.shields.io/github/last-commit/Cionix90/cio_lio)](/)

## Quick Start

Following is for the python version, see [ROS](#ros) for that.

This fork isn't published on PyPI, so install it from source:

```bash
git clone https://github.com/Cionix90/cio_lio.git
cd cio_lio
pip install ".[all]"
# or the minimal set: pip install . rosbags "rerun-sdk>=0.31"
# data path should be a directory with *.bag files (ROS1) or a metadata.yaml (ROS2)
cio_lio -v /path/to/data
```

Why those extra packages (pulled in by `[all]`)?
- `rosbags` -> required for the rosbag dataloader. Both ros1 and ros2 bags are supported!
- `rerun-sdk` -> required for the optional visualizer (`-v` flag)

Check further options for the CLI through `cio_lio --help`.

To dump a default config you can edit and pass with `--config`, run `cio_lio --dump_config`.

### Extrinsics and convention

Please note that the system needs the extrinsic to be specified between IMU and LiDAR. Either your data includes this in some format, and then the dataloaders try to automatically read it, or otherwise you can specify it in a config file (required if it's missing in the data).
Pass the config file with

```bash
cio_lio --config config_file.yaml
```

This file needs two keys: `extrinsic_imu2base_quat_xyzw_xyz` and `extrinsic_lidar2base_quat_xyzw_xyz`, which must each be a list. For example: `[0,0,0,1,0,0,0]` for identity. Both keys are required.

Throughout this package, transformations are referred to using `transform_<from-frame>2<to-frame>`. By this, we mean a transformation that converts a vector expressed in the `<from-frame>` coordinate system to the `<to-frame>` coordinate system. Mathematically, this translates to:

$$ \mathbf{v}^{\mathrm{to}} = {}^{\mathrm{to}}\mathbf{T}_{\mathrm{from}} \mathbf{v}^{\mathrm{from}} $$

The superscript on the vector indicates the frame in which the vector is expressed, and $^{ \mathrm{to} }\mathbf{T}_{\mathrm{from}}$ corresponds to `transform_<from-frame>_to_<to-frame>`.

## Parameters

These are the core odometry parameters, shared by both the Python `LIOConfig` and the ROS node (same names, same defaults). In ROS they're passed as node parameters (see `config/ros_default.yaml` for a fully commented example); in Python they're fields of `cio_lio.config.LIOConfig`.

| Parameter | Default | Description |
|---|---|---|
| `deskew` | `true` | Deskew the point cloud before registration, using per-point timestamps. |
| `voxel_size` | `1.0` | Size of the local map voxels (meters). |
| `max_points_per_voxel` | `20` | Max points stored per voxel. |
| `max_range` | `100.0` | Max usable LiDAR range (meters); points beyond this are dropped. |
| `min_range` | `1.0` | Min usable LiDAR range (meters); points closer than this are dropped. |
| `max_correspondence_distance_multiplier` | `1.0` | Max distance for associating a scan point with a map point during ICP, as a multiplier of the effective ICP resolution rather than a fixed value in meters. |
| `convergence_criterion` | `1e-5` | ICP optimization stopping threshold. |
| `max_iterations` | `100` | Max ICP iterations per scan. |
| `max_num_threads` | `0` | Thread count used for data association (`0` = autodetect). |
| `initialization_phase` | `false` | Use the IMU data between the first two LiDAR frames to initialize IMU bias and system orientation. Assumes the system is at rest during those two frames — enabling this while the system starts in motion will likely give bad results. |
| `max_expected_jerk` | `3.0` | Max expected jerk (m/s³), used when propagating the IMU-based motion prior. |
| `double_downsample` | `true` | Double-downsample the incoming scan before registration. Helps with dense LiDARs; consider disabling for sparse ones. |
| `min_beta` | `200.0` | Minimum scaling on the orientation-regularization weight during ICP. Set to `-1` to disable this cost term. |
| `max_pose_delta` | `1.0` | Max allowed translation delta (meters) between the IMU-based prior and the ICP result before the update is rejected and the map/pose falls back to the prior. This is the main safety valve added on top of upstream RKO-LIO to reject bad ICP registrations before they corrupt the covariance-informed map. |

The ROS node additionally exposes topic/frame names, publishing toggles (deskewed scan, local map, lidar acceleration, IMU-rate odometry), per-point timestamp processing overrides (`lidar_timestamps.*`), and result-dumping options. Run `ros2 launch cio_lio odometry.launch.py -s` for the full, self-documented list, or see `config/ros_default.yaml`.

## ROS

Build from source: clone this repo, `cio_lio_msgs`, and `cio_lio_rviz` into your colcon workspace's `src/`, then

```bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select cio_lio_msgs cio_lio cio_lio_rviz  # --symlink-install --event-handlers console_direct+
```

In case you cannot system install the necessary dependencies through rosdep, you can also build the dependencies while building CIO-LIO

```bash
colcon build --packages-select cio_lio --cmake-args -DCIO_LIO_FETCH_CONTENT_DEPS=ON
```

A launch file is provided:

```bash
ros2 launch cio_lio odometry.launch.py imu_topic:=<topic> lidar_topic:=<topic> base_frame:=base_link
```

The three parameters `imu_topic`, `lidar_topic`, and `base_frame` are the minimum you need to specify for the launch file. You can specify them and other options all at once in a config file passed with `config_file:=file.yaml`.

Check further launch configuration options through `ros2 launch cio_lio odometry.launch.py -s`.

The same note [above about extrinsics](#extrinsics-and-convention) applies here as well. Though you probably have a well defined TF tree and need not concern yourself with this.

To visualize the covariance-informed local map, set `publish_local_map:=true`; `cio_lio` publishes it as a `cio_lio_msgs/Map` on `cio_lio/local_map`, which the `cio_lio_rviz` display plugin (add an "CioLioMap" display in RViz, pointed at that topic) renders as per-voxel covariance ellipsoids.

## Citation

This fork builds on the odometry method described in the original RKO-LIO paper. If you found this work useful, please consider citing it ([RA-L](https://doi.org/10.1109/LRA.2026.3685966) | [arXiv](https://arxiv.org/abs/2509.06593)):

```bib
@article{malladi2026ral,
  author      = {M.V.R. Malladi and T. Guadagnino and L. Lobefaro and C. Stachniss},
  title       = {A Robust Approach for LiDAR-Inertial Odometry Without Sensor-Specific Modeling},
  journal     = {IEEE Robotics and Automation Letters},
  year        = {2026},
  volume      = {11},
  number      = {6},
  pages       = {7420--7427},
  doi         = {10.1109/LRA.2026.3685966},
}
```

## Contributing

Feedback, bug reports and contributions are welcome — feel free to open an issue or a pull request.

Contributors to this fork: [Jacopo Cioni](https://github.com/Cionix90) ([contributor graph](https://github.com/Cionix90/cio_lio/graphs/contributors)). The majority of the original odometry pipeline comes from [RKO-LIO](https://github.com/PRBonn/rko_lio) and its [contributors](https://github.com/PRBonn/rko_lio/graphs/contributors).

## Acknowledgements

<details>
<summary>RKO-LIO, KISS-ICP, Kinematic-ICP, Bonxai, PlotJuggler, Rerun</summary>

This package started as a fork of [RKO-LIO](https://github.com/PRBonn/rko_lio), which is itself inspired by and would not have been possible without the work of [KISS-ICP](https://github.com/PRBonn/kiss-icp) and [Kinematic-ICP](https://github.com/PRBonn/kinematic-icp).

The covariance-informed local map added in this fork is built on top of [Bonxai](https://github.com/facontidavide/Bonxai).

Additionally, this project uses and relies heavily on, either in the package itself or during development, [PlotJuggler](https://github.com/facontidavide/PlotJuggler), [Rerun](https://github.com/rerun-io/rerun), and of course ROS itself.

</details>

## License

This project is free software made available under the MIT license. For details, see the [LICENSE](LICENSE) file.
