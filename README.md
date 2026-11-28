# CIO-LIO

### LiDAR-Inertial Odometry with covariance-aware voxel mapping

A fork of [RKO-LIO](https://github.com/PRBonn/rko_lio), extended with a [Bonxai](https://github.com/facontidavide/Bonxai)-backed local map that tracks per-voxel covariance (`BonxaiLocalMap<CovarianceInformedCell>`), plus a ROS2 message definition and RViz plugin (`cio_lio_msgs`, `cio_lio_rviz`) to visualize it.

[![GitHub License](https://img.shields.io/github/license/Cionix90/cio_lio)](/LICENSE) [![GitHub last commit](https://img.shields.io/github/last-commit/Cionix90/cio_lio)](/)

## Quick Start

Following is for the python version, see [ROS](#ros) for that.

This fork isn't published on PyPI, so install it from source:

```bash
git clone --recursive https://github.com/Cionix90/cio_lio.git  # Bonxai is a git submodule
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

The 31 odometry parameters are defined once, in [`cio_lio_core/include/cio_lio_core/lio_config_fields.hpp`](cio_lio_core/include/cio_lio_core/lio_config_fields.hpp): name, level (platform, tuning, expert, experimental), description and admitted range. The ROS node, the bench and the Python `cio_lio.config.LIOConfig` are generated from that table, so they share names and defaults; an unknown or out-of-range parameter stops the start-up with its name. With a running node, `ros2 param describe /cio_lio_online_node <name>` prints the description and range. The defaults are the standard configuration, validated on the Odyssey and Newer College benchmarks: a platform file sets only the platform parameters (topics, frames, extrinsics, range limits, whether the platform starts at rest). `config/platform_template.yaml` is the commented template, `config/ros_default.yaml` the filled-in file for the Odyssey dataset.

The ROS node additionally exposes frame names, publishing toggles (deskewed scan, local map, lidar acceleration, IMU-rate odometry), per-point timestamp processing overrides (`lidar_timestamps.*`), and result-dumping options. The output topics have fixed names (`cio_lio/odom`, `cio_lio/local_map`, `cio_lio/frame`, `cio_lio/markers`): use `namespace:=<ns>` or a `remappings:` block in the YAML to rename them.

## ROS

Build from source: clone this repo (with `--recursive`, for the Bonxai submodule), `cio_lio_msgs`, and `cio_lio_rviz` into your colcon workspace's `src/`, then

```bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select cio_lio_msgs cio_lio_map cio_lio_core cio_lio_ros cio_lio_rviz  # --symlink-install --event-handlers console_direct+
```

In case you cannot system install the necessary dependencies through rosdep, you can also build the dependencies while building CIO-LIO (one flag per package)

```bash
colcon build --packages-select cio_lio_msgs cio_lio_map cio_lio_core cio_lio_ros \
  --cmake-args -DCIO_LIO_MAP_FETCH_CONTENT_DEPS=ON -DCIO_LIO_CORE_FETCH_CONTENT_DEPS=ON -DCIO_LIO_ROS_FETCH_CONTENT_DEPS=ON
```

A launch file is provided:

```bash
ros2 launch cio_lio_ros odometry.launch.py imu_topic:=<topic> lidar_topic:=<topic> base_frame:=base_link
```

The three parameters `imu_topic`, `lidar_topic`, and `base_frame` are the minimum you need to specify for the launch file. You can specify them and other options all at once in a config file passed with `config_file:=file.yaml`.

Check further launch configuration options through `ros2 launch cio_lio_ros odometry.launch.py -s`.

The same note [above about extrinsics](#extrinsics-and-convention) applies here as well. Though you probably have a well defined TF tree and need not concern yourself with this.

To visualize the covariance-informed local map, set `publish_local_map:=true`; `cio_lio` then publishes the map points as a `sensor_msgs/PointCloud2` on `cio_lio/local_map` and the per-voxel covariances as a `cio_lio_msgs/Map` on `cio_lio/markers`, which the `cio_lio_rviz` display plugin (add a `cio_lio_rviz/CioLioMapDisplay` display in RViz, pointed at `cio_lio/markers`) renders as per-voxel covariance ellipsoids.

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
