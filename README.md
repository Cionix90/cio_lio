# CIO-LIO

### Covariance Informed Optimization LiDAR-Inertial Odometry

CIO-LIO is a LiDAR-inertial odometry based on scan-to-map ICP. Each scan is deskewed with the IMU and registered against a local voxel map, in which every voxel is a cell that models its own points as a plane or a gaussian. The ICP asks each cell for its contribution to the linear system: point-to-plane or Mahalanobis distance, with a Geman-McClure weight. This design was chosen for three goals:

- **Accurate odometry.** Each scan is registered against the map, not against the previous scan. Over the 14 streams of the [benchmark](#benchmark), the median drift (RPE per metre, 1.92 %) is that of FAST_LIO and GLIM; the absolute error is higher.
- **Covariances that tell how reliable the estimate is.** The pose covariance of every scan comes from the same linear system as the registration, plus the IMU errors of the deskew and a drift term per metre travelled. In a degenerate scene, such as a corridor or a tunnel, the directions the cells do not constrain get a large variance. The covariance published with the odometry then shows along which directions the estimate cannot be trusted.
- **Low computational cost.** One cell is looked up per point, the ICP runs on a downsampled set of keypoints, and the node uses two threads. In the benchmark this costs 13 ms of CPU per scan, less than half of FAST_LIO and GLIM. CIO-LIO is meant for robots that have little computing power to spare for localization.

CIO-LIO started as a fork of [RKO-LIO](https://github.com/PRBonn/rko_lio); its map is built on [Bonxai](https://github.com/facontidavide/Bonxai). The repository holds the C++ libraries (`cio_lio_map`, `cio_lio_core`), the ROS 2 node (`cio_lio_ros`), the `cio_lio` metapackage that depends on them and on `cio_lio_msgs`, and a Python package. Two more repositories carry the message and the RViz display of the covariance map (`cio_lio_msgs`, `cio_lio_rviz`).

[![ROS 2 Humble](https://github.com/Cionix90/cio_lio/actions/workflows/ros_humble.yaml/badge.svg)](https://github.com/Cionix90/cio_lio/actions/workflows/ros_humble.yaml) [![ROS 2 Jazzy](https://github.com/Cionix90/cio_lio/actions/workflows/ros_jazzy.yaml/badge.svg)](https://github.com/Cionix90/cio_lio/actions/workflows/ros_jazzy.yaml) [![ROS 2 Lyrical](https://github.com/Cionix90/cio_lio/actions/workflows/ros_lyrical.yaml/badge.svg)](https://github.com/Cionix90/cio_lio/actions/workflows/ros_lyrical.yaml) [![ROS 2 Rolling](https://github.com/Cionix90/cio_lio/actions/workflows/ros_rolling.yaml/badge.svg)](https://github.com/Cionix90/cio_lio/actions/workflows/ros_rolling.yaml)

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE) [![GitHub last commit](https://img.shields.io/github/last-commit/Cionix90/cio_lio)](/)

<p align="center">
  <img src="docs/_static/local_map_parking_garage1.webp" width="49%" alt="cio_lio local map in a multi-storey car park: floors and ramps as horizontal planes, walls as vertical planes, then the whole map seen from above">
  <img src="docs/_static/local_map_marketplace1.webp" width="49%" alt="cio_lio local map in a town centre: the road as horizontal planes, building façades as vertical planes and gaussians, trees as gaussians">
</p>
<p align="center">
  <img src="docs/_static/local_map_forest_road1.webp" width="49%" alt="cio_lio local map on a forest road: the road as horizontal planes, the trees on both sides as gaussians, then the whole loop from above">
  <img src="docs/_static/local_map_inner_city1.webp" width="49%" alt="cio_lio local map in an inner city: streets as horizontal planes, façades as vertical planes and gaussians">
</p>

The local map on four sequences of the Odyssey dataset (ParkingGarage1, Marketplace1, ForestRoad1, InnerCity1), run by the Python package with the standard configuration. Each cell is drawn as the ellipsoid of its covariance and coloured by its model: horizontal plane (blue), vertical or inclined plane (orange), gaussian (green). Dimmed cells have left the local map, which drops the cells farther than `max_range` (100 m). The camera follows the sensor, then rises to show the whole map.

The animations are derived from the [Odyssey dataset](https://odyssey.uni-goettingen.de/) by A. Kurda, S. Steuernagel, L. Jung and M. Baum ([arXiv:2512.14428](https://arxiv.org/abs/2512.14428)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): they render the map cio_lio built from its LiDAR and IMU data.

## Quick start (ROS 2)

Supported distributions: ROS 2 Humble, Jazzy, Lyrical and Rolling. On each of them a CI workflow (the four badges at the top, steps in [`ros_build.yaml`](.github/workflows/ros_build.yaml)) builds `cio_lio_msgs` and the packages of this repository and runs the C++ tests of `cio_lio_map` and `cio_lio_core`. The RViz display (`cio_lio_rviz`) and the benchmark ran on Jazzy.

In a new colcon workspace:

```bash
mkdir -p ws/src && cd ws
wget https://raw.githubusercontent.com/Cionix90/cio_lio/master/cio_lio.repos
vcs import --recursive src < cio_lio.repos     # cio_lio, cio_lio_msgs, cio_lio_rviz; --recursive for the Bonxai submodule
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-up-to cio_lio_ros cio_lio_rviz
source install/setup.bash
ros2 launch cio_lio_ros odometry.launch.py config_file:=my_platform.yaml
```

If cio_lio is already cloned in `src/`, import only the other two: `vcs import --recursive --skip-existing src < src/cio_lio/cio_lio.repos`.

`my_platform.yaml` is a copy of [`cio_lio_ros/config/platform_template.yaml`](cio_lio_ros/config/platform_template.yaml) filled in for your sensors (see [Configuring a platform](#configuring-a-platform)). [`config/ros_default.yaml`](cio_lio_ros/config/ros_default.yaml) is the filled-in file for the Odyssey dataset (Ouster OS1-128 rev. 7 LiDAR, iNAT M300 IMU).

## Configuring a platform

Every parameter has a default, and the defaults are the standard configuration, validated on the Odyssey and Newer College benchmarks. A platform file sets only what depends on the platform:

- **Inputs (required).** `imu_topic` (`sensor_msgs/Imu`), `lidar_topic` (`sensor_msgs/PointCloud2`, with per-point timestamps for the deskew) and `base_frame`, the frame whose motion is estimated.
- **Frames and extrinsics.** Without extrinsics in the file, cio_lio looks them up in TF between each sensor frame and `base_frame`. The sensor frames default to the `frame_id` of the first message; override them with `imu_frame` / `lidar_frame`. Otherwise give both `extrinsic_imu2base_quat_xyzw_xyz` and `extrinsic_lidar2base_quat_xyzw_xyz`, the sensor pose in `base_frame` as `[qx, qy, qz, qw, x, y, z]`.
- **LiDAR.** `deskew` (false if the clouds have no per-point timestamps), `min_range`, `max_range`, `lidar_reliable_qos` (true when the publisher is reliable, e.g. `ros2 bag play`), and the `lidar_timestamps.*` overrides if the timestamp autodetection fails.
- **Start-up.** `initialization_phase` (default true) estimates gravity and the IMU biases from the first scan interval, which assumes **the platform starts at rest**. Started while moving, the estimated biases are wrong and stay wrong; then set it false.
- **Computer.** `max_num_threads` (default 2).

A key the node does not know stops the start-up with its name, and so does a value out of range. With the node running, `ros2 param describe /cio_lio_online_node <name>` prints a parameter's description, level and range (the node is `/cio_lio_online_imu_rate_node` with `odom_at_imu_rate:=true`, `/cio_lio_offline_node` with `mode:=offline`).

Transformations are written `transform_<from>2<to>`: they take a vector expressed in `<from>` to `<to>`, $\mathbf{v}^{\mathrm{to}} = {}^{\mathrm{to}}\mathbf{T}_{\mathrm{from}} \mathbf{v}^{\mathrm{from}}$.

### Launch options

`odometry.launch.py` takes its own options on the command line or, except `config_file`, in the YAML (the command line wins). `ros2 launch cio_lio_ros odometry.launch.py -s` lists them.

| Option | Default | |
|---|---|---|
| `config_file` | | the platform file: a flat cio_lio YAML, nested blocks such as `lidar_timestamps:`, or a ROS parameter file (`ros__parameters`) |
| `mode` | `online` | `online` subscribes to the topics; `offline` drains a bag at full speed (`bag_path`, `skip_to_time`) |
| `odom_at_imu_rate` | `false` | with `mode:=online`, also publish IMU-rate odometry on `cio_lio/odom_at_imu_rate` |
| `use_composition` | `false` | with `mode:=online`, load the node as a component (`cio_lio::ros::OnlineNode`) in a `component_container` |
| `namespace` | | ROS namespace of the node and its topics |
| `rviz` | `false` | also start RViz (`rviz2`, not a package dependency) |
| `rviz_config_file` | `config/default.rviz` | the RViz configuration; the default one is filled in with `base_frame` and `odom_frame`, any other file is used as is |
| `log_level` | `info` | |

Any other `name:=value` on the command line goes to the node as a parameter, over the value in the file.

## Outputs

| Topic | Type | When |
|---|---|---|
| `cio_lio/odom` | `nav_msgs/Odometry` | every scan; the pose covariance (odom frame) in `pose.covariance` |
| TF `odom_frame` → `base_frame` | | every scan (`invert_odom_tf` for the opposite) |
| `cio_lio/frame` | `sensor_msgs/PointCloud2` | `publish_deskewed_scan: true`: the deskewed scan |
| `cio_lio/local_map` | `sensor_msgs/PointCloud2` | `publish_local_map: true`, every `publish_map_after` s |
| `cio_lio/markers` | `cio_lio_msgs/Map` | with the local map: the covariance of each cell, drawn by the `cio_lio_rviz/CioLioMapDisplay` RViz display |
| `cio_lio/lidar_acceleration` | `geometry_msgs/AccelStamped` | `publish_lidar_acceleration: true` |
| `cio_lio/odom_at_imu_rate` | `nav_msgs/Odometry` | `odom_at_imu_rate:=true` |
| `cio_lio/bag_progress` | `std_msgs/Float32MultiArray` | `mode:=offline`: percent of the bag processed and seconds remaining |

The names are fixed. To rename them, put the node in a namespace (`namespace:=<ns>`) or add a `remappings:` block to the YAML (`cio_lio/odom: /my_robot/odometry`).

## Parameters

To run cio_lio on a new platform, only the platform parameters below are set; every other one keeps its standard value. The other 23 odometry parameters (tuning, expert, experimental), the ROS node parameters and the Python pipeline options are described in [docs/pages/config.md](docs/pages/config.md). All 31 are defined once, in [`lio_config_fields.hpp`](cio_lio_core/include/cio_lio_core/lio_config_fields.hpp), and both tables are generated from it (`scripts/update_parameter_docs.py`).

<!-- parameters:begin (generated by scripts/update_parameter_docs.py from lio_config_fields.hpp, do not edit) -->

| Parameter | Default | Range | Description |
|---|---|---|---|
| `deskew` | true | true / false | Undistort each scan with the per-point timestamps; off when the LiDAR has none (every point then takes the message time). |
| `min_range` | 1 | [0, 1000] | Points closer than this [m] to the base_frame origin are dropped (vehicle, operator). |
| `max_range` | 100 | [0.1, 1000] | Points farther than this [m] from the base_frame origin are dropped; also the radius of the local map (farther cells are removed). |
| `initialization_phase` | true | true / false | Estimate gravity direction and IMU biases from the IMU between the first two scans. Assumes the platform is at rest; off: identity attitude and zero biases. |
| `max_num_threads` | 2 | [0, 1024] | Cap on the worker threads (TBB); 0 uses every core. |
| `imu_gyro_noise_density` | 3.5e-05 | [0, 1] | Gyroscope white noise density [rad/s/sqrt(Hz)], from the datasheet; used only by the IMU term (deskew) of the pose covariance. |
| `imu_acc_noise_density` | 0.002 | [0, 10] | Accelerometer white noise density [m/s^2/sqrt(Hz)], from the datasheet; used only by the IMU term (deskew) of the pose covariance. |
| `imu_gyro_bias_sigma` | 0.0013 | [0, 1] | Gyroscope bias sigma [rad/s]; used only by the IMU term (deskew) of the pose covariance. |

<!-- parameters:end -->

The node's own parameters (inputs, frames and extrinsics, above) are commented in `platform_template.yaml`; the others (publishing toggles, buffers, results dump, benchmark and debugging options) are in [docs/pages/config.md](docs/pages/config.md#ros-node-parameters).

## Building

- **Dependencies.** If the system dependencies cannot come from rosdep, CMake can fetch them: `--cmake-args -DCIO_LIO_MAP_FETCH_CONTENT_DEPS=ON -DCIO_LIO_CORE_FETCH_CONTENT_DEPS=ON -DCIO_LIO_ROS_FETCH_CONTENT_DEPS=ON` (one flag per package).
- **Debug topics.** `-DCIO_LIO_CORE_ENABLE_DEBUG_TOPICS=ON` (default OFF) adds 12 `cio_lio/debug/*` topics: initial guess, optimized and accepted pose, and per-phase timings. It also adds `LIO::ICPDebugInfo` and the diagnostic columns of `cio_lio_bench`. Keep it OFF on a robot.
- **Bench.** `ros2 run cio_lio_ros cio_lio_bench <bag_dir> <config.yaml> <out_prefix> [start:=s] [scans:=n] [<parameter>:=<value> ...]` replays a bag without ROS communication, one scan after the other, and writes the trajectory (TUM), per-scan timings and covariances.

## Python

The Python package is built from source with scikit-build-core, which fetches the C++ dependencies:

```bash
git clone --recursive https://github.com/Cionix90/cio_lio.git && cd cio_lio
pip install ".[all]"          # or: pip install . rosbags "rerun-sdk>=0.31"
cio_lio -v /path/to/data      # a folder of ROS 1 *.bag files or a ROS 2 bag (metadata.yaml); -v opens rerun
```

`cio_lio --help` lists the options. `cio_lio --dump_config` writes a `config.yaml` to edit and pass back with `--config`: the odometry parameters (same names and defaults as above), the two extrinsics if the data has no TF, and the pipeline options. In Python, `cio_lio.config.LIOConfig` is the same parameter table.

## Benchmark

<p align="center">
  <img src="docs/_static/benchmark/summary.svg" width="70%" alt="Median RPE per metre against median CPU time per scan of cio_lio, RKO-LIO, FAST_LIO and GLIM over 14 streams">
</p>

cio_lio, RKO-LIO, FAST_LIO and GLIM (GPU and CPU backends) ran on 14 streams of the Odyssey and Newer College datasets, each as its ROS 2 node while the bag was replayed in real time. Over the 14 streams, cio_lio's median drift (RPE per metre, 1.92 %) is that of FAST_LIO and GLIM, at 13 ms of CPU per scan against 28-30 ms; its median aligned APE is higher (1.28 m against 0.55-0.86 m). The method, the charts and tables per stream and the data are in [docs/pages/benchmark.md](docs/pages/benchmark.md).

## Reproducibility

- **Same data, same result.** Given the same input, cio_lio gives the same trajectory: two bench runs are bit-identical at 1 thread and agree to 1e-9 m at 2 threads.
- **Offline node.** `mode:=offline` reads every message of the bag and gives the bench's trajectory: use it to compare two versions.
- **Online runs.** They can differ, because of what reaches the node. The IMU subscription is best effort (sensor-data QoS), so on a bag replay some IMU messages can be lost, at the start and during the run; `ros2 bag play -d 3` reduces the loss at the start but does not remove it. With a moving start, the estimate depends on which samples the first scan interval held.

## Contributing

Feedback, bug reports and contributions are welcome — feel free to open an issue or a pull request.

Contributors to this fork: [Jacopo Cioni](https://github.com/Cionix90) ([contributor graph](https://github.com/Cionix90/cio_lio/graphs/contributors)). The majority of the original odometry pipeline comes from [RKO-LIO](https://github.com/PRBonn/rko_lio) and its [contributors](https://github.com/PRBonn/rko_lio/graphs/contributors).

## Acknowledgements

<details>
<summary>RKO-LIO, KISS-ICP, Kinematic-ICP, Bonxai, Odyssey and Newer College datasets, PlotJuggler, Rerun</summary>

This package started as a fork of [RKO-LIO](https://github.com/PRBonn/rko_lio), which is itself inspired by and would not have been possible without the work of [KISS-ICP](https://github.com/PRBonn/kiss-icp) and [Kinematic-ICP](https://github.com/PRBonn/kinematic-icp).

The covariance-informed local map added in this fork is built on top of [Bonxai](https://github.com/facontidavide/Bonxai).

The standard configuration was validated on the [Odyssey dataset](https://odyssey.uni-goettingen.de/) (A. Kurda, S. Steuernagel, L. Jung, M. Baum, [arXiv:2512.14428](https://arxiv.org/abs/2512.14428)) and on the [Newer College dataset](https://ori-drs.github.io/newer-college-dataset/) (L. Zhang, M. Camurri, D. Wisth, M. Fallon, "Multi-Camera LiDAR Inertial Extension to the Newer College Dataset", [arXiv:2112.08854](https://arxiv.org/abs/2112.08854)).

Additionally, this project uses and relies heavily on, either in the package itself or during development, [PlotJuggler](https://github.com/facontidavide/PlotJuggler), [Rerun](https://github.com/rerun-io/rerun), and of course ROS itself.

</details>

## License

CIO-LIO is licensed under the [Apache License 2.0](LICENSE), Copyright (c) 2026 Jacopo Cioni.

It is a fork of [RKO-LIO](https://github.com/PRBonn/rko_lio) (MIT License, Copyright (c) 2025-2026 Meher V.R. Malladi), and the portions derived from it stay available under its MIT License. It also contains code from [KISS-ICP](https://github.com/PRBonn/kiss-icp) and [Open3D](http://www.open3d.org) (MIT), received through RKO-LIO, and uses [Bonxai](https://github.com/facontidavide/Bonxai) (MPL-2.0) as a git submodule.

- **[NOTICE](NOTICE)** holds the attributions.
- **[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)** lists every component (included code, submodule, C++, ROS 2 and Python dependencies, data), with its license, the full text of the MIT licenses of the included code and the notices of the code compiled into the Python wheels.
- **Source files:** each one states its own licenses in its header (`SPDX-License-Identifier`).
