ROS
===

Supported distributions: ROS 2 Humble, Jazzy, Lyrical and Rolling. On each of them a CI workflow
(``.github/workflows/ros_<distribution>.yaml``, steps in ``ros_build.yaml``) builds ``cio_lio_msgs`` and the packages of this repository and runs the C++
tests of ``cio_lio_map`` and ``cio_lio_core``. The RViz display (``cio_lio_rviz``) and the benchmark ran on Jazzy.

.. contents::
   :local:
   :depth: 2

Setup
-----

cio_lio needs three repositories: ``cio_lio`` (the packages ``cio_lio_map``, ``cio_lio_core`` and ``cio_lio_ros``, with
Bonxai as a git submodule), ``cio_lio_msgs`` (the covariance map message) and ``cio_lio_rviz`` (its RViz display,
optional). ``cio_lio.repos`` lists them for vcstool. In a new colcon workspace:

.. code-block:: bash

   mkdir -p ws/src && cd ws
   wget https://raw.githubusercontent.com/Cionix90/cio_lio/master/cio_lio.repos
   vcs import --recursive src < cio_lio.repos
   rosdep install --from-paths src --ignore-src -r -y
   colcon build --packages-up-to cio_lio_ros cio_lio_rviz

With cio_lio already cloned in ``src/``, ``vcs import --recursive --skip-existing src < src/cio_lio/cio_lio.repos``
fetches the other two.

The system dependencies are CMake (>= 3.28 recommended), Eigen, Sophus, TBB and nlohmann_json; rosdep installs them
from the ``package.xml`` files. RViz is not a dependency: install ``rviz2`` to use ``rviz:=true``.

CMake options
^^^^^^^^^^^^^

- ``CIO_LIO_MAP_FETCH_CONTENT_DEPS``, ``CIO_LIO_CORE_FETCH_CONTENT_DEPS``, ``CIO_LIO_ROS_FETCH_CONTENT_DEPS``
  (default OFF): fetch the dependencies with CMake ``FetchContent`` instead of using the system ones, one flag per
  package:

  .. code-block:: bash

     colcon build --packages-up-to cio_lio_ros --cmake-args -DCIO_LIO_MAP_FETCH_CONTENT_DEPS=ON \
       -DCIO_LIO_CORE_FETCH_CONTENT_DEPS=ON -DCIO_LIO_ROS_FETCH_CONTENT_DEPS=ON

- ``CIO_LIO_CORE_ENABLE_DEBUG_TOPICS`` (default OFF): adds ``LIO::ICPDebugInfo`` and 12 ``cio_lio/debug/*`` topics
  (initial guess, optimized and accepted pose, per-phase timings), and the diagnostic columns of ``cio_lio_bench``. For
  development; keep it off on a robot.

``colcon.pkg`` builds in Release and exports the compile commands.

Usage
-----

Everything goes through ``odometry.launch.py``, with a platform file:

.. code-block:: bash

   ros2 launch cio_lio_ros odometry.launch.py config_file:=/path/to/my_platform.yaml

The platform file is a copy of ``config/platform_template.yaml`` (installed in ``share/cio_lio_ros/config``), filled in
for the sensors. It holds only platform parameters: every other parameter keeps the standard value, the default (see
:doc:`config`). ``config/ros_default.yaml`` is the file for the Odyssey dataset. The three inputs ``imu_topic``,
``lidar_topic`` and ``base_frame`` are required, in the file or on the command line.

Any ``name:=value`` that is not a launch option goes to the node as a parameter, over the value in the file. A
parameter the node does not know stops the start-up with its name; ``ros2 param describe /cio_lio_online_node
<name>`` prints a parameter's description, level and range, and parameters are read-only.

Launch options
^^^^^^^^^^^^^^

Given on the command line or, except ``config_file``, in the platform file (the command line wins).
``ros2 launch cio_lio_ros odometry.launch.py -s`` lists them.

- ``config_file``: a flat cio_lio YAML, nested blocks such as ``lidar_timestamps:``, or a ROS parameter file
  (``<node>: ros__parameters:``).
- ``mode`` (``online``): ``online`` subscribes to the topics, ``offline`` drains a bag at full speed (see
  :ref:`offline-mode`).
- ``odom_at_imu_rate`` (``false``): with ``mode:=online``, also publish IMU-rate odometry (see
  :ref:`imu-rate-odometry`).
- ``use_composition`` (``false``): with ``mode:=online``, load the node as a component, ``cio_lio::ros::OnlineNode``
  (or ``OnlineImuRateNode``), in a ``component_container``. The two components can also be loaded into a robot's own
  container.
- ``namespace``: ROS namespace of the node and of its topics.
- ``rviz`` (``false``), ``rviz_config_file`` (``config/default.rviz``): also start RViz; with the default
  configuration the fixed and target frames are patched from ``odom_frame`` / ``base_frame``, and the deskewed scan
  and the local map are published.
- ``log_level`` (``info``).

Frames and extrinsics
^^^^^^^^^^^^^^^^^^^^^

With a TF tree that holds the sensor frames, and messages whose ``frame_id`` matches it, nothing else is needed: the
sensor frames come from the messages and the extrinsics from TF. Otherwise set ``imu_frame`` / ``lidar_frame``, or
both extrinsics in the platform file:

.. code-block:: yaml

   # only in a file, not on the command line
   extrinsic_imu2base_quat_xyzw_xyz:   [0.0, 0.0, 0.0, 1.0,  0.0, 0.0, 0.0]
   extrinsic_lidar2base_quat_xyzw_xyz: [0.0, 0.0, 0.0, 1.0,  0.1, 0.0, 0.05]

The format is ``[qx, qy, qz, qw, x, y, z]``, with the convention of :ref:`data-extrinsics-convention`.

The default ``initialization_phase: true`` estimates roll, pitch and the IMU biases from the IMU between the first two
scans, and assumes the platform is at rest meanwhile. For a platform that is already moving when cio_lio starts, set it
false.

Published topics
^^^^^^^^^^^^^^^^

The names are fixed; rename them with a ``remappings:`` block in the platform file, default name: new name
(``cio_lio/odom: /my_robot/odometry``), or with ``namespace:=``.

- ``cio_lio/odom`` -- ``nav_msgs/Odometry``, every scan. The twist is in ``base_frame``, the pose covariance (odom
  frame) in ``pose.covariance``. The TF ``odom_frame`` -> ``base_frame`` goes with it (``invert_odom_tf`` for the
  opposite).
- ``cio_lio/frame`` -- ``sensor_msgs/PointCloud2``, with ``publish_deskewed_scan: true``: the deskewed scan.
- ``cio_lio/local_map`` -- ``sensor_msgs/PointCloud2``, with ``publish_local_map: true``: the map, every
  ``publish_map_after`` seconds.
- ``cio_lio/markers`` -- ``cio_lio_msgs/Map``, with the local map: the covariance of each cell. In RViz, add a
  ``cio_lio_rviz/CioLioMapDisplay`` display on this topic to draw the cells as ellipsoids.
- ``cio_lio/lidar_acceleration`` -- ``geometry_msgs/AccelStamped``, with ``publish_lidar_acceleration: true``: the linear
  acceleration of ``base_frame``, noisy (a second derivative of the registered poses).
- ``cio_lio/odom_at_imu_rate`` -- ``nav_msgs/Odometry``, with ``odom_at_imu_rate:=true``.
- ``cio_lio/bag_progress`` -- with ``mode:=offline``: percentage of the bag processed and ETA.

.. _imu-rate-odometry:

IMU-rate odometry
^^^^^^^^^^^^^^^^^

``odom_at_imu_rate:=true`` (online only) runs the sequential node, which also publishes, at every IMU message, the
state integrated from the IMU on top of the last registered pose (reset at every scan). The TF stays at the LiDAR rate
unless ``seq.tf_at_imu_rate: true``. The IMU-rate output is raw integration between scans and needs well synchronised
IMU and LiDAR streams; smooth it (e.g. with an EKF) before using it downstream.

.. _offline-mode:

Offline mode
^^^^^^^^^^^^

``mode:=offline`` with ``bag_path:=<bag directory>`` reads the bag directly, at full speed instead of the recorded
pacing (``skip_to_time:=`` skips ahead).

.. code-block:: bash

   ros2 launch cio_lio_ros odometry.launch.py config_file:=/path/to/my_platform.yaml \
       mode:=offline bag_path:=/path/to/bag

.. note::
   For benchmarks, ``cio_lio_bench <bag_dir> <config.yaml> <out_prefix> [start:=s] [scans:=n]
   [<parameter>:=<value> ...]`` replays a bag without ROS communication, one scan after the other, so that two runs
   on the same bag give the same trajectory. It writes the trajectory (TUM), per-scan timings and covariances. The
   offline mode above reads every message too and gives the bench's trajectory. Replaying a bag online with
   ``ros2 bag play`` is not repeatable: the IMU subscription is best effort (sensor-data QoS), so some IMU messages
   can be lost, at the start and during the run. ``-d 3`` lets discovery complete before the first messages, which
   reduces the loss at the start but does not remove it.

Per-point timestamps
^^^^^^^^^^^^^^^^^^^^

If start-up stops with ``TimestampProcessingConfig does not cover this particular case of data``, set the overrides
of "LiDAR per-point timestamps" in :doc:`config` (``lidar_timestamps.multiplier_to_seconds``, ``lidar_timestamps.force_absolute``,
``lidar_timestamps.force_relative``).

References
----------

- :doc:`../generated/index` -- C++ API (Doxygen).
- :doc:`../__PACKAGE` -- ``package.xml``.

.. toctree::
   :hidden:

   ../generated/index
   ../__PACKAGE
