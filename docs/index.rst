CIO-LIO - Covariance Informed Optimization LiDAR-Inertial Odometry
==================================================================

.. raw:: html

  <div>
    <p>
      <a href="https://github.com/Cionix90/cio_lio/actions/workflows/ros_humble.yaml"><img src="https://github.com/Cionix90/cio_lio/actions/workflows/ros_humble.yaml/badge.svg" alt="ROS 2 Humble" /></a>
      <a href="https://github.com/Cionix90/cio_lio/actions/workflows/ros_jazzy.yaml"><img src="https://github.com/Cionix90/cio_lio/actions/workflows/ros_jazzy.yaml/badge.svg" alt="ROS 2 Jazzy" /></a>
      <a href="https://github.com/Cionix90/cio_lio/actions/workflows/ros_lyrical.yaml"><img src="https://github.com/Cionix90/cio_lio/actions/workflows/ros_lyrical.yaml/badge.svg" alt="ROS 2 Lyrical" /></a>
      <a href="https://github.com/Cionix90/cio_lio/actions/workflows/ros_rolling.yaml"><img src="https://github.com/Cionix90/cio_lio/actions/workflows/ros_rolling.yaml/badge.svg" alt="ROS 2 Rolling" /></a>
    </p>
    <p>
      <a href="https://github.com/Cionix90/cio_lio/blob/master/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0" /></a>
      <a href="https://github.com/Cionix90/cio_lio"><img src="https://img.shields.io/github/last-commit/Cionix90/cio_lio" alt="GitHub Last Commit" /></a>
    </p>
  </div>

CIO-LIO is a LiDAR-inertial odometry based on scan-to-map ICP. Each scan is deskewed with the IMU and registered
against a local voxel map, in which every voxel is a cell that models its own points as a plane or a gaussian. The ICP
asks each cell for its contribution to the linear system: point-to-plane or Mahalanobis distance, with a Geman-McClure
weight. This design was chosen for three goals:

- **Accurate odometry.** Each scan is registered against the map, not against the previous scan. Over the 14 streams
  of the :doc:`benchmark <pages/benchmark>`, the median drift (RPE per metre, 1.92 %) is that of FAST_LIO and GLIM;
  the absolute error is higher.
- **Covariances that tell how reliable the estimate is.** The pose covariance of every scan comes from the same linear
  system as the registration, plus the IMU errors of the deskew and a drift term per metre travelled. In a degenerate
  scene, such as a corridor or a tunnel, the directions the cells do not constrain get a large variance. The
  covariance published with the odometry then shows along which directions the estimate cannot be trusted.
- **Low computational cost.** One cell is looked up per point, the ICP runs on a downsampled set of keypoints, and the
  node uses two threads. In the benchmark this costs 13 ms of CPU per scan, less than half of FAST_LIO and GLIM.
  CIO-LIO is meant for robots that have little computing power to spare for localization.

CIO-LIO started as a fork of `RKO-LIO <https://github.com/PRBonn/rko_lio>`_; its map is built on `Bonxai
<https://github.com/facontidavide/Bonxai>`_. The defaults are the standard configuration, validated on the Odyssey
and Newer College benchmarks: a new platform sets only its topics, frames, extrinsics and range limits
(:doc:`pages/config`).

You can use CIO-LIO in two ways:

1. **Online**, on a robot, via the :doc:`ROS package <pages/ros>`. This is the recommended path; it also has an offline
   mode that drains a rosbag at full speed.
2. **Offline**, on recorded data, via the :doc:`Python package <pages/python>`. Convenient for quick experiments and
   analysis.

.. toctree::
   :maxdepth: 1
   :caption: Contents:

   Quickstart <pages/quickstart>
   Data <pages/data>
   ROS <pages/ros>
   Python <pages/python>
   Configuring cio_lio <pages/config>
   Benchmark <pages/benchmark>
   Changelog <pages/changelog_literal>
   License <__LICENSE>
