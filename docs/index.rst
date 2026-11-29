CIO-LIO - LiDAR-Inertial Odometry
=================================

.. raw:: html

  <div>
    <p>
      <a href="/LICENSE"><img src="https://img.shields.io/github/license/Cionix90/cio_lio" alt="GitHub License" /></a>
      <a href="/"><img src="https://img.shields.io/github/last-commit/Cionix90/cio_lio" alt="GitHub Last Commit" /></a>
    </p>
  </div>

CIO-LIO is a LiDAR-inertial odometry system, a fork of `RKO-LIO <https://github.com/PRBonn/rko_lio>`_ with a
covariance-aware voxel map built on `Bonxai <https://github.com/facontidavide/Bonxai>`_:

- **The cell model.** With enough scans, each map cell is a plane or a gaussian of its points. The ICP asks each cell
  for its own contribution to the linear system: point-to-plane or Mahalanobis distance, with a Geman-McClure weight.
- **Pose covariance.** Every scan also gets a pose covariance, published with the odometry.
- **Configuration.** The defaults are the standard configuration, validated on the Odyssey and Newer College
  benchmarks; a new platform sets only its topics, frames, extrinsics and range limits.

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
