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

Citation
^^^^^^^^

CIO-LIO builds on the odometry method of the RKO-LIO paper; if you use this work, please consider citing it (`RA-L <https://doi.org/10.1109/LRA.2026.3685966>`_ | `arXiv <https://arxiv.org/abs/2509.06593>`_):

.. code-block:: bibtex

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

The :doc:`paper supplementary material <suppl>` page collects extra figures and explanations pertaining to the same paper.

.. toctree::
   :maxdepth: 1
   :caption: Contents:

   Quickstart <pages/quickstart>
   Data <pages/data>
   ROS <pages/ros>
   Python <pages/python>
   Configuring cio_lio <pages/config>
   Changelog <pages/changelog_literal>
   License <__LICENSE>
