The TL;DR
=========

ROS
---

Supported distributions: ROS 2 Humble, Jazzy, Lyrical and Rolling, built and tested by the CI (see :doc:`ros`). In a
new colcon workspace:

.. code-block:: bash

    mkdir -p ws/src && cd ws
    wget https://raw.githubusercontent.com/Cionix90/cio_lio/master/cio_lio.repos
    vcs import --recursive src < cio_lio.repos
    rosdep install --from-paths src --ignore-src -r -y
    colcon build --packages-up-to cio_lio_ros cio_lio_rviz
    source install/setup.bash
    ros2 launch cio_lio_ros odometry.launch.py config_file:=my_platform.yaml

``my_platform.yaml`` is a copy of ``cio_lio_ros/config/platform_template.yaml`` with your topics, frames and range
limits: every other parameter keeps the standard value. The minimum is ``imu_topic``, ``lidar_topic`` and
``base_frame``, which can also be given on the command line (``imu_topic:=/imu ...``). Add ``rviz:=true`` for
visualization; ``ros2 launch cio_lio_ros odometry.launch.py -s`` lists the launch options.

The default ``initialization_phase: true`` assumes the platform starts at rest.

See :doc:`ROS <ros>` for the details.

Python
------

.. code-block:: bash

    git clone --recursive https://github.com/Cionix90/cio_lio.git && cd cio_lio
    pip install ".[all]"
    cio_lio -v /path/to/data

On a ROS bag, put all its parts in one folder (with ``metadata.yaml`` for ROS 2) and pass the folder. ``-v`` opens the
rerun visualizer. ``cio_lio`` finds topics and TF in the bag; override them with ``--lidar``, ``--imu`` or
``--base_frame``. If the bag has no TF, give the IMU-LiDAR extrinsics in a YAML file (``cio_lio --dump_config`` writes
one to start from) and pass it with ``--config``.

See :doc:`Python <python>` for the details.
