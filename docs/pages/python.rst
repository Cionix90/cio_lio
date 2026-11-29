Python
======

The Python package runs the odometry on recorded data: the same C++ core as the ROS node, through pybind11, with
dataloaders and a rerun visualizer.

.. contents::
   :local:
   :depth: 2

Setup
-----

cio_lio is not on PyPI; build it from source. The build uses ``scikit-build-core`` and fetches the C++ dependencies
(Eigen, Sophus, TBB, nlohmann_json) with CMake ``FetchContent``; you need Python >= 3.10, a C++20 compiler and
``pip``.

.. code-block:: bash

   git clone --recursive https://github.com/Cionix90/cio_lio.git   # Bonxai is a git submodule
   cd cio_lio
   pip install ".[all]"

``.[all]`` adds the optional packages of the dataloaders and of the visualizer; the minimal set for ROS bags with
visualization is ``pip install . rosbags "rerun-sdk>=0.31"``. A missing optional package is reported when it is
needed. The ``Makefile`` has ``make install`` (all extras) and ``make editable``.

Usage
-----

.. code-block:: bash

   cio_lio /path/to/data          # -v: rerun visualizer; --help: every option

There are three dataloaders: ``rosbag`` (ROS 1 or ROS 2), ``raw`` and ``HeLiPR`` (deprecated). The right one is
picked from the data path; ``-d`` chooses it. Topics and frames come from the bag; ``--imu``, ``--lidar``,
``--base_frame``, ``--imu_frame`` and ``--lidar_frame`` override them.

A YAML configuration is passed with ``--config`` / ``-c``. ``cio_lio --dump_config`` writes the default one to
``config.yaml``:

- the odometry parameters, top-level keys with the same names and defaults as the ROS node (:doc:`config`);
- the extrinsics, needed only if the dataloader cannot read them (e.g. a bag without a static TF tree):

  .. code-block:: yaml

     extrinsic_imu2base_quat_xyzw_xyz:   [0.0, 0.0, 0.0, 1.0,  0.0, 0.0, 0.0]
     extrinsic_lidar2base_quat_xyzw_xyz: [0.0, 0.0, 0.0, 1.0,  0.1, 0.0, 0.05]

  in the format ``[qx, qy, qz, qw, x, y, z]`` (convention: :ref:`data-extrinsics-convention`); values in the file take
  priority over the dataloader's;
- the ``timestamps`` overrides and the pipeline options (``log_dir``, ``run_name``, ``dump_deskewed_scans``).

A key that is not an odometry parameter or a pipeline option stops the run with its name. The default
``initialization_phase: true`` assumes the data starts at rest.

In Python code, ``cio_lio.config.LIOConfig`` is the dataclass of the odometry parameters, generated from the C++
parameter table, and ``cio_lio.lio.LIO`` the odometry itself.

Dataloaders
-----------

.. automodule:: cio_lio.dataloaders.rosbag
   :no-index:

.. automodule:: cio_lio.dataloaders.raw
   :no-index:

.. automodule:: cio_lio.dataloaders.helipr
   :no-index:

Python API
----------

The full module-level API reference is auto-generated: see :doc:`../python/modules`.

.. toctree::
   :hidden:

   ../python/modules
