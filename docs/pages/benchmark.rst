Benchmark
=========

cio_lio is compared with RKO-LIO (the project it was forked from), FAST_LIO and GLIM (its GPU and its CPU backend) on
14 LiDAR-inertial streams of two public datasets. The comparison covers accuracy, as drift and absolute error against
the ground truth, and cost, as CPU time and memory. Each configuration ran once on each stream, in November 2026.

.. figure:: ../_static/benchmark/summary.svg
   :width: 640
   :alt: Median RPE per metre against median CPU time per scan of the five configurations. cio_lio has the lowest CPU
         time, about 13 ms per scan, at a median drift close to FAST_LIO and GLIM; RKO-LIO costs about 30 times more.

   Median over the 14 streams of the drift (RPE per metre) and of the CPU time per scan. The per-stream values are in
   the charts and tables below.

.. contents::
   :local:
   :depth: 2

How the benchmark was run
-------------------------

Online replay
~~~~~~~~~~~~~

Every algorithm runs as its ROS 2 node, as it would on a robot, while the dataset bag is replayed in real time:

.. code-block:: bash

   ros2 bag play <bag> --read-ahead-queue-size 7000 --delay 3

- **One algorithm at a time** on the machine. For cio_lio, the node is the online node
  (``ros2 launch cio_lio_ros odometry.launch.py config_file:=<platform file>``): the bench and the offline node, which
  read the bag as fast as they can, are not used here.
- **Start.** ``--delay 3`` gives DDS three seconds to match publishers and subscribers before the first message.
- **QoS of the clouds.** cio_lio and GLIM subscribe reliable (``lidar_reliable_qos: true`` for cio_lio) and receive the
  bag as recorded. RKO-LIO and FAST_LIO subscribe best effort in their code, so for them the replay publishes the
  clouds best effort, as a live driver does.
- **End.** After the bag, the run waits until the node uses less than 5 % of a core for 2 s (at most 3 minutes), so a
  node that fell behind the bag finishes its backlog.
- **Valid runs.** A run with odometry for fewer than 85 % of the scans (a node that stopped receiving clouds) is
  discarded and run again.
- **Recorded.** The odometry, the ground truth of the bag (Odyssey) and the figures of the node's process.

Configurations
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 14 22 64

   * - Configuration
     - Version
     - Settings
   * - cio_lio
     - ``332397a``
     - The standard configuration (the C++ defaults, see :doc:`config`) with a platform file: topics, frames and
       identity extrinsics (the bags give the IMU and the clouds in the same frame), and for Newer College the noise
       densities of the Ouster's IMU, which only change the pose covariance. Odyssey: ``config/map_A_final.yaml``
       (``ros_default.yaml`` without the live outputs). 2 threads.
   * - RKO-LIO
     - ``0b6f8d0``
     - Its ``ros_default.yaml`` with the platform values; local map and deskewed scan not published. Voxel 0.5 m, 20
       points per voxel, 12 threads.
   * - FAST_LIO
     - ``a4743b0``
     - One file per sensor setup (Ouster 128 and 16 rings on Odyssey, OS0-128 on Newer College), odometry only. On
       Odyssey a point type with the per-point time in seconds, on Newer College the upstream Ouster point type.
   * - GLIM (GPU)
     - glim ``5468781``, glim_ros ``c15f870``
     - Its default configuration with the sensor values, GPU odometry (VGICP on CUDA). 2 threads.
   * - GLIM (CPU)
     - same
     - The same with the CPU backend (the ``*_cpu.json`` odometry, sub-mapping and global-mapping files). 2 threads.

Metrics
~~~~~~~

Trajectories are evaluated with `evo <https://github.com/MichaelGrupp/evo>`_, translation only:

- **RPE per frame** and **RPE per metre:** the relative error over segments of one scan and of one metre. Per metre it
  is shown as a percentage of the distance, the drift.
- **APE:** the absolute error against the ground truth. On this page it is the RMSE after an SE(3) alignment (Umeyama,
  no scale) on every stream, so the two datasets read the same way. The official values of the benchmark are
  unaligned on Odyssey, whose ground truth starts at identity like the odometry, and SE(3)-aligned on Newer College,
  whose ground truth is in the frame of the survey map; ``runs.csv`` has both.
- **Ground truth.** Odyssey: the ``/odyssey/gt_pose`` topic of the bag. Newer College: the dataset's ground-truth file,
  matched within 5 ms. FAST_LIO stamps its odometry at the last point of the scan, between two ground-truth samples:
  when more than 5 % of the poses have no sample within 1 ms, the ground truth is interpolated at the odometry stamps
  and matched within 1 ms. This applies to FAST_LIO's runs.
- **CPU time per scan:** the user and system CPU time of the node's process (all its threads) over the run, divided by
  the scans in the bag. From telegraf's ``procstat`` input, every second.
- **Memory:** the mean resident memory (RSS) of the process.
- **GPU:** telegraf's ``nvidia_smi`` input, for GLIM. The figures are for the whole GPU: the machine did not give them
  per process.
- **Diverged:** a run whose RPE per metre is above 10 %.

Machine
~~~~~~~

Intel Core i9-14900K (24 cores, 32 threads), 32 GB of RAM, NVIDIA GeForce RTX 4070; Ubuntu 24.04 and ROS 2 Jazzy, in
a Docker container.

Reading the results
~~~~~~~~~~~~~~~~~~~

- **In short.** Over the 14 streams, cio_lio's median drift (RPE per metre, 1.92 %) is that of FAST_LIO and GLIM
  (1.93 % and 1.94 %) at less than half their CPU time per scan (13 ms against 28-30 ms). Its median aligned APE is
  higher (1.28 m against 0.55 m for FAST_LIO and 0.86 m for GLIM), and it diverges on one stream, ParkingGarage1 with
  16 rings.
- **One run each.** An online replay is not bit-reproducible: a best-effort IMU subscription, such as cio_lio's, can
  lose messages, and with a moving start the initialization depends on which ones arrive (README,
  "Reproducibility"). Differences of a few percent are within that noise.
- **Moving starts** (InnerCity1, Marketplace1, ParkingGarage1, Quad Medium, Park). cio_lio estimates gravity and the
  IMU biases from the first scan interval assuming the platform is at rest (``initialization_phase``).
- **CountryRoad1** is an 8.8 km loop on which every configuration ends tens of metres away (aligned APE 14-69 m).
- **16 rings.** Both GLIM backends diverge on the four streams with their default configuration, and cio_lio diverges
  on ParkingGarage1 (16).

Results
-------

.. figure:: ../_static/benchmark/accuracy.svg
   :width: 100%
   :alt: Dot plot of the RPE per metre and of the aligned APE of the five configurations on each of the 14 streams,
         on log scales.

   Accuracy on each stream, log scales. The numbers are in the tables below.

.. figure:: ../_static/benchmark/computation.svg
   :width: 100%
   :alt: Dot plot of the CPU time per scan, log scale, and of the mean resident memory of the five configurations on
         each of the 14 streams.

   Cost on each stream. RKO-LIO runs with 12 threads, cio_lio and GLIM with 2.

.. benchmark:begin

.. Generated by benchmark/docs_benchmark/make_benchmark_docs.py (development workspace) from the runs in
.. ../_static/benchmark/runs.csv: do not edit by hand.

Summary
~~~~~~~

.. list-table:: Median over the 14 streams
   :header-rows: 1
   :widths: 14 20 10 12 12 10 22

   * - Configuration
     - Version
     - RPE/m [%]
     - APE, aligned [m]
     - CPU per scan [ms]
     - RSS [MiB]
     - RPE/m > 10 %
   * - cio_lio
     - ``332397a``
     - 1.92
     - 1.28
     - 13.1
     - 384
     - 1 (ParkingGarage1 (16))
   * - RKO-LIO
     - ``0b6f8d0``
     - 2.68
     - 2.24
     - 415
     - 163
     - 0
   * - FAST_LIO
     - ``a4743b0``
     - 1.93
     - 0.550
     - 30.3
     - 339
     - 0
   * - GLIM (GPU)
     - ``glim 5468781, glim_ros c15f870``
     - 1.94
     - 0.859
     - 27.9
     - 595
     - 4 (CountryRoad1 (16), ForestRoad1 (16), InnerCity1 (16), ParkingGarage1 (16))
   * - GLIM (CPU)
     - ``glim 5468781, glim_ros c15f870``
     - 2.11
     - 1.23
     - 33.5
     - 584
     - 4 (CountryRoad1 (16), ForestRoad1 (16), InnerCity1 (16), ParkingGarage1 (16))

The CPU figures leave out the GPU, which GLIM (GPU) also uses. The GPU figures are for the whole GPU (see the method): with GLIM (GPU) its mean use was 4.7-9.8 % and its memory 862-1209 MiB over the streams, with GLIM (CPU) 0.0-12.9 % and 699-1011 MiB.

Streams
~~~~~~~

.. list-table:: The 14 streams
   :header-rows: 1
   :widths: 20 14 22 12 12 10

   * - Sequence
     - Dataset
     - LiDAR
     - Duration [s]
     - Length [m]
     - Start
   * - CountryRoad1
     - Odyssey
     - Ouster OS1-128
     - 691
     - 8766
     - at rest
   * - ForestRoad1
     - Odyssey
     - Ouster OS1-128
     - 346
     - 1620
     - at rest
   * - InnerCity1
     - Odyssey
     - Ouster OS1-128
     - 295
     - 1261
     - moving
   * - Marketplace1
     - Odyssey
     - Ouster OS1-128
     - 306
     - 1064
     - moving
   * - ParkingGarage1
     - Odyssey
     - Ouster OS1-128
     - 224
     - 598
     - moving
   * - CountryRoad1 (16)
     - Odyssey
     - 16 rings of the OS1-128
     - 691
     - 8766
     - at rest
   * - ForestRoad1 (16)
     - Odyssey
     - 16 rings of the OS1-128
     - 346
     - 1620
     - at rest
   * - InnerCity1 (16)
     - Odyssey
     - 16 rings of the OS1-128
     - 295
     - 1261
     - moving
   * - ParkingGarage1 (16)
     - Odyssey
     - 16 rings of the OS1-128
     - 224
     - 598
     - moving
   * - Quad Easy
     - Newer College
     - Ouster OS0-128
     - 199
     - 247
     - at rest
   * - Quad Medium
     - Newer College
     - Ouster OS0-128
     - 191
     - 260
     - moving
   * - Quad Hard
     - Newer College
     - Ouster OS0-128
     - 188
     - 237
     - at rest
   * - Cloister
     - Newer College
     - Ouster OS0-128
     - 279
     - 429
     - at rest
   * - Park
     - Newer College
     - Ouster OS0-128
     - 1572
     - 2397
     - moving

Accuracy per stream
~~~~~~~~~~~~~~~~~~~

The lowest value of each row is in bold.

.. list-table:: RPE per metre, translation [%]
   :header-rows: 1
   :widths: 22 12 12 12 12 12

   * - Sequence
     - cio_lio
     - RKO-LIO
     - FAST_LIO
     - GLIM (GPU)
     - GLIM (CPU)
   * - CountryRoad1
     - **1.36**
     - 1.51
     - 1.36
     - 1.56
     - 2.18
   * - ForestRoad1
     - **1.45**
     - 1.69
     - 1.51
     - 1.97
     - 2.23
   * - InnerCity1
     - 1.55
     - 1.70
     - **1.13**
     - 1.25
     - 1.38
   * - Marketplace1
     - 1.31
     - 2.06
     - 1.16
     - 1.13
     - **1.00**
   * - ParkingGarage1
     - 1.20
     - 1.92
     - **1.13**
     - 1.19
     - 1.32
   * - CountryRoad1 (16)
     - 2.25
     - **1.80**
     - 1.92
     - 432
     - 472
   * - ForestRoad1 (16)
     - **1.80**
     - 2.36
     - 2.70
     - 23.10
     - 25.96
   * - InnerCity1 (16)
     - 3.78
     - 3.00
     - **1.44**
     - 48.74
     - 36.93
   * - ParkingGarage1 (16)
     - 59.95
     - 5.00
     - **2.24**
     - 86.19
     - 36.95
   * - Quad Easy
     - 2.03
     - 3.18
     - 2.02
     - 1.92
     - **1.44**
   * - Quad Medium
     - 2.18
     - 4.69
     - 2.22
     - 2.20
     - **1.70**
   * - Quad Hard
     - **3.50**
     - 5.31
     - 3.64
     - 3.67
     - 3.90
   * - Cloister
     - 3.34
     - 8.23
     - 2.29
     - **1.84**
     - 2.04
   * - Park
     - 1.75
     - 8.29
     - 1.93
     - **1.56**
     - 1.84

.. list-table:: RPE per frame, translation [cm]
   :header-rows: 1
   :widths: 22 12 12 12 12 12

   * - Sequence
     - cio_lio
     - RKO-LIO
     - FAST_LIO
     - GLIM (GPU)
     - GLIM (CPU)
   * - CountryRoad1
     - **1.16**
     - 1.32
     - 1.17
     - 1.36
     - 1.89
   * - ForestRoad1
     - **0.68**
     - 0.90
     - 0.74
     - 1.01
     - 1.33
   * - InnerCity1
     - 0.88
     - 0.88
     - **0.49**
     - 0.56
     - 0.57
   * - Marketplace1
     - 0.85
     - 1.12
     - 0.45
     - 0.46
     - **0.38**
   * - ParkingGarage1
     - 0.61
     - 1.01
     - 0.38
     - 0.38
     - **0.36**
   * - CountryRoad1 (16)
     - 1.97
     - **1.61**
     - 1.65
     - 102.1
     - 104.1
   * - ForestRoad1 (16)
     - **0.94**
     - 1.28
     - 1.28
     - 7.97
     - 8.98
   * - InnerCity1 (16)
     - 1.69
     - 1.41
     - **0.65**
     - 13.3
     - 11.6
   * - ParkingGarage1 (16)
     - 11.0
     - 1.90
     - **0.69**
     - 14.1
     - 7.28
   * - Quad Easy
     - 0.68
     - 2.20
     - 0.56
     - 0.55
     - **0.35**
   * - Quad Medium
     - 0.82
     - 3.42
     - 0.63
     - 0.73
     - **0.47**
   * - Quad Hard
     - 1.09
     - 3.01
     - 0.90
     - 0.81
     - **0.77**
   * - Cloister
     - 1.40
     - 4.75
     - 0.60
     - 0.49
     - **0.43**
   * - Park
     - 0.79
     - 5.15
     - 0.66
     - 0.55
     - **0.46**

.. list-table:: APE after SE(3) alignment, translation RMSE [m]
   :header-rows: 1
   :widths: 22 12 12 12 12 12

   * - Sequence
     - cio_lio
     - RKO-LIO
     - FAST_LIO
     - GLIM (GPU)
     - GLIM (CPU)
   * - CountryRoad1
     - 34.9
     - 69.2
     - 14.7
     - **14.5**
     - 23.4
   * - ForestRoad1
     - 1.89
     - 2.84
     - 2.03
     - **1.19**
     - 1.78
   * - InnerCity1
     - 2.44
     - **1.54**
     - 1.70
     - 1.56
     - 2.21
   * - Marketplace1
     - 0.675
     - 1.25
     - **0.344**
     - 0.425
     - 0.417
   * - ParkingGarage1
     - 0.335
     - 0.130
     - **0.108**
     - 0.365
     - 0.377
   * - CountryRoad1 (16)
     - 85.6
     - 160
     - **51.2**
     - 975
     - 967
   * - ForestRoad1 (16)
     - **2.59**
     - 11.6
     - 3.65
     - 46.5
     - 50.2
   * - InnerCity1 (16)
     - 2.98
     - 49.5
     - **0.755**
     - 95.2
     - 66.6
   * - ParkingGarage1 (16)
     - 8.17
     - 3.44
     - **1.32**
     - 13.2
     - 11.8
   * - Quad Easy
     - 0.078
     - 0.071
     - 0.068
     - 0.070
     - **0.062**
   * - Quad Medium
     - 0.059
     - 0.078
     - 0.057
     - 0.058
     - **0.047**
   * - Quad Hard
     - **0.049**
     - 0.076
     - 0.058
     - 0.079
     - 0.133
   * - Cloister
     - 0.132
     - 1.65
     - 0.085
     - **0.062**
     - 0.145
   * - Park
     - 0.514
     - 58.3
     - **0.311**
     - 0.524
     - 0.676

Cost per stream
~~~~~~~~~~~~~~~

The lowest value of each row is in bold.

.. list-table:: CPU time per scan [ms]
   :header-rows: 1
   :widths: 22 12 12 12 12 12

   * - Sequence
     - cio_lio
     - RKO-LIO
     - FAST_LIO
     - GLIM (GPU)
     - GLIM (CPU)
   * - CountryRoad1
     - **24.3**
     - 664
     - 87.9
     - 33.3
     - 47.7
   * - ForestRoad1
     - **25.2**
     - 716
     - 96.0
     - 34.3
     - 58.0
   * - InnerCity1
     - **20.8**
     - 559
     - 66.0
     - 31.2
     - 40.0
   * - Marketplace1
     - **17.5**
     - 655
     - 55.2
     - 30.3
     - 39.2
   * - ParkingGarage1
     - **14.2**
     - 226
     - 37.1
     - 29.5
     - 36.7
   * - CountryRoad1 (16)
     - **6.2**
     - 82.8
     - 21.8
     - 21.9
     - 30.1
   * - ForestRoad1 (16)
     - **6.2**
     - 126
     - 25.2
     - 22.8
     - 34.1
   * - InnerCity1 (16)
     - **5.0**
     - 92.9
     - 17.6
     - 22.0
     - 26.4
   * - ParkingGarage1 (16)
     - **3.0**
     - 43.3
     - 10.4
     - 19.6
     - 20.1
   * - Quad Easy
     - **13.4**
     - 548
     - 33.9
     - 24.7
     - 32.9
   * - Quad Medium
     - **12.5**
     - 647
     - 29.9
     - 27.0
     - 35.6
   * - Quad Hard
     - **11.6**
     - 281
     - 25.8
     - 24.9
     - 31.7
   * - Cloister
     - **12.8**
     - 216
     - 21.4
     - 28.9
     - 27.1
   * - Park
     - **13.6**
     - 654
     - 30.8
     - 29.3
     - 32.5

.. list-table:: Resident memory (RSS), mean [MiB]
   :header-rows: 1
   :widths: 22 12 12 12 12 12

   * - Sequence
     - cio_lio
     - RKO-LIO
     - FAST_LIO
     - GLIM (GPU)
     - GLIM (CPU)
   * - CountryRoad1
     - 727
     - **603**
     - 877
     - 659
     - 775
   * - ForestRoad1
     - 559
     - **398**
     - 831
     - 647
     - 631
   * - InnerCity1
     - 504
     - **289**
     - 512
     - 656
     - 660
   * - Marketplace1
     - **408**
     - 494
     - 447
     - 652
     - 616
   * - ParkingGarage1
     - 390
     - **214**
     - 282
     - 624
     - 586
   * - CountryRoad1 (16)
     - 525
     - **162**
     - 530
     - 582
     - 601
   * - ForestRoad1 (16)
     - 392
     - **164**
     - 501
     - 582
     - 577
   * - InnerCity1 (16)
     - 378
     - **121**
     - 336
     - 569
     - 550
   * - ParkingGarage1 (16)
     - 284
     - **124**
     - 199
     - 517
     - 485
   * - Quad Easy
     - 129
     - **94**
     - 212
     - 584
     - 579
   * - Quad Medium
     - 134
     - **105**
     - 207
     - 583
     - 582
   * - Quad Hard
     - 159
     - **106**
     - 193
     - 598
     - 551
   * - Cloister
     - 143
     - **119**
     - 217
     - 591
     - 541
   * - Park
     - **244**
     - 320
     - 342
     - 640
     - 640

.. benchmark:end

Data
----

Every number on this page comes from `runs.csv <../_static/benchmark/runs.csv>`_: one row per configuration and
stream, with the version, the date and the official metrics. The streams come from the `Odyssey dataset
<https://odyssey.uni-goettingen.de/>`_ (A. Kurda, S. Steuernagel, L. Jung, M. Baum, `arXiv:2512.14428
<https://arxiv.org/abs/2512.14428>`_, CC BY 4.0) and from the `Newer College dataset
<https://ori-drs.github.io/newer-college-dataset/>`_, its multi-camera extension (L. Zhang, M. Camurri, D. Wisth, M.
Fallon, `arXiv:2112.08854 <https://arxiv.org/abs/2112.08854>`_, CC BY-NC-SA 4.0). The 16-ring streams are 16 of the
128 rings of the Odyssey ``_multichannel`` bags, with the same IMU and ground truth. This page reports results only;
no data of the datasets is included.
