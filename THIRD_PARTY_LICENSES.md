# Third-party components and licenses

CIO-LIO is licensed under the [Apache License 2.0](LICENSE), Copyright (c) 2026 Jacopo Cioni. This file lists every
component it contains or uses, with its license. The attribution notices required by these licenses are in
[NOTICE](NOTICE) and in the headers of the source files.

Each source file says which licenses apply to it in its first lines (`SPDX-License-Identifier`):

- `Apache-2.0`: written for CIO-LIO;
- `Apache-2.0 AND MIT`: derived from RKO-LIO. The modifications are under Apache-2.0, and RKO-LIO's original code stays
  under its MIT License, whose notice the header reproduces;
- KISS-ICP and Open3D notices: code received through RKO-LIO, under its original MIT License. `MIT` when only the
  namespace and the include paths were renamed; `Apache-2.0 AND MIT`, with an Apache-2.0 note, when CIO-LIO modified
  the code.

## 1. Code included in this repository

| Component | License | Copyright | What CIO-LIO takes from it |
|---|---|---|---|
| [RKO-LIO](https://github.com/PRBonn/rko_lio) | MIT | 2025-2026 Meher V.R. Malladi | CIO-LIO is a fork of it: the odometry pipeline, timestamp processing, deskewing, ROS 2 nodes and utilities, launch file, Python package and dataloaders, tests, CMake and CI setup, documentation |
| [KISS-ICP](https://github.com/PRBonn/kiss-icp) | MIT | 2022 and 2024 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill Stachniss | voxel downsampling, ROS point cloud writing, ROS bag reading (through RKO-LIO) |
| [Open3D](http://www.open3d.org) | MIT | 2018-2021 www.open3d.org | the pybind11 binding of `std::vector<Eigen::Vector3d>` (through RKO-LIO) |

Besides the source files listed below, the parts of the repository without a license header that come from RKO-LIO
(configuration files, documentation pages, CI workflows, `Makefile`, `pyproject.toml`, `rosdoc2.yaml`) are under its MIT
License as well, together with the CIO-LIO modifications under Apache-2.0.

<details>
<summary>Source files derived from RKO-LIO (78)</summary>

- `.cmake-format.py`
- `cio_lio/CMakeLists.txt`
- `cio_lio_core/CMakeLists.txt`
- `cio_lio_core/cmake/compat_target_sources.cmake`
- `cio_lio_core/cmake/dependencies.cmake`
- `cio_lio_core/cmake/dependencies/catch2/catch2.cmake`
- `cio_lio_core/cmake/dependencies/tbb/tbb.cmake`
- `cio_lio_core/cmake/mock_find_package.cmake`
- `cio_lio_core/include/cio_lio_core/cloud_deskewing.hpp`
- `cio_lio_core/include/cio_lio_core/lio.hpp`
- `cio_lio_core/include/cio_lio_core/preprocess_scan.hpp`
- `cio_lio_core/include/cio_lio_core/process_timestamps.hpp`
- `cio_lio_core/include/cio_lio_core/profiler.hpp`
- `cio_lio_core/src/cloud_deskewing.cpp`
- `cio_lio_core/src/lio.cpp`
- `cio_lio_core/src/preprocess_scan.cpp`
- `cio_lio_core/src/process_timestamps.cpp`
- `cio_lio_core/tests/CMakeLists.txt`
- `cio_lio_core/tests/eigen_approx.hpp`
- `cio_lio_core/tests/synthetic_clouds.hpp`
- `cio_lio_core/tests/test_imu_integration.cpp`
- `cio_lio_core/tests/test_preprocess_scan.cpp`
- `cio_lio_core/tests/test_process_timestamps.cpp`
- `cio_lio_core/tests/test_register_scan.cpp`
- `cio_lio_map/CMakeLists.txt`
- `cio_lio_map/cmake/compat_target_sources.cmake`
- `cio_lio_map/cmake/dependencies.cmake`
- `cio_lio_map/cmake/dependencies/catch2/catch2.cmake`
- `cio_lio_map/cmake/dependencies/eigen/eigen.cmake`
- `cio_lio_map/cmake/dependencies/sophus/sophus.cmake`
- `cio_lio_map/cmake/dependencies/tbb/tbb.cmake`
- `cio_lio_map/cmake/mock_find_package.cmake`
- `cio_lio_map/include/cio_lio_map/util.hpp`
- `cio_lio_map/tests/CMakeLists.txt`
- `cio_lio_map/tests/test_interval_stats.cpp`
- `cio_lio_map/tests/test_voxel_down_sample.cpp`
- `cio_lio_ros/CMakeLists.txt`
- `cio_lio_ros/cmake/compat_target_sources.cmake`
- `cio_lio_ros/cmake/dependencies.cmake`
- `cio_lio_ros/cmake/dependencies/json/nlohmann_json.cmake`
- `cio_lio_ros/cmake/mock_find_package.cmake`
- `cio_lio_ros/include/cio_lio_ros/base_node.hpp`
- `cio_lio_ros/include/cio_lio_ros/threaded_node.hpp`
- `cio_lio_ros/include/cio_lio_ros/utils/point_cloud_read.hpp`
- `cio_lio_ros/include/cio_lio_ros/utils/ros_vectors.hpp`
- `cio_lio_ros/include/cio_lio_ros/utils/time.hpp`
- `cio_lio_ros/include/cio_lio_ros/utils/transforms.hpp`
- `cio_lio_ros/include/cio_lio_ros/utils/utils.hpp`
- `cio_lio_ros/launch/odometry.launch.py`
- `cio_lio_ros/src/base_node.cpp`
- `cio_lio_ros/src/offline_node.cpp`
- `cio_lio_ros/src/online_imu_rate_node.cpp`
- `cio_lio_ros/src/online_node.cpp`
- `cio_lio_ros/src/threaded_node.cpp`
- `cio_lio_ros/src/utils/point_cloud_read.cpp`
- `docs/conf.py`
- `python/cio_lio/__init__.py`
- `python/cio_lio/cli.py`
- `python/cio_lio/config.py`
- `python/cio_lio/dataloaders/__init__.py`
- `python/cio_lio/dataloaders/get_dataloader.py`
- `python/cio_lio/dataloaders/raw.py`
- `python/cio_lio/dataloaders/rosbag.py`
- `python/cio_lio/dataloaders/sequencer.py`
- `python/cio_lio/dataloaders/utils/ros_read_point_cloud.py`
- `python/cio_lio/dataloaders/utils/static_tf_tree.py`
- `python/cio_lio/lio.py`
- `python/cio_lio/lio_pipeline.py`
- `python/cio_lio/scoped_profiler.py`
- `python/cio_lio/util.py`
- `python/pybind/CMakeLists.txt`
- `python/pybind/cio_lio_core_pybind.cpp`
- `python/pybind/cio_lio_map_pybind.cpp`
- `tests/python/dataloaders/test_raw.py`
- `tests/python/dataloaders/test_rosbag.py`
- `tests/python/test_imports.py`
- `tests/python/test_lio_pipeline.py`
- `tests/python/test_lio_pybind.py`

</details>

<details>
<summary>Source files from KISS-ICP and Open3D (8)</summary>

- `python/cio_lio/dataloaders/rosbag.py`: KISS-ICP, through RKO-LIO; also in the RKO-LIO list (both MIT notices in
  its header)
- `cio_lio_map/include/cio_lio_map/voxel_down_sample.hpp`: KISS-ICP, modified (the modifications are under Apache-2.0)
- `cio_lio_map/src/voxel_down_sample.cpp`: KISS-ICP, modified (the modifications are under Apache-2.0)
- `cio_lio_ros/include/cio_lio_ros/utils/point_cloud_write.hpp`: KISS-ICP (namespace and include paths renamed)
- `cio_lio_ros/include/cio_lio_ros/utils/rosbag.hpp`: KISS-ICP (namespace and include paths renamed)
- `cio_lio_ros/src/utils/point_cloud_write.cpp`: KISS-ICP (namespace and include paths renamed)
- `cio_lio_ros/src/utils/rosbag.cpp`: KISS-ICP, modified (the modifications are under Apache-2.0)
- `python/pybind/stl_vector_eigen.hpp`: Open3D, modified (the modifications are under Apache-2.0)

</details>

### RKO-LIO

```text
MIT License

Copyright (c) 2025 Meher V.R. Malladi.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

(Some RKO-LIO files carry `Copyright (c) 2026 Meher V.R. Malladi.`: the derived files keep the notice of their
original.)

### KISS-ICP

```text
MIT License

Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill Stachniss.
Copyright (c) 2024 Tiziano Guadagnino, Benedikt Mersch, Ignacio Vizzo, Cyrill Stachniss.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Open3D

```text
The MIT License (MIT)

Copyright (c) 2018-2021 www.open3d.org

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Git submodule

| Component | License | Copyright | Use |
|---|---|---|---|
| [Bonxai](https://github.com/facontidavide/Bonxai) | MPL-2.0 | Contributors to the Bonxai Project; parts Contributors to the OpenVDB Project | the sparse voxel grid of the local map (`cio_lio_map/Bonxai`, not modified) |

The MPL-2.0 is a file-level copyleft: Bonxai's files stay under it, and any change to them must be released under the
MPL-2.0 too. Its text is in `cio_lio_map/Bonxai/LICENSE`.

## 3. C++ dependencies

Not included in the repository. Found on the system (rosdep), or downloaded by CMake when built with
`-DCIO_LIO_*_FETCH_CONTENT_DEPS=ON` (the version fetched in parentheses). The license texts of Sophus, oneTBB,
nlohmann_json and Eigen are also kept next to their fetch scripts in `cio_lio_*/cmake/dependencies/`.

| Component | License | Used by |
|---|---|---|
| [Eigen](https://eigen.tuxfamily.org) (5.0.1) | MPL-2.0 | everything: linear algebra |
| [Sophus](https://github.com/strasdat/Sophus) (1.22.10 / 1.24.6) | MIT | everything: SE(3) / SO(3) |
| [oneTBB](https://github.com/uxlfoundation/oneTBB) (2023.0.0) | Apache-2.0 | `cio_lio_map`, `cio_lio_core`: parallel ICP, map update, pose covariance |
| [nlohmann/json](https://github.com/nlohmann/json) (3.12.0) | MIT | `cio_lio_ros`: configuration and results dump |
| [Catch2](https://github.com/catchorg/Catch2) (3.6.0) | BSL-1.0 | C++ tests only |
| [GTSAM](https://github.com/borglab/gtsam) (4.2) | BSD | optional test only (`CIO_LIO_CORE_BUILD_GTSAM_VALIDATION_TEST`, off by default) |
| [pybind11](https://github.com/pybind/pybind11) | BSD-3-Clause | Python bindings |

### In the binaries

The Python wheels, and any binary build of the ROS packages, contain compiled code of some of these components:
Bonxai, Eigen, Sophus and pybind11 (header-only, compiled in), oneTBB (linked statically: the fetch script builds it
with `BUILD_SHARED_LIBS` off) and, in the ROS node only, nlohmann/json. The wheels carry this file next to `LICENSE`
and `NOTICE`, so the notices go with the binaries.

- **MPL-2.0 (Bonxai, Eigen), not modified.** Their source code is at https://github.com/facontidavide/Bonxai (the
  submodule, commit `9525dba`) and https://gitlab.com/libeigen/eigen (tag `5.0.1` when fetched); the license text is
  at https://mozilla.org/MPL/2.0/.
- **Apache-2.0 (oneTBB).** The same license text as CIO-LIO's, in `LICENSE`.
- **MIT and BSD-3-Clause (Sophus, nlohmann/json, pybind11).** Their texts follow.

#### Sophus

```text
Copyright 2011-2017 Hauke Strasdat
          2012-2017 Steven Lovegrove

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to
deal in the Software without restriction, including without limitation the
rights  to use, copy, modify, merge, publish, distribute, sublicense, and/or
sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
IN THE SOFTWARE.
```

#### nlohmann/json

```text
MIT License

Copyright (c) 2013-2025 Niels Lohmann

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

#### pybind11

```text
Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>, All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Please also refer to the file .github/CONTRIBUTING.md, which clarifies licensing of
external contributions to this project including patches, pull requests, etc.
```

## 4. ROS 2 dependencies (`cio_lio_ros`)

| Component | License |
|---|---|
| `rclcpp`, `rclcpp_components`, `std_msgs`, `sensor_msgs`, `nav_msgs`, `geometry_msgs`, `visualization_msgs`, `rosbag2_cpp`, `rosbag2_storage`, `launch`, `launch_ros`, `ament_index_python`, `ament_cmake` | Apache-2.0 |
| `tf2`, `tf2_ros` | BSD |
| `python3-yaml` (PyYAML) | MIT |
| [`cio_lio_msgs`](https://github.com/Cionix90/cio_lio_msgs) | Apache-2.0 (separate repository, same author) |
| optional: `rviz2` | BSD |
| optional: [`cio_lio_rviz`](https://github.com/Cionix90/cio_lio_rviz) | Apache-2.0 (separate repository, same author; it uses RViz 2, Qt 5 under LGPL v3, OGRE, Eigen: see its NOTICE) |

## 5. Python package

| Component | License | Use |
|---|---|---|
| [scikit-build-core](https://github.com/scikit-build/scikit-build-core) | Apache-2.0 | build |
| [pybind11](https://github.com/pybind/pybind11) | BSD-3-Clause | build |
| [NumPy](https://numpy.org) | BSD-3-Clause | runtime |
| [Typer](https://github.com/fastapi/typer) | MIT | runtime: command line |
| [PyYAML](https://pyyaml.org) | MIT | runtime: configuration |
| [pyquaternion](https://github.com/KieranWynn/pyquaternion) | MIT | runtime |
| [tqdm](https://github.com/tqdm/tqdm) | MPL-2.0 AND MIT | runtime: progress bar |
| [rosbags](https://gitlab.com/ternaris/rosbags) | Apache-2.0 | optional (`[all]`): ROS bag dataloader |
| [Rerun](https://github.com/rerun-io/rerun) (`rerun-sdk`) | MIT OR Apache-2.0 | optional (`[all]`): visualizer |
| [Open3D](https://github.com/isl-org/Open3D) | MIT | optional (`[all]`): saving the deskewed scans (`--dump_deskewed`) |
| [pytest](https://pytest.org) | MIT | tests only |

The licenses of the Python packages are those their projects declare; the installed versions may differ, check
`pip show <package>`.

## 6. Data

| Files | Derived from | License |
|---|---|---|
| `docs/_static/local_map_parking_garage1.webp`, `local_map_marketplace1.webp`, `local_map_forest_road1.webp`, `local_map_inner_city1.webp` | [Odyssey dataset](https://odyssey.uni-goettingen.de/), sequences ParkingGarage1, Marketplace1, ForestRoad1 and InnerCity1. A. Kurda, S. Steuernagel, L. Jung, M. Baum, "Odyssey: An Automotive Lidar-Inertial Odometry Dataset with GNSS-denied situations", [arXiv:2512.14428](https://arxiv.org/abs/2512.14428) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

The animations are renders of the local map cio_lio built from the LiDAR and IMU data of those sequences (changed
material in the sense of CC BY 4.0). They are not covered by the Apache-2.0 license of the code, but by CC BY 4.0,
which allows reuse with the same attribution.
