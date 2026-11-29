# Copyright (c) 2026 Jacopo Cioni.
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
# the specific language governing permissions and limitations under the License.
#
# This file is derived from RKO-LIO (https://github.com/PRBonn/rko_lio), distributed under the following
# license:
#
# MIT License
#
# Copyright (c) 2025 Meher V.R. Malladi.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import dataclasses

import pytest

from cio_lio import cio_lio_core_pybind, cio_lio_map_pybind
from cio_lio.cio_lio_core_pybind import _LIOConfig
from cio_lio.config import TimestampConfig
from cio_lio.lio import LIO, LIOConfig


def test_lioconfig_creation():
    config = LIOConfig()
    assert config is not None


def test_lioconfig_attributes():
    config = LIOConfig(max_range=50.0)
    config.voxel_size = 2.0
    config.deskew = False

    assert config.voxel_size == 2.0
    assert config.max_range == 50.0
    assert config.deskew is False


def test_lio_init_with_config():
    config = LIOConfig()
    lio_obj = LIO(config)
    assert lio_obj is not None


def test_lioconfig_mirrors_the_cpp_table():
    # Task 91: the dataclass is generated from the C++ parameter table: same 31 names in the same order (Task 97 added
    # map_young_cell_fallback), the C++ defaults, and every name a property of the C++ config.
    names = [name for name, _level, _description in _LIOConfig.fields()]
    assert len(names) == 31
    assert [config_field.name for config_field in dataclasses.fields(LIOConfig)] == names
    defaults = _LIOConfig()
    config = LIOConfig()
    for name in names:
        assert getattr(config, name) == getattr(defaults, name)
    levels = {level for _name, level, _description in _LIOConfig.fields()}
    assert levels == {"platform", "tuning", "expert", "experimental"}
    # The removed options are gone (TASK.md Task 91, step 0).
    for removed in ("max_points_per_voxel", "use_decoupled_downsampling", "single_cell_search", "pose_cov_debug"):
        assert removed not in names
        with pytest.raises(TypeError):
            LIOConfig(**{removed: True})


def test_lioconfig_round_trip_to_pybind():
    config = LIOConfig(preprocess_voxel_size=0.25, icp_voxel_multiplier=4, pose_cov=True, quad_n_ratio=20.0,
                       map_update_min_translation=0.2, map_update_min_rotation=2.0, velocity_filter_gain=0.7,
                       pose_cov_drift_trans=1e-3, pose_cov_drift_pitch=2.6e-5)
    cpp_config = config.to_pybind()
    for config_field in dataclasses.fields(LIOConfig):
        assert getattr(cpp_config, config_field.name) == getattr(config, config_field.name)


def test_lioconfig_validate_rejects_out_of_range_values():
    LIOConfig(preprocess_voxel_size=0.25, icp_voxel_multiplier=4).to_pybind().validate()
    with pytest.raises(ValueError, match="icp_voxel_multiplier"):
        LIOConfig(icp_voxel_multiplier=0).to_pybind().validate()
    with pytest.raises(ValueError, match="min_range"):
        LIOConfig(min_range=10.0, max_range=5.0).to_pybind().validate()
    # The LIO constructor validates as well.
    with pytest.raises(ValueError, match="velocity_filter_gain"):
        LIO(LIOConfig(velocity_filter_gain=1.5))


def test_pose_covariance_exposed():
    # Task 73: the covariance of the last pose and its terms read as 6x6 numpy arrays (all zero before the first scan).
    config = LIOConfig(pose_cov=True, preprocess_voxel_size=0.25, icp_voxel_multiplier=4)
    lio_obj = LIO(config)
    assert lio_obj.pose_covariance().shape == (6, 6)
    terms = lio_obj.last_pose_cov()
    assert terms.valid is False
    for name in ("total", "registration", "deskew_imu", "drift_short", "drift_long"):
        assert getattr(terms, name).shape == (6, 6)
    assert terms.velocity_sensitivity.shape == (6, 3)


def test_process_timestamps_returns_absolute_times():
    # Task 100: the rosbag dataloader's call. The core module returns a std::vector<int64_t>, bound once in the map
    # module: the binding must be global there, or the return fails with "Unregistered type".
    header_ns = 1_700_000_000_000_000_000
    relative_s = cio_lio_map_pybind._VectorDouble([0.0, 0.05, 0.1])
    start_ns, end_ns, absolute_ns = cio_lio_core_pybind._process_timestamps(
        relative_s, header_ns, TimestampConfig().to_pybind()
    )
    assert (start_ns, end_ns) == (header_ns, header_ns + 100_000_000)
    assert list(absolute_ns) == [header_ns, header_ns + 50_000_000, header_ns + 100_000_000]
