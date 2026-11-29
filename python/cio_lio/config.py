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

"""
The C++ backend (`cio_lio::core::process_timestamps`) tries to automatically
decide whether a LiDAR timestamp sequence is **absolute** (already aligned to
wall-clock time) or **relative** (offsets that must be shifted by the message
header time). If the data cannot be confidently classified as either, a
`std::runtime_error` is thrown:

.. code-block::

    Runtime Error: TimestampProcessingConfig does not cover this particular
    case of data. Please investigate, modify the config, or open an issue.


When this error occurs, you can potentially adjust the `timestamps` section of your
configuration file to fix the issue. Specifying one of `force_absolute` or `force_relative` should do the trick.

Example (default configuration)
-------------------------------

.. code-block:: yaml

    your other configuration keys here
    timestamps:
      multiplier_to_seconds: 0.0
      force_absolute: false
      force_relative: false

Description of parameters
--------------------------

- ``multiplier_to_seconds``:

    Factor applied to raw timestamp values to convert them to seconds.
    Seconds and nanoseconds are detected automatically when this is 0.0 (default).
    Specify this for any other case.
    For example, if timestamps are in microseconds, use ``1e-6``.

- ``force_absolute``:

    If set, timestamps are always treated as absolute, bypassing heuristics.

- ``force_relative``:

    If set, timestamps are always interpreted as relative to the LiDAR message header time, bypassing heuristics.

.. note::

    First, absolute timestamps are checked for. Then, relative. If the heuristics are still not satisfied, then the above described error is thrown.
"""

from dataclasses import asdict, dataclass, field, fields, make_dataclass
from pathlib import Path

from .cio_lio_core_pybind import (
    _LIOConfig,
    _TimestampProcessingConfig,
)
from .util import error_and_exit


@dataclass
class TimestampConfig:
    multiplier_to_seconds: float = 0.0
    force_absolute: bool = False
    force_relative: bool = False

    def to_pybind(self) -> _TimestampProcessingConfig:
        cfg = _TimestampProcessingConfig()
        for field in fields(self):
            setattr(cfg, field.name, getattr(self, field.name))
        return cfg

    def to_dict(self):
        return asdict(self)


def _lio_config_spec():
    """(name, type, field) of every LIO::Config parameter, in the order of the C++ table (lio_config_fields.hpp), with
    the defaults of a freshly built C++ config: nothing is repeated here (TASK.md Task 91)."""
    defaults = _LIOConfig()
    return [
        (name, type(getattr(defaults, name)), field(default=getattr(defaults, name)))
        for name, _level, _description in _LIOConfig.fields()
    ]


def _lio_config_doc():
    defaults = _LIOConfig()
    lines = [
        "LIO configuration options, generated from the C++ parameter table (cio_lio_core/lio_config_fields.hpp).",
        "",
        "Parameters",
        "----------",
    ]
    for name, level, description in _LIOConfig.fields():
        value = getattr(defaults, name)
        lines.append(f"{name} : {type(value).__name__}, default {value!r} [{level}]")
        lines.append(f"    {description}")
    return "\n".join(lines)


def _lio_config_to_pybind(self) -> _LIOConfig:
    cfg = _LIOConfig()
    for config_field in fields(self):
        setattr(cfg, config_field.name, getattr(self, config_field.name))
    return cfg


def _lio_config_to_dict(self):
    return asdict(self)


LIOConfig = make_dataclass(
    "LIOConfig",
    _lio_config_spec(),
    namespace={"to_pybind": _lio_config_to_pybind, "to_dict": _lio_config_to_dict},
)
LIOConfig.__doc__ = _lio_config_doc()
LIOConfig.__module__ = __name__


@dataclass
class PipelineConfig:
    """
    Configuration for the LIOPipeline, wrapping both LIO- and timestamp-related configs.

    Parameters
    ----------
    lio : dict or LIOConfig
    timestamps : dict or TimestampProcessingConfig
        Configuration for timestamp preprocessing.
    extrinsic_imu2base : np.ndarray[4,4] or None, optional
        Extrinsic transform from IMU frame to base frame.
    extrinsic_lidar2base : np.ndarray[4,4] or None, optional
        Extrinsic transform from lidar frame to base frame.
    viz : bool, default False
        Enable visualization using rerun.
    dump_deskewed_scans : bool, default False
        Save deskewed scans to disk.
    log_dir : Path, default "results"
        Directory to store trajectory results.
    run_name : str, default "cio_lio_run"
        Name of the current run.
    """

    lio: LIOConfig | None = None
    timestamps: TimestampConfig | None = None
    extrinsic_imu2base_quat_xyzw_xyz: list | None = None
    extrinsic_lidar2base_quat_xyzw_xyz: list | None = None
    viz: bool = False
    dump_deskewed_scans: bool = False
    log_dir: Path = Path("results")
    run_name: str | None = None

    def __post_init__(self):
        if self.lio is None:
            self.lio = LIOConfig()
        if self.timestamps is None:
            self.timestamps = TimestampConfig()
        self.log_dir = Path(self.log_dir)

    @classmethod
    def from_dict(cls, args: dict):
        lio_args = args.pop("lio", {})
        ts_args = args.pop("timestamps", {})

        pipeline_args = {}
        for field in fields(cls):
            fname = field.name
            if fname in ("lio", "timestamps"):
                continue
            if fname in args:
                pipeline_args[fname] = args.pop(fname)

        lio_valid_names = [f.name for f in fields(LIOConfig)]
        for arg in args:
            if arg not in lio_valid_names:
                error_and_exit(
                    "Config argument", arg, "is not a valid key. Please remove."
                )
        lio_args.update(args)

        return cls(
            lio=LIOConfig(**lio_args),
            timestamps=TimestampConfig(**ts_args),
            **pipeline_args,
        )

    def to_dict(self):
        res = asdict(self)
        res["log_dir"] = res["log_dir"].as_posix()
        return res
