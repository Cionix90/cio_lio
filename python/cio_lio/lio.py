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
Public interface classes for the pybind.
"""

import numpy as np

from .config import LIOConfig
from .cio_lio_map_pybind import (
    _IntervalStats,
    _Vector3dVector,
    _VectorInt64,
)
from .cio_lio_core_pybind import _LIO


class IntervalStats:
    """Convenience class to compute the interval actual averages"""

    def __init__(self, raw_stats: _IntervalStats):
        self._impl = raw_stats

    @property
    def imu_count(self):
        return self._impl.imu_count

    @property
    def imu_accel_mag_mean(self):
        return self._impl.imu_accel_mag_mean

    @property
    def welford_sum_of_squares(self):
        return self._impl.welford_sum_of_squares

    @property
    def imu_acceleration_sum(self):
        return np.array(self._impl.imu_acceleration_sum)

    @property
    def body_acceleration_sum(self):
        return np.array(self._impl.body_acceleration_sum)

    @property
    def angular_velocity_sum(self):
        return np.array(self._impl.angular_velocity_sum)

    def __repr__(self):
        return (
            f"IntervalStats(imu_count={self.imu_count}, "
            f"imu_accel_mag_mean={self.imu_accel_mag_mean:.6f}, "
            f"welford_sum_of_squares={self.welford_sum_of_squares:.6f}, "
            f"imu_acceleration_sum={self.imu_acceleration_sum}, "
            f"body_acceleration_sum={self.body_acceleration_sum}, "
            f"angular_velocity_sum={self.angular_velocity_sum})"
        )

    def avg_imu_accel(self):
        if self.imu_count == 0:
            return np.zeros(3)
        return self.imu_acceleration_sum / self.imu_count

    def avg_body_accel(self):
        if self.imu_count == 0:
            return np.zeros(3)
        return self.body_acceleration_sum / self.imu_count

    def avg_ang_vel(self):
        if self.imu_count == 0:
            return np.zeros(3)
        return self.angular_velocity_sum / self.imu_count

    def accel_mag_variance(self):
        if self.imu_count < 2:
            return 0.0
        return self.welford_sum_of_squares / (self.imu_count - 1)

    def accel_mag_stddev(self):
        return np.sqrt(self.accel_mag_variance())


def _as_vec3(name: str, v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name}: expected shape (3,), got {arr.shape}")
    return arr


def _as_se3(name: str, T: np.ndarray) -> np.ndarray:
    arr = np.asarray(T, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"{name}: expected shape (4,4), got {arr.shape}")
    return arr


class LIO:
    def __init__(self, config: LIOConfig):
        self.config = config
        self._impl = _LIO(config.to_pybind())

    def __repr__(self):
        return f"LIO with config: {repr(self.config)}"

    def interval_stats(self):
        """Can be useful for introspecting some IMU details."""
        return IntervalStats(self._impl.interval_stats)

    def map_point_cloud(self) -> np.ndarray:
        """return the local map point cloud *in world/odometry frame*"""
        return np.asarray(self._impl.map_point_cloud())

    def pose(self) -> np.ndarray:
        """return the 4x4 transform from the base frame to the world/odometry frame"""
        return np.asarray(self._impl.pose())

    def pose_covariance(self) -> np.ndarray:
        """return the 6x6 covariance of the last pose: body frame, right perturbation, order
        [translation; rotation]. Zero unless config.pose_cov; 100 * I for a scan that was not registered."""
        return np.array(self._impl.pose_covariance())

    def last_pose_cov(self):
        """return the terms of the last scan's pose covariance (config.pose_cov): total, registration, deskew_imu,
        drift_short / drift_long (the drift windows), each 6x6 matrix as a numpy array."""
        return self._impl.last_pose_cov

    def add_imu_measurement(
        self,
        acceleration: np.ndarray,
        angular_velocity: np.ndarray,
        time: int,
        extrinsic_imu2base: np.ndarray | None = None,
    ):
        acc = _as_vec3("acceleration", acceleration)
        gyro = _as_vec3("angular_velocity", angular_velocity)
        if extrinsic_imu2base is None:
            self._impl.add_imu_measurement(acc, gyro, int(time))
            return
        extr = _as_se3("extrinsic_imu2base", extrinsic_imu2base)
        self._impl.add_imu_measurement(extr, acc, gyro, int(time))

    def register_scan(
        self,
        scan: np.ndarray,
        timestamps: np.ndarray,
        extrinsic_lidar2base: np.ndarray | None = None,
    ):
        scan_arr = np.asarray(scan, dtype=np.float64)
        times_arr = np.ascontiguousarray(np.asarray(timestamps), dtype=np.int64)
        if scan_arr.ndim != 2 or scan_arr.shape[1] != 3:
            raise ValueError(f"scan: expected (N,3), got {scan_arr.shape}")
        if times_arr.shape != (scan_arr.shape[0],):
            raise ValueError(
                f"timestamps: expected ({scan_arr.shape[0]},), got {times_arr.shape}"
            )
        scan_vec = _Vector3dVector(scan_arr)
        time_vec = _VectorInt64(times_arr)
        if extrinsic_lidar2base is None:
            ret_scan = self._impl.register_scan(scan_vec, time_vec)
            return np.asarray(ret_scan)
        extr = _as_se3("extrinsic_lidar2base", extrinsic_lidar2base)
        ret_scan = self._impl.register_scan(extr, scan_vec, time_vec)
        return np.asarray(ret_scan)

    def poses_with_timestamps(self):
        timestamps, poses = self._impl.poses_with_timestamps()
        return np.asarray(timestamps), poses

    def covariance_information(self):
        """return per-voxel (mean, covariance, point_count) of the local map, for visualization"""
        return [
            (np.asarray(mean), np.asarray(covariance), point_count)
            for mean, covariance, point_count in self._impl.covariance_information()
        ]

    @property
    def imu_bias(self):
        """estimated (accelerometer, gyroscope) bias, valid once initialization_phase has completed"""
        bias = self._impl.imu_bias
        return np.asarray(bias.accelerometer), np.asarray(bias.gyroscope)

    def last_debug_info(self):
        """ICP debug info for the last registered scan, or None.

        Only available if the C++ backend was built with CIO_LIO_ENABLE_DEBUG_TOPICS.
        """
        if not hasattr(self._impl, "last_debug_info"):
            return None
        return self._impl.last_debug_info
