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

from typing import Literal

SensorKind = Literal["imu", "lidar"]


class LidarIMUSequencer:
    """
    Wraps a dataloader and yields data in processing order:
    LiDAR frames only when sufficient IMU coverage is available (latest
    IMU.time > LiDAR.end_time_ns). Maintains internal buffers and returns
    data sequentially.

    Input format: ("imu", {time, accel, gyro}) or ("lidar", {start_time_ns, end_time_ns, scan, timestamps})
    Output format: same as above but sorted as per imu_time and lidar_end_time_ns
    """

    def __init__(self, dataloader):
        self.dataloader = dataloader
        self.data_it = iter(dataloader)
        # Each: dict with keys 'time', 'accel', 'gyro'
        self.imu_buffer: list[dict] = []
        # Each: dict with keys 'start_time_ns', 'end_time_ns', 'scan', 'timestamps'
        self.lidar_buffer: list[dict] = []

    def __len__(self):
        return len(self.dataloader)

    def _buffers_ready(self):
        "if true, there's at least one valid lidar and imu data sequence"
        return (
            self.lidar_buffer
            and self.imu_buffer
            and self.imu_buffer[-1]["time"] > self.lidar_buffer[0]["end_time_ns"]
        )

    def _read_next_from_wrapped_loader(self):
        "reads the next data point and appends to the appropriate buffer"
        try:
            kind, data = next(self.data_it)
        except StopIteration:
            raise

        if kind == "imu":
            self.imu_buffer.append(data)
        elif kind == "lidar":
            self.lidar_buffer.append(data)

    def __iter__(self):
        while True:
            if self._buffers_ready():
                frame = self.lidar_buffer.pop(0)
                imus_to_process = [
                    imu for imu in self.imu_buffer if imu["time"] < frame["end_time_ns"]
                ]
                for imu in imus_to_process:
                    yield ("imu", imu)

                yield ("lidar", frame)

                self.imu_buffer = [
                    imu for imu in self.imu_buffer if imu["time"] >= frame["end_time_ns"]
                ]

            try:
                # buffers dont have valid data to process so
                self._read_next_from_wrapped_loader()
            except StopIteration:
                break

    def __repr__(self):
        return "LidarIMUSequencer wrapping " + self.dataloader.__repr__()

    @property
    def extrinsics(self):
        return self.dataloader.extrinsics
