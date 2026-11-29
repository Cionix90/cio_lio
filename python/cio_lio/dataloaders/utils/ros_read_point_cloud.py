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
Decoding of ``sensor_msgs/PointCloud2`` messages into numpy arrays: the x, y, z points and, when the cloud has one,
the per-point time. It reads any object with the fields of the message (``rosbags`` or ``rclpy`` messages), so it
needs no ROS installation.
"""

import numpy as np

__TIMESTAMP_ATTRIBUTE_NAMES__ = ["time", "timestamps", "timestamp", "t"]

# Numpy type of each sensor_msgs/PointField datatype code (INT8 = 1 ... FLOAT64 = 8, fixed by the message definition).
_POINT_FIELD_NUMPY_TYPES = {
    1: "i1",
    2: "u1",
    3: "i2",
    4: "u2",
    5: "i4",
    6: "u4",
    7: "f4",
    8: "f8",
}


def _point_dtype(msg, names: list[str]) -> np.dtype:
    """Structured type of one point (``point_step`` bytes) that exposes only the named fields."""
    fields = {field.name: field for field in msg.fields}
    byte_order = ">" if msg.is_bigendian else "<"
    formats = []
    offsets = []
    for name in names:
        field = fields.get(name)
        if field is None:
            raise ValueError(
                f"PointCloud2 has no field '{name}' (fields: {list(fields)})"
            )
        if field.datatype not in _POINT_FIELD_NUMPY_TYPES:
            raise ValueError(
                f"PointCloud2 field '{name}' has unknown datatype {field.datatype}"
            )
        if field.count != 1:
            raise ValueError(
                f"PointCloud2 field '{name}' has count {field.count}, expected 1"
            )
        formats.append(byte_order + _POINT_FIELD_NUMPY_TYPES[field.datatype])
        offsets.append(field.offset)
    return np.dtype(
        {
            "names": names,
            "formats": formats,
            "offsets": offsets,
            "itemsize": msg.point_step,
        }
    )


def _point_bytes(msg) -> np.ndarray:
    """The bytes of the ``width * height`` points, without the padding a row may have past ``width * point_step``."""
    data = np.frombuffer(msg.data, dtype=np.uint8)
    row_bytes = msg.width * msg.point_step
    if msg.row_step == row_bytes or msg.height <= 1:
        return data[: msg.height * row_bytes]
    rows = data[: msg.height * msg.row_step].reshape(msg.height, msg.row_step)
    return np.ascontiguousarray(rows[:, :row_bytes]).reshape(-1)


def read_point_cloud(msg) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Points and per-point times of a ``sensor_msgs/PointCloud2`` message.

    :return: ``(points, timestamps)``.
        points: float64 array (N, 3) of x, y, z, in the order of the message, invalid (NaN) points included.
        timestamps: float64 array (N,) of the first field named as in ``__TIMESTAMP_ATTRIBUTE_NAMES__``, in the
        message's own unit; None if the cloud has no such field.
    """
    time_field = next(
        (
            field.name
            for field in msg.fields
            if field.name in __TIMESTAMP_ATTRIBUTE_NAMES__
        ),
        None,
    )
    names = ["x", "y", "z"] + ([time_field] if time_field is not None else [])
    dtype = _point_dtype(msg, names)
    num_points = msg.width * msg.height
    if num_points == 0:
        cloud = np.zeros(0, dtype=dtype)
    else:
        cloud = np.frombuffer(_point_bytes(msg), dtype=dtype, count=num_points)
    points = np.column_stack([cloud["x"], cloud["y"], cloud["z"]]).astype(np.float64)
    if time_field is None:
        return points, None
    return points, cloud[time_field].astype(np.float64)
