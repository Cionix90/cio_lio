# Copyright (c) 2026 Jacopo Cioni.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
# the specific language governing permissions and limitations under the License.

"""Decoding of sensor_msgs/PointCloud2 by the rosbag dataloader, on synthetic messages."""

import array
from types import SimpleNamespace

import numpy as np
import pytest

from cio_lio.dataloaders.utils.ros_read_point_cloud import read_point_cloud

FLOAT32, UINT32, FLOAT64 = 7, 6, 8
NUMPY_TYPE = {FLOAT32: "f4", UINT32: "u4", FLOAT64: "f8"}


def field(name, offset, datatype=FLOAT32, count=1):
    return SimpleNamespace(name=name, offset=offset, datatype=datatype, count=count)


def ouster_like_fields():
    """x, y, z, an intensity the reader must skip, and a uint32 time 't', in a 32-byte point."""
    return [
        field("x", 0),
        field("y", 4),
        field("z", 8),
        field("intensity", 16),
        field("t", 20, UINT32),
    ], 32


def make_cloud(
    values,
    fields,
    point_step,
    width,
    height=1,
    big_endian=False,
    row_padding=0,
    container=bytes,
):
    """A PointCloud2-like message whose points carry ``values`` (dict field name -> array of width * height)."""
    order = ">" if big_endian else "<"
    dtype = np.dtype(
        {
            "names": [f.name for f in fields],
            "formats": [order + NUMPY_TYPE[f.datatype] for f in fields],
            "offsets": [f.offset for f in fields],
            "itemsize": point_step,
        }
    )
    points = np.zeros(width * height, dtype=dtype)
    for name, value in values.items():
        points[name] = value
    rows = points.tobytes()
    row_bytes = width * point_step
    data = b"".join(
        rows[r * row_bytes : (r + 1) * row_bytes] + b"\xab" * row_padding
        for r in range(height)
    )
    if container is np.ndarray:
        data = np.frombuffer(data, dtype=np.uint8)
    elif container is array.array:
        data = array.array("B", data)
    return SimpleNamespace(
        height=height,
        width=width,
        fields=fields,
        is_bigendian=big_endian,
        point_step=point_step,
        row_step=row_bytes + row_padding,
        data=data,
    )


def random_values(count, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "x": rng.uniform(-50, 50, count).astype(np.float32),
        "y": rng.uniform(-50, 50, count).astype(np.float32),
        "z": rng.uniform(-5, 5, count).astype(np.float32),
        "intensity": rng.uniform(0, 255, count).astype(np.float32),
        "t": rng.integers(0, 100_000_000, count).astype(np.uint32),
    }


def expected_points(values):
    return np.column_stack([values["x"], values["y"], values["z"]]).astype(np.float64)


@pytest.mark.parametrize("container", [bytes, np.ndarray, array.array])
@pytest.mark.parametrize("big_endian", [False, True])
def test_reads_points_and_time(container, big_endian):
    fields, point_step = ouster_like_fields()
    values = random_values(7)
    msg = make_cloud(
        values, fields, point_step, width=7, big_endian=big_endian, container=container
    )
    points, timestamps = read_point_cloud(msg)
    assert points.dtype == np.float64 and points.shape == (7, 3)
    assert np.array_equal(points, expected_points(values))
    assert timestamps.dtype == np.float64
    assert np.array_equal(timestamps, values["t"].astype(np.float64))


def test_organized_cloud_with_row_padding():
    fields, point_step = ouster_like_fields()
    values = random_values(4 * 3, seed=1)
    msg = make_cloud(values, fields, point_step, width=4, height=3, row_padding=5)
    points, timestamps = read_point_cloud(msg)
    assert np.array_equal(points, expected_points(values))
    assert np.array_equal(timestamps, values["t"].astype(np.float64))


def test_no_time_field():
    fields = [field("x", 0), field("y", 4), field("z", 8)]
    values = random_values(3, seed=2)
    del values["intensity"], values["t"]
    points, timestamps = read_point_cloud(make_cloud(values, fields, 12, width=3))
    assert np.array_equal(points, expected_points(values))
    assert timestamps is None


def test_first_time_field_in_message_order():
    fields = [
        field("x", 0),
        field("y", 4),
        field("z", 8),
        field("timestamp", 16, FLOAT64),
        field("t", 24, UINT32),
    ]
    values = random_values(3, seed=3)
    del values["intensity"]
    values["timestamp"] = np.array([0.5, 0.25, 0.125])
    _, timestamps = read_point_cloud(make_cloud(values, fields, 32, width=3))
    assert np.array_equal(timestamps, values["timestamp"])


def test_invalid_points_are_kept():
    fields, point_step = ouster_like_fields()
    values = random_values(3, seed=4)
    values["x"][1] = np.nan
    points, _ = read_point_cloud(make_cloud(values, fields, point_step, width=3))
    assert points.shape == (3, 3)
    assert np.array_equal(points, expected_points(values), equal_nan=True)


def test_empty_cloud():
    fields, point_step = ouster_like_fields()
    points, timestamps = read_point_cloud(
        make_cloud(random_values(0), fields, point_step, width=0)
    )
    assert points.shape == (0, 3)
    assert timestamps.shape == (0,)


@pytest.mark.parametrize(
    "fields, message",
    [
        ([field("x", 0), field("y", 4)], "no field 'z'"),
        ([field("x", 0), field("y", 4), field("z", 8, datatype=9)], "unknown datatype"),
        ([field("x", 0), field("y", 4), field("z", 8, count=2)], "count 2"),
    ],
)
def test_bad_fields_raise(fields, message):
    msg = SimpleNamespace(
        height=1,
        width=1,
        fields=fields,
        is_bigendian=False,
        point_step=16,
        row_step=16,
        data=bytes(16),
    )
    with pytest.raises(ValueError, match=message):
        read_point_cloud(msg)
