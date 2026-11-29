#!/usr/bin/env python3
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

"""Writes the odometry parameter tables into README.md and docs/pages/config.rst.

The tables come from cio_lio_parameters (cio_lio_ros), which prints cio_lio_core/lio_config_fields.hpp, the one
definition of the parameters: the documentation is never edited by hand between the markers. docs/pages/config.rst
gets every parameter; README.md only the platform ones (the ones a new sensor setup sets), without the Level column.

usage: scripts/update_parameter_docs.py [--bin <path to cio_lio_parameters>] [--check]
       --bin    default: $(ros2 pkg prefix cio_lio_ros)/lib/cio_lio_ros/cio_lio_parameters
       --check  exit 1 if a file is out of date, without writing it
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def platform_only(table):
    """The rows of level `platform` of a markdown table, without its Level column (the second one)."""
    lines = []
    for line in table.splitlines():
        if not line.startswith("|"):
            lines.append(line)
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        is_row = cells[0].startswith("`")
        if is_row and cells[1] != "platform":
            continue
        del cells[1]
        lines.append("| " + " | ".join(cells) + " |" if cells[0] != "---" else "|" + "---|" * len(cells))
    return "\n".join(lines) + "\n"


def every_row(table):
    return table


# (file, table format, filter, begin marker, end marker)
TARGETS = [
    (ROOT / "README.md", "markdown", platform_only, "<!-- parameters:begin", "<!-- parameters:end -->"),
    (ROOT / "docs" / "pages" / "config.rst", "rst", every_row, ".. parameters:begin", ".. parameters:end"),
]


def default_binary():
    prefix = subprocess.run(["ros2", "pkg", "prefix", "cio_lio_ros"], check=True, capture_output=True, text=True)
    return Path(prefix.stdout.strip()) / "lib" / "cio_lio_ros" / "cio_lio_parameters"


def replace_block(text, begin, end, table, path):
    start = text.find(begin)
    stop = text.find(end)
    if start < 0 or stop < 0 or stop < start:
        sys.exit(f"{path}: markers '{begin}' ... '{end}' not found")
    start = text.index("\n", start) + 1
    return text[:start] + "\n" + table + "\n" + text[stop:]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    binary = args.bin or default_binary()
    stale = []
    for path, fmt, keep, begin, end in TARGETS:
        table = keep(subprocess.run([str(binary), fmt], check=True, capture_output=True, text=True).stdout)
        text = path.read_text()
        updated = replace_block(text, begin, end, table, path)
        if updated != text:
            stale.append(path)
            if not args.check:
                path.write_text(updated)
    for path in stale:
        print(f"{'out of date' if args.check else 'updated'}: {path.relative_to(ROOT)}")
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
