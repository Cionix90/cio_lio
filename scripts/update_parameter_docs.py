#!/usr/bin/env python3
# MIT License
#
# Copyright (c) 2025 Jacopo Cioni.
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
"""Writes the odometry parameter table into README.md and docs/pages/config.rst (TASK.md Task 94).

The table comes from cio_lio_parameters (cio_lio_ros), which prints cio_lio_core/lio_config_fields.hpp, the one
definition of the parameters: the documentation is never edited by hand between the markers.

usage: scripts/update_parameter_docs.py [--bin <path to cio_lio_parameters>] [--check]
       --bin    default: $(ros2 pkg prefix cio_lio_ros)/lib/cio_lio_ros/cio_lio_parameters
       --check  exit 1 if a file is out of date, without writing it
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [
    (ROOT / "README.md", "markdown", "<!-- parameters:begin", "<!-- parameters:end -->"),
    (ROOT / "docs" / "pages" / "config.rst", "rst", ".. parameters:begin", ".. parameters:end"),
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
    for path, fmt, begin, end in TARGETS:
        table = subprocess.run([str(binary), fmt], check=True, capture_output=True, text=True).stdout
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
