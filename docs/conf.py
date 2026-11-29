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

project = "CIO-LIO"
html_title = "CIO-LIO: Covariance Informed Optimization LiDAR-Inertial Odometry"
html_short_title = "CIO-LIO"

html_theme = "alabaster"
rosdoc2_settings = {"override_theme": False}
html_static_path = ["_static"]
html_css_files = [
    "custom.css",
]

html_sidebars = {
    "**": [
        "about.html",
        "searchfield.html",
        "navigation.html",
    ]
}

html_theme_options = {
    "description": "Covariance Informed Optimization LiDAR-Inertial Odometry",
    "fixed_sidebar": "true",
    # "github_banner": "true",
    "github_button": "true",
    "github_user": "Cionix90",
    "github_repo": "cio_lio",
    "github_type": "star",
    # No ROS Index / PyPI links: cio_lio is on neither yet (checked 2026-11-29).
    "extra_nav_links": {
        "GitHub": "https://github.com/Cionix90/cio_lio",
    },
    "show_relbar_bottom": "true",
}

from datetime import date

copyright = f"{date.today().year} Jacopo Cioni"

autodoc_mock_imports = [
    "numpy",
    "pyquaternion",
    "typer",
    "pyyaml",
    "tqdm",
    "rich",
    "rosbags",
    "open3d",
    "rerun",
    "cio_lio_pybind",
    "cio_lio.cio_lio_pybind",
    "cio_lio.dataloaders.utils",
]
pkgs_to_mock = [
    "numpy",
    "pyquaternion",
    "typer",
    "pyyaml",
    "tqdm",
    "rich",
    "rosbags",
    "open3d",
    "rerun",
    "cio_lio_pybind",
    ".cio_lio_pybind",
    "cio_lio.cio_lio_pybind",
    "cio_lio.dataloaders.utils",
]

# The pages the README links to (pages/config.md, pages/benchmark.md) are Markdown, so that GitHub shows them whole;
# MyST reads them here, and its heading anchors are the ones GitHub makes (#ros-node-parameters, ...).
extensions = ["sphinx.ext.napoleon", "myst_parser"]
myst_heading_anchors = 3

import os
import subprocess
import sys


def run_apidoc(app):
    module_dir = sys.path[0]
    output_dir = os.path.join(app.srcdir, "python")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Run sphinx-apidoc command line tool
    subprocess.run(
        [
            "sphinx-apidoc",
            "-o",
            output_dir,
            module_dir,
            "--force",
            "--separate",
        ],
        check=True,
    )


def setup(app):
    app.connect("builder-inited", run_apidoc)
