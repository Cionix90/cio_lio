project = "CIO-LIO"
html_title = "CIO-LIO: Lidar-inertial odometry without sensor-specific modeling"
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
    "description": "Lidar-inertial odometry",
    "fixed_sidebar": "true",
    # "github_banner": "true",
    "github_button": "true",
    "github_user": "PRBonn",
    "github_repo": "cio_lio",
    "github_type": "star",
    "extra_nav_links": {
        "ROS Index": "https://index.ros.org/p/cio_lio/",
        "PyPI": "https://pypi.org/project/cio-lio/",
        "GitHub": "https://github.com/PRBonn/cio_lio",
    },
    "show_relbar_bottom": "true",
}

from datetime import date

copyright = f"{date.today().year} Meher Malladi"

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
    "cio_lio.dataloaders.helipr_file_reader_pybind",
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
    "cio_lio.dataloaders.helipr_file_reader_pybind",
    "cio_lio.dataloaders.utils",
]

extensions = ["sphinx.ext.napoleon"]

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
