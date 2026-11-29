#!/usr/bin/env bash
# Copyright (c) 2026 Jacopo Cioni.
# SPDX-License-Identifier: Apache-2.0
#
# Builds Node-enabled variants of the osrf/ros:*-desktop images used by
# ros_build.yaml (one per distribution), tagged for use by ros_build.local.yaml under `act`.
# See ../docs/local_ci.md.
#
# Usage:
#   ./build-node-images.sh              # builds all four distros
#   ./build-node-images.sh jazzy rolling # builds only the given distros
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

all_distros=(humble jazzy lyrical rolling)
distros=("${@:-${all_distros[@]}}")

for distro in "${distros[@]}"; do
  base_image="osrf/ros:${distro}-desktop"
  tag="cio-lio-act/ros-${distro}-desktop-node:latest"
  echo "==> Building ${tag} (from ${base_image})"
  docker build --build-arg BASE_IMAGE="${base_image}" -f Dockerfile.ros-node -t "${tag}" .
done
