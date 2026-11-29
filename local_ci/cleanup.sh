#!/usr/bin/env bash
# Copyright (c) 2026 Jacopo Cioni.
# SPDX-License-Identifier: Apache-2.0
#
# Removes ALL local Docker containers and images -- not just this project's.
# `act` runs against several multi-GB images (osrf/ros:*-desktop,
# catthehacker/ubuntu:full-*, the local_ci/-built Node variants), so this is
# meant to reclaim that disk space once you're done testing locally.
# See ../docs/local_ci.md.
set -euo pipefail

echo "Stopping and removing all containers..."
containers=$(docker ps -aq | sort -u)
if [ -n "${containers}" ]; then
  docker rm -f ${containers}
else
  echo "  (none)"
fi

echo "Removing all images..."
# sort -u: the same image ID can appear once per tag in `docker images -aq`
# (e.g. two tags pointing at the same image), which would otherwise make
# `docker rmi` try to delete an already-deleted ID a second time.
images=$(docker images -aq | sort -u)
if [ -n "${images}" ]; then
  docker rmi -f ${images}
else
  echo "  (none)"
fi

echo "Done."
