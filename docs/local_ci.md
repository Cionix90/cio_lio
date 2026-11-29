# Running the CI pipelines locally

The workflows in [`.github/workflows/`](../.github/workflows/) can be run locally with [`act`](https://github.com/nektos/act), which replays GitHub Actions jobs using Docker. This is useful to debug a red pipeline (especially environment-sensitive failures, e.g. CMake-version-specific issues that only show up on certain ROS distro images) without waiting on a push/PR cycle.

## Prerequisites

You need a working Docker daemon and the `act` binary. On a systemd-enabled Linux box (including WSL2 with `systemd=true` in `/etc/wsl.conf`), Docker Engine can be installed directly, no Docker Desktop required:

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

sudo systemctl enable --now docker
sudo usermod -aG docker $USER
# open a new shell (or `newgrp docker`) for the group change to take effect, then:
docker run hello-world
```

Install `act` (no sudo needed if you target a user-writable directory on your `PATH`, e.g. `~/.local/bin`):

```bash
curl -s https://raw.githubusercontent.com/nektos/act/master/install.sh | bash -s -- -b ~/.local/bin
act --version
```

## Listing and running jobs

From `src/cio_lio` (where `.github/workflows/` lives):

```bash
act -l
```

Several workflows share job names (e.g. `check_relevant_changes`), so `act -j <job>` alone is ambiguous — pass `-W <workflow-file>` to disambiguate:

```bash
# docs.yaml's "build" job (despite the workflow name, it's really just a plain
# cio_lio_core Ninja configure/build sanity check — the actual doc-deploy job is
# commented out, see CLAUDE.md):
act -j build -W .github/workflows/docs.yaml -P ubuntu-latest=catthehacker/ubuntu:full-latest

# standalone C++ tests (cio_lio_map + cio_lio_core, via ctest) -- run a single
# matrix leg (see the runner-label caveat below for why):
act -j core_tests -W .github/workflows/core_tests.yaml \
  --matrix os:ubuntu-24.04 \
  -P ubuntu-24.04=catthehacker/ubuntu:full-24.04
```

`ros_build.yaml` holds the steps of the ROS build, called once per distribution by `ros_humble.yaml`, `ros_jazzy.yaml`, `ros_lyrical.yaml` and `ros_rolling.yaml` (one workflow and one README badge each). Its job pins `container: image: osrf/ros:${{ inputs.ros_distro }}-desktop` (e.g. `osrf/ros:jazzy-desktop`), and those images don't ship Node.js — needed by `act` to run JS-based GitHub Actions (like `actions/checkout`) *inside* the container. This breaks the second checkout step with `OCI runtime exec failed: exec: "node": executable file not found in $PATH` (a known upstream `act` limitation on Node-less container images, [nektos/act#107](https://github.com/nektos/act/issues/107)) — not fixable with a `-P`/image-mapping flag, since the image is fixed by the workflow itself.

`local_ci/` in the repo root works around this: it builds a Node-enabled variant of each `osrf/ros:*-desktop` image and provides a local-only copy of the workflow pointing at those images instead.

```bash
# once, from src/cio_lio/local_ci:
./build-node-images.sh jazzy   # or with no args to build all four distros

# a GITHUB_TOKEN is needed too (see the caveat below for why) -- put any valid
# PAT (no special scope needed) in a git-ignored secret file, one line:
# GITHUB_TOKEN=<your-token>
# (the repo's .gitignore already covers any file named .secret/.secrets, anywhere)

# then, from src/cio_lio:
act -j ros_build -W local_ci/ros_build.local.yaml \
  --matrix ros_distro:jazzy --secret-file docs/.secret --pull=false
```

See `local_ci/ros_build.local.yaml`'s header comment for what differs from the real workflow (only `matrix.container_image`; keep the steps themselves in sync by hand if `ros_build.yaml` changes). Alternatively, skip `act` entirely for this job and just reproduce its `colcon build` steps directly in a real ROS-sourced shell (see [Build commands](../../../CLAUDE.md#build-commands) in the workspace `CLAUDE.md`) — faster to iterate on, at the cost of not literally replaying the YAML.

## Caveats specific to this repo

- **`act`'s default runner image lacks build tools.** `act`'s built-in default for `ubuntu-latest` (`catthehacker/ubuntu:act-latest`, the "medium" image) does **not** include `cmake`/`ninja`, which `docs.yaml` and `core_tests.yaml` both rely on being pre-installed (true on GitHub's real hosted runner, not true in act's default image) rather than installing themselves. Fix: pass `-P ubuntu-latest=catthehacker/ubuntu:full-latest` (the "full" image, much closer to GitHub's actual runner — ~17GB, so the first pull is slow/heavy). Without this you'll see `cmake: command not found` (exit code 127).
- **`core_tests.yaml`'s matrix** uses runner labels (`ubuntu-22.04`, `-24.04`, `-26.04`, and their `-arm` variants) that `act` has **no** default image mapping for at all — every leg fails immediately with `invalid reference format`. Rather than mapping all six (the `-arm` ones need emulation on an x86_64 host, and a `full-26.04` tag may not exist yet), restrict the run to one real, known-good leg with `--matrix os:ubuntu-24.04 -P ubuntu-24.04=catthehacker/ubuntu:full-24.04` (as in the example above).
- **`ros_build.yaml`'s checkout of `cio_lio_msgs` needs *some* token, but not for permissions.** `Cionix90/cio_lio_msgs` is a **public** repo (verified via the GitHub API), and the workflow's checkout step has no `token:` input at all — it relies on `actions/checkout`'s default (`github.token`), which is always a valid, non-empty value on real GitHub CI, so the step just works there. Under `act`, though, that default resolves to an *empty* string unless you explicitly supply one, and `actions/checkout@v6` rejects an empty `token` input outright (`Input required and not supplied: token`) even though the repo being cloned is public. So: pass any valid PAT (it needs no specific scope/repo access, since the target repo is public — it only has to authenticate successfully), either via `-s GITHUB_TOKEN=<token>` or (recommended, so it's never typed into a shell history or command you might paste elsewhere) a git-ignored secret file passed with `--secret-file`, one line: `GITHUB_TOKEN=<token>`. Don't pass a syntactically-invalid/garbage value: `act` also uses this same token for its own internal fetch of the `actions/checkout` action bundle from GitHub, and a garbage value breaks *that* fetch too (fails earlier, before your workflow steps even start).
- **`ros_build.yaml` is heavy**: each distribution pulls a multi-GB `osrf/ros:<distro>-desktop` image (or its `local_ci/`-built Node-enabled variant); running all four (humble/jazzy/lyrical/rolling) downloads a lot and eats disk space. Locally, `local_ci/ros_build.local.yaml` runs them as one matrix: run a single leg with `--matrix ros_distro:jazzy` to limit it.
- **`check_relevant_changes` jobs** (used as a `needs:` gate in several workflows) diff against `origin/master` — this only works meaningfully in a real clone with that remote/ref reachable, which a normal local checkout of this repo already has. `local_ci/ros_build.local.yaml` skips this gate entirely (not useful for a deliberate local run).

## Cleaning up

`act` leaves behind the images it pulls/builds (several GB each). Once you're done testing:

```bash
local_ci/cleanup.sh
```

This stops/removes **all** local Docker containers and images, not just this project's — check `docker ps -a` / `docker images` first if you have unrelated Docker usage on the same machine (e.g. `telegraf_resource_monitor`'s `docker-compose.yaml` elsewhere in this workspace) you don't want to lose.
