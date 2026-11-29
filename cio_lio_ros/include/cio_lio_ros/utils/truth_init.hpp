// Copyright (c) 2026 Jacopo Cioni.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
// on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
// the specific language governing permissions and limitations under the License.

#pragma once

#include "cio_lio_map/util.hpp"
#include <Eigen/Core>
#include <optional>
#include <sophus/se3.hpp>
#include <vector>

namespace cio_lio::ros::utils {

    struct TruthSample {
        double time;
        Sophus::SE3d pose;
    };

    // Start-up state for a sequence that does not begin at rest (the init_v_truth of cio_lio_step.md):
    // body-frame velocity from ground truth, attitude from IMU specific force minus truth acceleration.
    struct TruthInit {
        Eigen::Vector3d velocity_body{Eigen::Vector3d::Zero()};
        Sophus::SO3d attitude;
    };

    // Needs ground truth on both sides of `time` and IMU samples within 0.25 s of it; nullopt otherwise.
    std::optional<TruthInit> truthInitAt(const std::vector<TruthSample>& truth,
                                         const std::vector<cio_lio::map::ImuControl>& imu, double time);
}
