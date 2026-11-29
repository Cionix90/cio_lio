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

#include "cio_lio_ros/utils/truth_init.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace cio_lio::ros::utils {

    namespace {
        // The IMU samples read before a scan's message end ~0.1 s before its last point time.
        constexpr double IMU_WINDOW_S = 0.25;
        constexpr double MAX_TRUTH_LAG_S = 0.3;
    }

    std::optional<TruthInit> truthInitAt(const std::vector<TruthSample>& truth,
                                         const std::vector<cio_lio::map::ImuControl>& imu, double time) {
        if (truth.size() < 3) {
            return std::nullopt;
        }
        auto center = std::find_if(truth.begin(), truth.end(),
                                   [time](const TruthSample& s) { return s.time >= time; });
        if (center == truth.end() || center + 1 == truth.end()) {
            // Live streams deliver ground truth after the scan: use the latest samples if recent enough.
            if (time - truth.back().time > MAX_TRUTH_LAG_S) {
                return std::nullopt;
            }
            center = truth.end() - 2;
        }
        if (center == truth.begin()) {
            center = truth.begin() + 1;
        }
        const TruthSample& previous = *(center - 1);
        const TruthSample& current = *center;
        const TruthSample& next = *(center + 1);
        const Eigen::Matrix3d world_to_body = current.pose.so3().matrix().transpose();
        const Eigen::Vector3d v_previous =
            (current.pose.translation() - previous.pose.translation()) / (current.time - previous.time);
        const Eigen::Vector3d v_next = (next.pose.translation() - current.pose.translation()) / (next.time - current.time);
        const Eigen::Vector3d accel_body =
            world_to_body * (v_next - v_previous) / (0.5 * (next.time - previous.time));

        Eigen::Vector3d specific_force = Eigen::Vector3d::Zero();
        int count = 0;
        for (const auto& sample : imu) {
            if (std::abs(std::chrono::duration<double>(sample.time).count() - time) < IMU_WINDOW_S) {
                specific_force += sample.acceleration;
                ++count;
            }
        }
        if (count == 0) {
            return std::nullopt;
        }
        TruthInit init;
        init.velocity_body = world_to_body * 0.5 * (v_previous + v_next);
        const Eigen::Vector3d up = specific_force / count - accel_body;
        init.attitude = Sophus::SO3d(Eigen::Quaterniond::FromTwoVectors(up, Eigen::Vector3d::UnitZ()));
        return init;
    }
}
