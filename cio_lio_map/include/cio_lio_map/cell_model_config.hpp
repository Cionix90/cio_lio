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

#include <cstdint>

namespace cio_lio::map {

    // Map A (TASK.md, Tasks 57-59 and 64): a cell is inactive until it has seen map_min_scans scans, then it is a
    // plane (information along its normal only) or, when thicker than quad_n_cls or not spread enough along a second
    // direction (quad_n_ratio), a gaussian (full inverse covariance). The numeric values index MapUpdateTiming::models.
    enum class CellModel : std::uint8_t { INACTIVE = 0, PLANE = 1, GAUSSIAN = 2 };

    // Task 91: the plane information always has the noise floor, 1 / (lambda0 + sigma^2), and the n points a scan
    // puts in one cell always weigh min(1, 1/n) each (the quad_n_floor, map_scan_weight and quad_n_cls_second
    // options were removed, TASK.md Task 91).
    struct CellModelConfig {
        // Point noise sigma [m]: added to the smallest variance (plane) or to the covariance (gaussian).
        double residual_sigma{0.01};
        // Isotropic information added to every active cell.
        double information_floor_delta{1e-3};
        // Thickness threshold tau [m]: a cell is a gaussian when lambda0 - 1e-4 > tau^2, lambda0 the smallest
        // eigenvalue of its covariance.
        double quad_n_cls{0.03};
        // Task 85: > 0, relative rule: a cell thin enough to be a plane stays one only if lambda1 > quad_n_ratio *
        // lambda0 (its second direction at least sqrt(quad_n_ratio) times wider than its thickness), otherwise it is
        // a gaussian. lambda2 > quad_n_ratio * lambda0 follows (lambda2 >= lambda1). 0 disables the test.
        double quad_n_ratio{0.0};
        // Scans a cell must have seen before it is an ICP correspondence.
        int map_min_scans{5};
        // Task 97: a cell younger than map_min_scans with at least YOUNG_CELL_MIN_POINTS points also selects a model
        // (same rules), kept apart from the active one: the ICP uses it only as a fallback when no cell is active
        // (LIO::Config::map_young_cell_fallback). false: young cells have no model, as before.
        bool young_model{false};
        // > 0: Geman-McClure weight 1 / (1 + m^2 / k^2)^2 on each contribution, m^2 the residual's squared
        // Mahalanobis norm under the cell information, k this value. 0 disables it.
        double robust_scale{3.0};
    };
}
