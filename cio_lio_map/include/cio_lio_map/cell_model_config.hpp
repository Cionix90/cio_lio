#pragma once

#include <cstdint>

namespace cio_lio::map {

    // Map A (TASK.md, Tasks 57-59 and 64): a cell is inactive until it has seen map_min_scans scans, then it is a
    // plane (information along its normal only) or, when thicker than quad_n_cls, a gaussian (full inverse
    // covariance). The numeric values index MapUpdateTiming::models.
    enum class CellModel : std::uint8_t { INACTIVE = 0, PLANE = 1, GAUSSIAN = 2 };

    // Defaults are the shipped configuration (map_A_final.yaml).
    struct CellModelConfig {
        // Point noise sigma [m]: added to the smallest variance (plane) or to the covariance (gaussian).
        double residual_sigma{0.01};
        // Isotropic information added to every active cell.
        double information_floor_delta{1e-3};
        // Plane information 1 / (lambda0 + sigma^2) (true) or 1 / max(lambda0, 1e-6) (false).
        bool quad_n_floor{true};
        // Thickness threshold tau [m]: a cell is a gaussian when lambda0 - 1e-4 > tau^2, lambda0 the smallest
        // eigenvalue of its covariance.
        double quad_n_cls{0.03};
        // Task 85: > 0, a cell thin enough to be a plane stays one only if it is also spread along a second direction,
        // lambda1 - 1e-4 > quad_n_cls_second^2 (lambda1 the middle eigenvalue); otherwise (a line, or a thick plane
        // with an ill-defined normal) it is a gaussian. 0 disables the test.
        double quad_n_cls_second{0.0};
        // Task 85: > 0, relative rule: a cell thin enough to be a plane stays one only if lambda1 > quad_n_ratio *
        // lambda0 (its second direction at least sqrt(quad_n_ratio) times wider than its thickness), otherwise it is
        // a gaussian. lambda2 > quad_n_ratio * lambda0 follows (lambda2 >= lambda1). 0 disables the test.
        double quad_n_ratio{0.0};
        // Scans a cell must have seen before it is an ICP correspondence.
        int map_min_scans{5};
        // The n points a scan puts in one cell weigh min(1, 1/n) each.
        bool map_scan_weight{true};
        // > 0: Geman-McClure weight 1 / (1 + m^2 / k^2)^2 on each contribution, m^2 the residual's squared
        // Mahalanobis norm under the cell information, k this value. 0 disables it.
        double robust_scale{3.0};
    };
}
