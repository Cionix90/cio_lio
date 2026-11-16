#pragma once

#include <cstdint>

namespace cio_lio::map {

    enum class ResidualType : std::uint8_t { P2D, QUAD_N };

    enum class CellModel : std::uint8_t { INACTIVE = 0, PLANE = 1, QUADRIC = 2, GAUSSIAN = 3 };

    // quad_n_cls_mode values, see cio_lio_step.md §3-5.
    enum class ClassificationMode : std::uint8_t {
        THICKNESS_WITH_QUADRIC = 0,
        PLANE_OR_GAUSSIAN_ABSOLUTE = 3,
        PLANE_OR_GAUSSIAN_RELATIVE = 4,
        QUADRIC_OR_GAUSSIAN = 5,
        QUADRIC_OR_GAUSSIAN_MATURE = 6
    };

    struct CellModelConfig {
        ResidualType residual{ResidualType::P2D};
        double residual_sigma{0.05};
        double information_floor_delta{1e-3};
        bool quad_n_floor{true};
        double quad_n_cls{0.03};
        ClassificationMode quad_n_cls_mode{ClassificationMode::THICKNESS_WITH_QUADRIC};
        double quad_n_cls_ratio{0.05};
        double quad_n_sel{0.5};
        int quad_n_fit{2};
        int map_min_scans{5};
        bool map_scan_weight{false};
        int quad_n_mom_cap{0};
        int quad_n_foot_iters{30};
        double quad_prior_sigma_x{0.01};
        double quad_prior_tau_q{0.5};
        double voxel_size{1.0};
        // Task 63 (RPE refinement), all off by default.
        // Plane model: add c * sum_i e_i e_i^T / (lambda_i + sigma^2) over the two in-plane axes, so c in [0, 1]
        // interpolates the plane information (c = 0) towards the gaussian one (c = 1).
        double plane_tangent_weight{0.0};
        // > 0: a cell still below map_min_scans but holding at least this many points contributes with the
        // gaussian information instead of staying inactive.
        int young_min_points{0};
        // > 0: Cauchy weight 1 / (1 + m^2 / k^2) on each contribution, m^2 the residual's squared Mahalanobis
        // norm under the cell information, k this value.
        double robust_scale{0.0};
        // Kernel of robust_scale: 0 Cauchy 1 / (1 + m^2/k^2), 1 Geman-McClure 1 / (1 + m^2/k^2)^2.
        int robust_kernel{0};
        // > 0: per-point noise sigma_eff^2 = sigma^2 + (k * range)^2 in place of sigma^2 (plane, gaussian and
        // quadric weights), range the point's distance from the sensor, k this value (rad).
        double range_sigma{0.0};
        // > 0: classification thresholds move by a factor (1 +- h) away from the cell's current model, so a cell
        // close to a threshold does not switch model at every scan (modes 3, 4, 5, 6).
        double hysteresis{0.0};
        // > 0: an active cell's contribution is scaled by min(1, (scans - map_min_scans + 1) / K).
        int mature_scans{0};
    };

    // Moments are only accumulated where the classification rule can pick a quadric (§6.1 #4).
    constexpr bool quadMomentsNeeded(const CellModelConfig& config) {
        return config.residual == ResidualType::QUAD_N &&
               (config.quad_n_cls_mode == ClassificationMode::THICKNESS_WITH_QUADRIC ||
                config.quad_n_cls_mode == ClassificationMode::QUADRIC_OR_GAUSSIAN ||
                config.quad_n_cls_mode == ClassificationMode::QUADRIC_OR_GAUSSIAN_MATURE);
    }
}
