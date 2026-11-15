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
    };

    // Moments are only accumulated where the classification rule can pick a quadric (§6.1 #4).
    constexpr bool quadMomentsNeeded(const CellModelConfig& config) {
        return config.residual == ResidualType::QUAD_N &&
               (config.quad_n_cls_mode == ClassificationMode::THICKNESS_WITH_QUADRIC ||
                config.quad_n_cls_mode == ClassificationMode::QUADRIC_OR_GAUSSIAN ||
                config.quad_n_cls_mode == ClassificationMode::QUADRIC_OR_GAUSSIAN_MATURE);
    }
}
