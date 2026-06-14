#pragma once
#include "util.hpp"
namespace cio_lio  {
    class LIO {
    public:
    /** Configuration parameters for odometry. */
    struct Config {
        /** Enable scan deskewing. */
        bool deskew = true;

        /** Maximum number of ICP iterations. */
        size_t max_iterations = 100;

        /** Size of voxel grid (m). */
        double voxel_size = 1.0;

        /** Max points per voxel. */
        int max_points_per_voxel = 20;

        /** Maximum lidar range (m). */
        double max_range = 100.0;

        /** Minimum lidar range (m). */
        double min_range = 1.0;

        /** ICP convergence threshold. */
        double convergence_criterion = 1e-5;

        /** Max distance for correspondences (m). */
        double max_correspondence_distance = 0.5;

        /** Thread count for data association (0 = automatic). */
        int max_num_threads = 0;

        /** Enable initialization phase. */
        bool initialization_phase = false;

        /** Maximum expected jerk (m/s³). */
        double max_expected_jerk = 3;

        /** Enable double downsampling. */
        bool double_downsample = true;

        /** Minimum weight for orientation regularization. */
        double min_beta = 200;
    };
    };
}