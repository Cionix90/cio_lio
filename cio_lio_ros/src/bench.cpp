// MIT License
//
// Copyright (c) 2026 Jacopo Cioni.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Synchronous, single-process benchmark runner (the cio_lio_bench of cio_lio_step.md §9): reads a
// rosbag2 directly, feeds IMU and LiDAR to LIO without threads or throttling (each scan once the IMU covering
// it has been read, as the online node does), and writes the trajectory (TUM) and the per-scan wall time.
//
// cio_lio_bench <bag_dir> <preset.yaml> <out_prefix> [start:=s] [scans:=n] [init_v_truth:=1]
//               [imu_time_offset:=s] [scan_stride:=n] [lidar_topic:=t] [map_poses:=<file.tum>]
//               [<LIO option>:=<value> ...]
// With pose_cov:=true it also writes <out_prefix>_cov.csv (TASK.md Task 65). With map_poses (Task 80) each scan
// enters the map at the file's pose for its stamp (LIO world and body frame) instead of the estimated one.

#include "cio_lio_core/lio.hpp"
#include "cio_lio_core/process_timestamps.hpp"
#include "cio_lio_ros/base_node.hpp"
#include "cio_lio_ros/utils/point_cloud_read.hpp"
#include "cio_lio_ros/utils/time.hpp"
#include "cio_lio_ros/utils/truth_init.hpp"

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <rosbag2_storage/storage_filter.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <sys/resource.h>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

    using cio_lio::core::LIO;

    struct BenchOptions {
        std::string imu_topic{"/imu/data"};
        std::string lidar_topic{"/ouster/points"};
        std::string gt_topic{"/odyssey/gt_pose"};
        double start_offset_s{0.0};
        long max_scans{-1};
        bool init_v_truth{false};
        // Stress tests of the pose covariance (TASK.md Task 65): seconds added to every IMU stamp (the IMU looks
        // late by this much), and one LiDAR scan kept every scan_stride (2 = 5 Hz from a 10 Hz bag).
        double imu_time_offset_s{0.0};
        long scan_stride{1};
        // Task 80: TUM file of the poses (LIO world, body frame) at which each scan enters the map instead of the
        // estimated one, matched to the scan's end stamp within 2 ms (the "oracle" map built from ground truth).
        std::string map_poses;
    };

    struct StampedPose {
        double time;
        Sophus::SE3d pose;
    };

    std::vector<StampedPose> readTum(const std::string& path) {
        std::ifstream file(path);
        if (!file) {
            throw std::runtime_error("cannot open " + path);
        }
        std::vector<StampedPose> poses;
        double t, x, y, z, qx, qy, qz, qw;
        while (file >> t >> x >> y >> z >> qx >> qy >> qz >> qw) {
            poses.push_back({t, Sophus::SE3d(Eigen::Quaterniond(qw, qx, qy, qz).normalized(), Eigen::Vector3d(x, y, z))});
        }
        std::sort(poses.begin(), poses.end(), [](const StampedPose& a, const StampedPose& b) { return a.time < b.time; });
        return poses;
    }

    // The pose whose stamp is nearest to time, if within tolerance [s].
    const StampedPose* nearestPose(const std::vector<StampedPose>& poses, double time, double tolerance) {
        const auto after = std::lower_bound(poses.begin(), poses.end(), time,
                                            [](const StampedPose& p, double t) { return p.time < t; });
        const StampedPose* best = nullptr;
        if (after != poses.end()) {
            best = &*after;
        }
        if (after != poses.begin() && (best == nullptr || time - std::prev(after)->time < best->time - time)) {
            best = &*std::prev(after);
        }
        return best != nullptr && std::abs(best->time - time) <= tolerance ? best : nullptr;
    }

    std::string trim(const std::string& text) {
        const auto first = text.find_first_not_of(" \t\r\"'");
        if (first == std::string::npos) {
            return "";
        }
        const auto last = text.find_last_not_of(" \t\r\"'");
        return text.substr(first, last - first + 1);
    }

    bool parseBool(const std::string& value) {
        if (value == "true" || value == "True" || value == "1") {
            return true;
        }
        if (value == "false" || value == "False" || value == "0") {
            return false;
        }
        throw std::invalid_argument("not a bool: " + value);
    }

    using Setter = std::function<void(LIO::Config&, const std::string&)>;

    std::map<std::string, Setter> configSetters() {
        std::map<std::string, Setter> setters;
        auto flag = [&](const std::string& name, bool LIO::Config::* field) {
            setters[name] = [field](LIO::Config& c, const std::string& v) { c.*field = parseBool(v); };
        };
        auto real = [&](const std::string& name, double LIO::Config::* field) {
            setters[name] = [field](LIO::Config& c, const std::string& v) { c.*field = std::stod(v); };
        };
        auto integer = [&](const std::string& name, int LIO::Config::* field) {
            setters[name] = [field](LIO::Config& c, const std::string& v) { c.*field = std::stoi(v); };
        };
        flag("deskew", &LIO::Config::deskew);
        setters["max_iterations"] = [](LIO::Config& c, const std::string& v) { c.max_iterations = std::stoul(v); };
        real("voxel_size", &LIO::Config::voxel_size);
        real("scan_voxel_size", &LIO::Config::scan_voxel_size);
        real("max_range", &LIO::Config::max_range);
        real("min_range", &LIO::Config::min_range);
        real("convergence_criterion", &LIO::Config::convergence_criterion);
        real("levenberg_marquardt_damping", &LIO::Config::levenberg_marquardt_damping);
        real("max_correspondence_distance_multiplier", &LIO::Config::max_correspondence_distance_multiplier);
        integer("max_num_threads", &LIO::Config::max_num_threads);
        integer("preprocess_num_threads", &LIO::Config::preprocess_num_threads);
        flag("initialization_phase", &LIO::Config::initialization_phase);
        flag("single_cell_search", &LIO::Config::single_cell_search);
        real("max_pose_delta", &LIO::Config::max_pose_delta);
        real("deskew_time_bucket_eps", &LIO::Config::deskew_time_bucket_eps);
        flag("use_first_wins_reduce", &LIO::Config::use_first_wins_reduce);
        real("preprocess_voxel_size", &LIO::Config::preprocess_voxel_size);
        integer("icp_voxel_multiplier", &LIO::Config::icp_voxel_multiplier);
        flag("use_decoupled_downsampling", &LIO::Config::use_decoupled_downsampling);
        real("residual_sigma", &LIO::Config::residual_sigma);
        flag("quad_n_floor", &LIO::Config::quad_n_floor);
        real("quad_n_cls", &LIO::Config::quad_n_cls);
        real("quad_n_cls_second", &LIO::Config::quad_n_cls_second);
        real("quad_n_ratio", &LIO::Config::quad_n_ratio);
        flag("map_all_points", &LIO::Config::map_all_points);
        flag("map_scan_weight", &LIO::Config::map_scan_weight);
        integer("map_min_scans", &LIO::Config::map_min_scans);
        flag("icp_cycle_stop", &LIO::Config::icp_cycle_stop);
        integer("map_clip_every", &LIO::Config::map_clip_every);
        real("quad_n_robust", &LIO::Config::quad_n_robust);
        flag("pose_cov", &LIO::Config::pose_cov);
        real("pose_cov_sigma", &LIO::Config::pose_cov_sigma);
        real("pose_cov_cap", &LIO::Config::pose_cov_cap);
        flag("pose_cov_imu", &LIO::Config::pose_cov_imu);
        real("pose_cov_dt_sigma", &LIO::Config::pose_cov_dt_sigma);
        real("pose_cov_vel_sigma", &LIO::Config::pose_cov_vel_sigma);
        real("imu_gyro_noise_density", &LIO::Config::imu_gyro_noise_density);
        real("imu_acc_noise_density", &LIO::Config::imu_acc_noise_density);
        real("imu_gyro_bias_sigma", &LIO::Config::imu_gyro_bias_sigma);
        flag("pose_cov_windows", &LIO::Config::pose_cov_windows);
        integer("pose_cov_window_short", &LIO::Config::pose_cov_window_short);
        integer("pose_cov_window_long", &LIO::Config::pose_cov_window_long);
        real("pose_cov_drift_trans", &LIO::Config::pose_cov_drift_trans);
        real("pose_cov_drift_roll", &LIO::Config::pose_cov_drift_roll);
        real("pose_cov_drift_pitch", &LIO::Config::pose_cov_drift_pitch);
        real("pose_cov_drift_yaw", &LIO::Config::pose_cov_drift_yaw);
        flag("pose_cov_debug", &LIO::Config::pose_cov_debug);
        flag("pose_cov_icp_associations", &LIO::Config::pose_cov_icp_associations);
        flag("map_alignment_sector", &LIO::Config::map_alignment_sector);
        real("map_alignment_sector_scale", &LIO::Config::map_alignment_sector_scale);
        real("map_update_min_translation", &LIO::Config::map_update_min_translation);
        real("map_update_min_rotation", &LIO::Config::map_update_min_rotation);
        flag("velocity_end_of_interval", &LIO::Config::velocity_end_of_interval);
        real("velocity_filter_gain", &LIO::Config::velocity_filter_gain);
        integer("map_update_warmup_scans", &LIO::Config::map_update_warmup_scans);
        return setters;
    }

    void applyOption(const std::string& key, const std::string& value, LIO::Config& config, BenchOptions& bench,
                     const std::map<std::string, Setter>& setters) {
        if (key == "start") {
            bench.start_offset_s = std::stod(value);
        } else if (key == "scans") {
            bench.max_scans = std::stol(value);
        } else if (key == "init_v_truth") {
            bench.init_v_truth = parseBool(value);
        } else if (key == "imu_topic") {
            bench.imu_topic = value;
        } else if (key == "lidar_topic") {
            bench.lidar_topic = value;
        } else if (key == "imu_time_offset") {
            bench.imu_time_offset_s = std::stod(value);
        } else if (key == "scan_stride") {
            bench.scan_stride = std::max(1L, std::stol(value));
        } else if (key == "map_poses") {
            bench.map_poses = value;
        } else if (auto it = setters.find(key); it != setters.end()) {
            it->second(config, value);
        }
        // Node-only keys (frames, publishing, rviz, extrinsics) are ignored: presets use identity extrinsics.
    }

    void loadPreset(const std::string& path, LIO::Config& config, BenchOptions& bench,
                    const std::map<std::string, Setter>& setters) {
        std::ifstream file(path);
        if (!file) {
            throw std::runtime_error("cannot open preset " + path);
        }
        std::string line;
        while (std::getline(file, line)) {
            line = line.substr(0, line.find('#'));
            const auto colon = line.find(':');
            if (colon == std::string::npos) {
                continue;
            }
            const std::string key = trim(line.substr(0, colon));
            const std::string value = trim(line.substr(colon + 1));
            if (key.empty() || value.empty() || value.front() == '[') {
                continue;
            }
            applyOption(key, value, config, bench, setters);
        }
    }

    template <typename T>
    T deserialize(const rosbag2_storage::SerializedBagMessage& bag_msg) {
        static rclcpp::Serialization<T> serializer;
        const rclcpp::SerializedMessage serialized(*bag_msg.serialized_data);
        T msg;
        serializer.deserialize_message(&serialized, &msg);
        return msg;
    }

    double toSeconds(const cio_lio::core::Nsec& time) {
        return std::chrono::duration<double>(time).count();
    }

    // CPU time of the whole process (every thread), in ms (Task 58).
    // Upper triangle (i <= j) of a symmetric 6x6, row by row: 21 values.
    void writeUpperTriangle(std::ostream& out, const Eigen::Matrix6d& matrix) {
        for (int i = 0; i < 6; ++i) {
            for (int j = i; j < 6; ++j) {
                out << ',' << matrix(i, j);
            }
        }
    }

    void writeUpperTriangleHeader(std::ostream& out, const std::string& term) {
        for (int i = 0; i < 6; ++i) {
            for (int j = i; j < 6; ++j) {
                out << ',' << term << '_' << i << j;
            }
        }
    }

    double processCpuMs() {
        timespec now{};
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &now);
        return static_cast<double>(now.tv_sec) * 1e3 + static_cast<double>(now.tv_nsec) * 1e-6;
    }
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: cio_lio_bench <bag_dir> <preset.yaml> <out_prefix> [start:=s] [scans:=n] "
                     "[init_v_truth:=1] [<option>:=<value> ...]\n";
        return 2;
    }
    const std::string bag_dir = argv[1];
    const std::string preset = argv[2];
    const std::string out_prefix = argv[3];

    LIO::Config config;
    BenchOptions bench;
    cio_lio::core::TimestampProcessingConfig timestamp_config;
    const auto setters = configSetters();
    loadPreset(preset, config, bench, setters);
    for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto separator = arg.find(":=");
        if (separator == std::string::npos) {
            throw std::invalid_argument("expected <key>:=<value>, got " + arg);
        }
        applyOption(arg.substr(0, separator), arg.substr(separator + 2), config, bench, setters);
    }
    if (bench.init_v_truth) {
        // Attitude and velocity come from ground truth + IMU; no static initialization interval.
        config.initialization_phase = false;
    }

    rosbag2_cpp::Reader reader;
    reader.open(bag_dir);
    const auto bag_start = std::chrono::duration_cast<std::chrono::nanoseconds>(
        reader.get_metadata().starting_time.time_since_epoch());
    const auto start_ns = bag_start.count() + static_cast<long long>(bench.start_offset_s * 1e9);

    // Ground truth is read up front (small) for init_v_truth.
    std::vector<cio_lio::ros::utils::TruthSample> gt;
    if (bench.init_v_truth) {
        rosbag2_cpp::Reader gt_reader;
        gt_reader.open(bag_dir);
        gt_reader.set_filter(rosbag2_storage::StorageFilter{{bench.gt_topic}});
        gt_reader.seek(std::max<long long>(bag_start.count(), start_ns - 1'000'000'000LL));
        while (gt_reader.has_next() && gt.size() < 100) {
            const auto msg = deserialize<geometry_msgs::msg::PoseStamped>(*gt_reader.read_next());
            const auto& p = msg.pose.position;
            const auto& q = msg.pose.orientation;
            gt.push_back({msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                          Sophus::SE3d(Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized(),
                                       Eigen::Vector3d(p.x, p.y, p.z))});
        }
    }

    reader.set_filter(rosbag2_storage::StorageFilter{{bench.imu_topic, bench.lidar_topic}});
    reader.seek(start_ns);

    LIO lio(config);
    // Task 80: oracle map poses, and how many scans found one / the largest stamp gap to the scan's own state.
    const std::vector<StampedPose> map_poses =
        bench.map_poses.empty() ? std::vector<StampedPose>{} : readTum(bench.map_poses);
    long map_poses_used = 0;
    double map_poses_worst_gap = 0.0;
    std::ofstream tum(out_prefix + "_tum.txt");
    std::ofstream timing(out_prefix + "_time.csv");
    // Task 78: cells the last map update created and touched, and its points (a scan that did not update the map
    // repeats the previous update's values).
    timing << "scan,stamp,ms,cpu_ms,map_created,map_touched,map_points";
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
    // Task 58: per-phase wall-clock time of the scan (ms) and sizes, from LIO::last_debug_info.
    timing << ",clip_ms,decoupled_ms,map_deskew_ms,icp_ms,icp_iterations,keypoints,map_update_ms,map_points,"
              "map_transform_ms,map_grouping_ms,map_cells_ms,map_statistics_ms,map_model_ms,map_clip_ms,"
              "map_release_ms,map_groups,map_cells,touched_inactive,touched_plane,touched_gaussian,"
              "dec_base_ms,dec_deskew_ms,dec_regroup_ms,dec_output_ms,fine_voxels,icp_voxels";
#endif
    // Task 83: whether the scan entered the map, and the velocity of the state after it (body frame).
    timing << ",mapped,vel_x,vel_y,vel_z";
    timing << '\n';
    tum << std::fixed << std::setprecision(9);

    // Task 65: per-scan pose covariance terms (body-frame right perturbation, [rho; phi] order), 21 upper-triangle
    // values each: reg = inv_cap(H0), regu = the same without the robust weight, tot = the scan's covariance.
    // Task 73: regu and ms_window are diagnostics, filled only with pose_cov_debug (zeros otherwise); the L2 and L3
    // columns of Tasks 67-70 left with their terms.
    std::ofstream covariance_dump;
    if (config.pose_cov) {
        covariance_dump.open(out_prefix + "_cov.csv");
        covariance_dump << "scan,stamp,valid,correspondences,planes,gaussians,ms_cov";
        for (const char* term : {"reg", "regu", "tot"}) {
            writeUpperTriangleHeader(covariance_dump, term);
        }
        // Task 66 (L1): Sigma_IMU, M_v and M_w (6x3, row by row), alpha, a and the scan duration T, from which
        // Sigma_IMU can be recomputed offline with other noise values.
        writeUpperTriangleHeader(covariance_dump, "imu");
        for (const char* block : {"mv", "mw"}) {
            for (int i = 0; i < 6; ++i) {
                for (int j = 0; j < 3; ++j) {
                    covariance_dump << ',' << block << '_' << i << j;
                }
            }
        }
        covariance_dump << ",alpha_0,alpha_1,alpha_2,acc_0,acc_1,acc_2,scan_T";
        // Task 72 (L5): drift covariances Q^(D) of the two windows (q<D>_*, zeros with the windows off), the scans
        // in each window and the time of their update [ms]. With pose_cov_drift_* (Task 75) they include the
        // systematic drift G Sigma_b G^T.
        const std::string short_window = "q" + std::to_string(config.pose_cov_window_short);
        const std::string long_window = "q" + std::to_string(config.pose_cov_window_long);
        writeUpperTriangleHeader(covariance_dump, short_window);
        writeUpperTriangleHeader(covariance_dump, long_window);
        covariance_dump << ',' << short_window << "_scans," << long_window << "_scans,ms_window";
        covariance_dump << '\n';
    }

    // A scan is processed only once an IMU sample newer than its last point has been read, with every IMU sample
    // up to that point fed first - as ThreadedNode does online. In the bag, the IMU samples covering the last
    // ~0.1 s of a scan come after the scan's message; feeding in bag order would leave each scan without them
    // and then drop them as "IMU message from the past".
    struct PendingScan {
        cio_lio::core::Vector3dVector points;
        cio_lio::core::TimestampVector times;
        cio_lio::core::Nsec max;
    };
    std::deque<PendingScan> pending;
    std::deque<cio_lio::core::ImuControl> imu_buffer;
    std::vector<cio_lio::core::ImuControl> early_imu;
    std::vector<double> scan_ms;
    long scans = 0;
    long lidar_messages = 0;
    bool first_scan = true;
    bool failed = false;
    bool stop = false;
    std::string failure;

    auto process_front = [&]() {
        const PendingScan scan = std::move(pending.front());
        pending.pop_front();
        if (first_scan && bench.init_v_truth) {
            const auto init = cio_lio::ros::utils::truthInitAt(gt, early_imu, toSeconds(scan.max));
            if (init) {
                lio.setInitialState(init->attitude, init->velocity_body);
                std::cerr << "[bench] init_v_truth: body velocity " << init->velocity_body.transpose() << "\n";
            } else {
                std::cerr << "[bench] init_v_truth: not enough ground truth/IMU around the first scan at "
                          << toSeconds(scan.max) << " s (truth " << gt.size() << " samples "
                          << (gt.empty() ? 0.0 : gt.front().time) << "-" << (gt.empty() ? 0.0 : gt.back().time)
                          << " s, imu " << early_imu.size() << " samples "
                          << (early_imu.empty() ? 0.0 : toSeconds(early_imu.front().time)) << "-"
                          << (early_imu.empty() ? 0.0 : toSeconds(early_imu.back().time)) << " s)\n";
            }
        }
        first_scan = false;
        for (; !imu_buffer.empty() && imu_buffer.front().time < scan.max; imu_buffer.pop_front()) {
            lio.add_imu_measurement(imu_buffer.front());
        }

        const auto t0 = std::chrono::steady_clock::now();
        const double cpu0 = processCpuMs();
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        lio.last_debug_info.reset();
#endif
        const StampedPose* map_pose =
            map_poses.empty() ? nullptr : nearestPose(map_poses, toSeconds(scan.max), 2e-3);
        if (map_pose != nullptr) {
            lio.map_pose_override = map_pose->pose;
        }
        try {
            lio.register_scan(scan.points, scan.times);
        } catch (const std::exception& e) {
            failed = true;
            failure = e.what();
            stop = true;
            return;
        }
        if (map_pose != nullptr) {
            ++map_poses_used;
            map_poses_worst_gap = std::max(map_poses_worst_gap, std::abs(map_pose->time - toSeconds(lio.lidar_state.time)));
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double cpu_ms = processCpuMs() - cpu0;
        scan_ms.push_back(ms);
        const auto& pose = lio.lidar_state.pose;
        const Eigen::Quaterniond q = pose.unit_quaternion();
        const double stamp = toSeconds(lio.lidar_state.time);
        tum << stamp << ' ' << pose.translation().x() << ' ' << pose.translation().y() << ' '
            << pose.translation().z() << ' ' << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
        timing << scans << ',' << std::setprecision(9) << stamp << ',' << std::setprecision(4) << ms << ',' << cpu_ms;
        {
            const auto& update = lio.map.lastUpdateTiming();
            timing << ',' << update.created << ',' << update.groups << ',' << update.points;
        }
#ifdef CIO_LIO_ENABLE_DEBUG_TOPICS
        if (lio.last_debug_info) {
            const auto& d = *lio.last_debug_info;
            const auto& m = d.map_timing;
            timing << ',' << d.clip_time_ms << ',' << d.decoupled_preprocess_time_ms << ',' << d.map_deskew_time_ms
                   << ',' << d.icp_time_ms << ',' << d.icp_iterations << ',' << d.keypoints_count << ','
                   << d.map_update_time_ms << ',' << m.points << ',' << m.transform_ms << ',' << m.grouping_ms << ','
                   << m.cells_ms << ',' << m.statistics_ms << ',' << m.model_ms << ',' << m.clip_ms << ','
                   << m.release_ms << ',' << m.groups << ',' << d.map_cell_count << ',' << m.models[0] << ','
                   << m.models[1] << ',' << m.models[2];
            const auto& t = d.decoupled_timing;
            timing << ',' << t.base_ms << ',' << t.deskew_ms << ',' << t.regroup_ms << ',' << t.output_ms << ','
                   << t.fine_voxels << ',' << t.icp_voxels;
        } else {
            // One empty field per debug column (26; Task 64 removed touched_quadric but left 27 here).
            timing << std::string(26, ',');
        }
#endif
        {
            const Eigen::Vector3d& v = lio.lidar_state.velocity;
            timing << ',' << (lio.last_scan_mapped ? 1 : 0) << ',' << v.x() << ',' << v.y() << ',' << v.z();
        }
        timing << '\n';
        if (config.pose_cov) {
            const auto& c = lio.last_pose_cov;
            covariance_dump << scans << ',' << std::fixed << std::setprecision(9) << stamp << ',' << (c.valid ? 1 : 0)
                            << ',' << c.correspondences << ',' << c.planes << ',' << c.gaussians << ','
                            << std::setprecision(4) << c.time_ms << std::scientific << std::setprecision(12);
            writeUpperTriangle(covariance_dump, c.registration);
            writeUpperTriangle(covariance_dump, c.registration_unweighted);
            writeUpperTriangle(covariance_dump, lio.lidar_state.pose_covariance);
            writeUpperTriangle(covariance_dump, c.deskew_imu);
            for (const auto* block : {&c.velocity_sensitivity, &c.angular_velocity_sensitivity}) {
                for (int i = 0; i < 6; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        covariance_dump << ',' << (*block)(i, j);
                    }
                }
            }
            for (const auto* vector : {&c.angular_rate_slope, &c.acceleration}) {
                covariance_dump << ',' << vector->x() << ',' << vector->y() << ',' << vector->z();
            }
            covariance_dump << ',' << c.scan_duration;
            writeUpperTriangle(covariance_dump, c.drift_short);
            writeUpperTriangle(covariance_dump, c.drift_long);
            covariance_dump << ',' << c.drift_short_scans << ',' << c.drift_long_scans << ',' << std::fixed
                            << std::setprecision(4) << c.window_time_ms << std::scientific << std::setprecision(12);
            covariance_dump << '\n';
        }
        if (++scans == bench.max_scans) {
            stop = true;
            return;
        }
        // A position several km away means the estimate diverged; stop instead of growing the map.
        if (pose.translation().norm() > 5000.0) {
            failed = true;
            failure = "diverged (|t| > 5 km)";
            stop = true;
        }
    };

    while (reader.has_next() && !stop) {
        const auto bag_msg = reader.read_next();
        if (bag_msg->topic_name == bench.imu_topic) {
            auto imu = cio_lio::ros::imu_msg_to_imu_data(deserialize<sensor_msgs::msg::Imu>(*bag_msg));
            imu.time += std::chrono::nanoseconds(std::llround(bench.imu_time_offset_s * 1e9));
            if (first_scan) {
                early_imu.push_back(imu);
            }
            imu_buffer.push_back(imu);
            while (!stop && !pending.empty() && imu_buffer.back().time > pending.front().max) {
                process_front();
            }
            continue;
        }
        if (bag_msg->topic_name != bench.lidar_topic) {
            continue;
        }
        if (lidar_messages++ % bench.scan_stride != 0) {
            continue;
        }
        const auto cloud = std::make_shared<sensor_msgs::msg::PointCloud2>(
            deserialize<sensor_msgs::msg::PointCloud2>(*bag_msg));
        const auto header_stamp = cio_lio::ros::utils::to_ns(cloud->header.stamp);
        auto [points, raw_times] = cio_lio::ros::utils::point_cloud2_to_eigen_with_timestamps(cloud);
        auto timestamps = cio_lio::core::process_timestamps(raw_times, header_stamp, timestamp_config);
        pending.push_back({std::move(points), std::move(timestamps.times), timestamps.max});
    }
    while (!stop && !pending.empty()) {
        process_front();
    }

    const double total = std::accumulate(scan_ms.begin(), scan_ms.end(), 0.0);
    const double mean = scan_ms.empty() ? 0.0 : total / static_cast<double>(scan_ms.size());
    double variance = 0.0;
    for (const double ms : scan_ms) {
        variance += (ms - mean) * (ms - mean);
    }
    const double stddev = scan_ms.size() > 1 ? std::sqrt(variance / static_cast<double>(scan_ms.size() - 1)) : 0.0;
    std::cout << "scans " << scans << " mean_ms " << mean << " std_ms " << stddev << " total_s " << total / 1000.0
              << " status " << (failed ? "FAILED: " + failure : std::string("ok")) << '\n';
    // Task 65: peak resident memory of the process (Linux reports ru_maxrss in KiB), on its own line so that the
    // scripts reading the line above are unaffected.
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    std::cout << "peak_rss_mib " << static_cast<double>(usage.ru_maxrss) / 1024.0 << '\n';
    if (!map_poses.empty()) {
        std::cout << "map_poses used " << map_poses_used << " of " << scans << " scans, worst stamp gap "
                  << map_poses_worst_gap * 1e3 << " ms\n";
    }
    // Task 67: memory of the map's cells.
    std::cout << "map_cells " << lio.map.cellCount() << " cell_bytes " << sizeof(cio_lio::map::CovarianceInformedCell)
              << '\n';
    return failed ? 1 : 0;
}
