#pragma once

#include "cio_lio_map/cell_model_config.hpp"
#include <Eigen/Core>
#include <Eigen/Dense>
#include <sophus/se3.hpp>
#include <memory>
#include <span>
#include <tuple>
#include <vector>

namespace cio_lio::map {

    inline constexpr size_t kMaxPointsPerVoxel = 20;
    using Matrix3_6d = Eigen::Matrix<double, 3, 6>;
    using Matrix6d = Eigen::Matrix<double, 6, 6>;
    using Vector6d = Eigen::Matrix<double, 6, 1>;
    using LinearSystem = std::tuple<Matrix6d, Vector6d, double>;
    using visualizeInformation = std::tuple<Eigen::Vector3d, Eigen::Matrix3d, int>;
    using PointList = std::vector<Eigen::Vector3d>;

    // Thinnest direction of a cell's points: smallest eigenvalue of covariance() (clamped at 0) and its
    // eigenvector, the normal of a plane (pose covariance, TASK.md Task 65).
    struct CellNormal
    {
        double lambda0{0.0};
        Eigen::Vector3d normal{Eigen::Vector3d::UnitZ()};
    };

    // Statistics of the scan means m_s a cell received (pose covariance L2, TASK.md Tasks 67-69,
    // benchmark/covariance/Covarianza_livelli_e_piano.md §2.4): K scans, the mean of the m_s and their scatter about
    // it (Welford, each scan weighing 1). Centred rather than the raw sums sum m_s and sum m_s m_s^T, which in world
    // coordinates hundreds of metres from the origin would cancel to a few digits.
    // Task 68: also N_c = sum_s Sigma_s / m_s, the sampling variance of each scan mean from the spread Sigma_s of the
    // scan's m_s points (unbiased, 0 for a single point), and sum_s 1 / m_s.
    struct CoherenceStats
    {
        int scans{0};
        Eigen::Vector3d mean{Eigen::Vector3d::Zero()};
        Eigen::Matrix3d scatter{Eigen::Matrix3d::Zero()};
        Eigen::Matrix3d sampling{Eigen::Matrix3d::Zero()};
        double inverse_points{0.0};

        // One scan's group: its mean, the scatter of its points about that mean and their count.
        void add(const Eigen::Vector3d& scan_mean, const Eigen::Matrix3d& scan_scatter, int points);
        // B_c = sum_s (m_s - center)(m_s - center)^T, e.g. about the cell's current mean.
        Eigen::Matrix3d scatterAbout(const Eigen::Vector3d& center) const;
    };

    // Owning pointer whose copies copy the pointee: keeps the cell copyable (Bonxai assigns cells by copy) while
    // optional per-cell state is only allocated when used. Empty by default.
    template <typename T>
    class CloningPtr
    {
        public:
            CloningPtr() = default;
            CloningPtr(const CloningPtr& other): m_ptr{other.m_ptr ? std::make_unique<T>(*other.m_ptr) : nullptr} {}
            CloningPtr(CloningPtr&& other) noexcept = default;
            CloningPtr& operator=(const CloningPtr& other)
            {
                if (this != &other) {
                    m_ptr = other.m_ptr ? std::make_unique<T>(*other.m_ptr) : nullptr;
                }
                return *this;
            }
            CloningPtr& operator=(CloningPtr&& other) noexcept = default;
            ~CloningPtr() = default;

            T* get() const { return m_ptr.get(); }
            // The pointee, default-constructed first if empty.
            T& getOrCreate()
            {
                if (!m_ptr) {
                    m_ptr = std::make_unique<T>();
                }
                return *m_ptr;
            }
        private:
            std::unique_ptr<T> m_ptr;
    };

    // Map A cell: weighted mean and scatter of the points it received, and a plane or gaussian model of them
    // (CellModelConfig). Points arrive one scan's group at a time.
    class CovarianceInformedCell
    {
        public:
            CovarianceInformedCell();

            // Process-wide model configuration, set once by LIO's constructor.
            static void setModelConfig(const CellModelConfig& config);
            static const CellModelConfig& modelConfig();

            // One scan's worth of points falling in this cell: each weighs min(1, 1/n) when map_scan_weight is
            // on, and the model is re-selected once at the end.
            void addScanGroup(std::span<const Eigen::Vector3d> points);
            // addScanGroup() without the model re-selection: the map runs the statistics of every cell first
            // and update_information() afterwards, so the two costs can be measured apart.
            void addScanGroupStatistics(std::span<const Eigen::Vector3d> points);
            void get_points(PointList& points) const;
            void get_information(visualizeInformation& info) const;
            void update_information();
            // Body-frame point plus pose; right-perturbation Jacobian J = [R, -R*hat(point_local)].
            void get_contribution(const Eigen::Vector3d& point_local, const Sophus::SE3d& pose, LinearSystem& ls) const;
            double get_distance(const Eigen::Vector3d& point) const;
            bool isActive() const;

            CellModel model() const { return m_model; }
            int scanCount() const { return m_scan_count; }
            double weightSum() const { return m_weight_sum; }
            const Eigen::Vector3d& mean() const { return m_mean; }
            Eigen::Matrix3d covariance() const;
            // ICP information Omega of the cell (world frame), floor included.
            const Eigen::Matrix3d& information() const { return m_information_matrix; }
            // ICP robust weight of a world-frame residual pose * point - mean (1 without the robust kernel).
            double icpWeight(const Eigen::Vector3d& residual) const;
            // Smallest eigenvalue and eigenvector of covariance(). Planes read them from their information matrix;
            // gaussians decompose covariance() on every call (the Sylvester shortcut of the model selection skips
            // the decomposition for them, and the cell keeps no normal).
            CellNormal thinnestDirection() const;
            // Statistics of the scan means (CellModelConfig::track_coherence); nullptr when not tracked.
            const CoherenceStats* coherence() const { return m_coherence.get(); }

            static constexpr std::size_t maxPointsPerVoxel = cio_lio::map::kMaxPointsPerVoxel;
        private:
            // Merges one scan's group into the weighted mean and scatter, and into the CoherenceStats when tracked.
            void addGroupStatistics(std::span<const Eigen::Vector3d> points, double weight);
            void updateInformationModel();
            static double robustWeight(double squared_mahalanobis);

            int m_accumulated_points;
            double m_weight_sum;
            double m_weight_sq_sum;
            Eigen::Vector3d m_mean;
            Eigen::Matrix3d m_covariance_sum;
            Eigen::Matrix3d m_information_matrix;
            int m_scan_count;
            CellModel m_model;
            bool m_dirty;
            CloningPtr<CoherenceStats> m_coherence;
            static CellModelConfig s_config;
    };

}
