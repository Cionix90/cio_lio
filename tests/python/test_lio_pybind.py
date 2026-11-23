import pytest

from cio_lio.lio import LIO, LIOConfig


def test_lioconfig_creation():
    config = LIOConfig()
    assert config is not None


def test_lioconfig_attributes():
    config = LIOConfig(max_range=50.0)
    config.voxel_size = 2.0
    config.deskew = False

    assert config.voxel_size == 2.0
    assert config.max_range == 50.0
    assert config.deskew is False


def test_lio_init_with_config():
    config = LIOConfig()
    lio_obj = LIO(config)
    assert lio_obj is not None


def test_lioconfig_use_first_wins_reduce():
    config = LIOConfig(use_first_wins_reduce=True)
    assert config.use_first_wins_reduce is True

    config.use_first_wins_reduce = False
    assert config.use_first_wins_reduce is False


def test_lioconfig_use_decoupled_downsampling():
    config = LIOConfig(use_decoupled_downsampling=True, preprocess_voxel_size=0.25, icp_voxel_multiplier=4)
    assert config.use_decoupled_downsampling is True
    assert config.preprocess_voxel_size == 0.25
    assert config.icp_voxel_multiplier == 4

    config.use_decoupled_downsampling = False
    assert config.use_decoupled_downsampling is False


def test_lio_init_with_decoupled_downsampling():
    config = LIOConfig(use_decoupled_downsampling=True, preprocess_voxel_size=0.25, icp_voxel_multiplier=4,
                        use_first_wins_reduce=True)
    lio_obj = LIO(config)
    assert lio_obj is not None


def test_pose_covariance_exposed():
    # Task 73: the final level's options reach the C++ config, and the covariance of the last pose and its terms
    # read as 6x6 numpy arrays (all zero before the first scan).
    config = LIOConfig(pose_cov=True, pose_cov_imu=True, pose_cov_windows=True)
    assert config.pose_cov_debug is False
    # Task 75: the windows' systematic drift, off by default.
    assert config.pose_cov_drift_trans == 0.0 and config.pose_cov_drift_pitch == 0.0
    config.pose_cov_drift_trans = 1e-3
    config.pose_cov_drift_pitch = 2.6e-5
    cpp_config = config.to_pybind()
    assert cpp_config.pose_cov_drift_trans == 1e-3 and cpp_config.pose_cov_drift_pitch == 2.6e-5
    assert cpp_config.pose_cov_drift_roll == 0.0 and cpp_config.pose_cov_drift_yaw == 0.0
    # Task 81: the alignment sector in the map, off by default.
    assert cpp_config.map_alignment_sector is False and cpp_config.map_alignment_sector_scale == 1.0
    config.map_alignment_sector = True
    config.map_alignment_sector_scale = 5.0
    cpp_config = config.to_pybind()
    assert cpp_config.map_alignment_sector is True and cpp_config.map_alignment_sector_scale == 5.0
    # Task 83: viewpoint gate on the map update and end-of-interval velocity, off by default.
    assert cpp_config.map_update_min_translation == 0.0 and cpp_config.map_update_min_rotation == 0.0
    assert cpp_config.velocity_end_of_interval is False
    config.map_update_min_translation = 0.15
    config.map_update_min_rotation = 2.0
    config.velocity_end_of_interval = True
    cpp_config = config.to_pybind()
    assert cpp_config.map_update_min_translation == 0.15 and cpp_config.map_update_min_rotation == 2.0
    assert cpp_config.velocity_end_of_interval is True
    # Task 87: velocity filter, off (gain 1) by default.
    assert cpp_config.velocity_filter_gain == 1.0
    config.velocity_filter_gain = 0.3
    assert config.to_pybind().velocity_filter_gain == 0.3
    assert cpp_config.map_update_warmup_scans == 0
    config.map_update_warmup_scans = 5
    assert config.to_pybind().map_update_warmup_scans == 5
    # Task 85: second eigenvalue condition for planes, off by default.
    assert cpp_config.quad_n_cls_second == 0.0
    config.quad_n_cls_second = 0.03
    cpp_config = config.to_pybind()
    assert cpp_config.quad_n_cls_second == 0.03
    assert cpp_config.quad_n_ratio == 0.0
    config.quad_n_ratio = 20.0
    cpp_config = config.to_pybind()
    assert cpp_config.quad_n_ratio == 20.0
    lio_obj = LIO(config)
    assert lio_obj.pose_covariance().shape == (6, 6)
    terms = lio_obj.last_pose_cov()
    assert terms.valid is False
    for name in ("total", "registration", "deskew_imu", "drift_short", "drift_long"):
        assert getattr(terms, name).shape == (6, 6)
    assert terms.velocity_sensitivity.shape == (6, 3)
