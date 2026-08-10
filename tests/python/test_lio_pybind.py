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
