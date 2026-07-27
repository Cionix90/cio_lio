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


def test_lioconfig_use_sort_based_map_update():
    config = LIOConfig(use_sort_based_map_update=True)
    assert config.use_sort_based_map_update is True

    config.use_sort_based_map_update = False
    assert config.use_sort_based_map_update is False


def test_lio_init_with_sort_based_map_update():
    config = LIOConfig(use_sort_based_map_update=True)
    lio_obj = LIO(config)
    assert lio_obj is not None


def test_lioconfig_power_of_two_scan_voxel_size():
    config = LIOConfig(use_power_of_two_scan_voxel_size=True, scan_voxel_log2_step=3)
    assert config.use_power_of_two_scan_voxel_size is True
    assert config.scan_voxel_log2_step == 3

    config.scan_voxel_log2_step = -2
    assert config.scan_voxel_log2_step == -2


def test_lioconfig_use_first_wins_reduce():
    config = LIOConfig(use_first_wins_reduce=True)
    assert config.use_first_wins_reduce is True

    config.use_first_wins_reduce = False
    assert config.use_first_wins_reduce is False


def test_lio_init_with_power_of_two_scan_voxel_size_and_first_wins_reduce():
    config = LIOConfig(
        use_sort_based_downsampler=True,
        use_first_wins_reduce=True,
        use_power_of_two_scan_voxel_size=True,
        scan_voxel_log2_step=2,
    )
    lio_obj = LIO(config)
    assert lio_obj is not None
