import pytest


def test_package_importable():
    import cio_lio

    assert cio_lio is not None


def test_cio_lio_pybind_import():
    from cio_lio import cio_lio_pybind

    assert cio_lio_pybind is not None
