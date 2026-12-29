import numpy as np
import pytest
from astropy.wcs import WCS

from faintpath.square import SquareField


def distances(field: SquareField) -> np.ndarray:
    """Return the distance of every place of a grid from the centre, in arcseconds."""
    ra, dec = np.radians(field.grid(9))
    centre = np.radians([field.ra, field.dec])
    cosine = np.sin(dec) * np.sin(centre[1]) + np.cos(dec) * np.cos(centre[1]) * np.cos(
        ra - centre[0]
    )
    return np.degrees(np.arccos(np.clip(cosine, -1, 1))) * 3600


@pytest.mark.parametrize("dec", [0, 62, -79.9, 80.1, 89.95, 90, -90])
def test_the_corners_are_at_the_right_distance_everywhere_on_the_sky(dec: float):
    away = distances(SquareField(12, dec, 600))

    assert away.max() == pytest.approx(300 * 2**0.5, rel=0.01)
    assert away.reshape(9, 9)[[0, -1, 4, 4], [4, 4, 0, -1]] == pytest.approx(300, rel=0.001)
    assert away.min() == pytest.approx(0, abs=0.01)


def test_a_point_is_a_field_without_size():
    ra, dec = SquareField(12, 34, 0).grid(1)

    assert (ra.tolist(), dec.tolist()) == ([12], [34])


@pytest.mark.parametrize("dec", [0, -40, 89.99, 90])
def test_the_raster_and_the_offsets_belong_together(dec: float):
    field = SquareField(12, dec, 600)

    north, west = field.offsets(*field.raster(5, 126))

    steps = (np.arange(126) - 63) * 5.0
    np.testing.assert_allclose(north, np.repeat(steps[:, None], 126, axis=1), atol=1e-6)
    np.testing.assert_allclose(west, np.repeat(steps[None], 126, axis=0), atol=1e-6)


def test_offsets_point_to_the_north_and_to_the_west():
    field = SquareField(359.9999, 20, 600)

    north, west = field.offsets(np.array([0.01, 359.99]), np.array([20.0, 20.01]))

    assert north == pytest.approx([0, 36], abs=0.01)
    assert west == pytest.approx([-34.17, 33.49], abs=0.02)


def test_the_other_side_of_the_sky_has_no_offset():
    north, west = SquareField(10, 20, 600).offsets(np.array([190.0]), np.array([-20.0]))

    assert np.isnan([north, west]).all()


@pytest.mark.parametrize("dec", [0.0, -67.5, 89.5])
def test_the_coordinates_of_a_picture_belong_to_its_places(dec: float):
    field = SquareField(120.0, dec, 300.0)
    north, west = np.array([0.0, 60.0, -90.0]), np.array([0.0, 30.0, 120.0])

    x, y = WCS(field.coordinates(3.0, 100)).all_world2pix(*field.places(north, west), 0)

    np.testing.assert_allclose(y, 50 + north / 3, atol=0.01)
    np.testing.assert_allclose(x, 50 + west / 3, atol=0.01)
