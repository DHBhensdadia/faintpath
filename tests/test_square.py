import numpy as np
import pytest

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
