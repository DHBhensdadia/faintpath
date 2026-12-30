from dataclasses import replace

import numpy as np
import pytest
from artificial_sky import TIMES, Sky, place

from faintpath.copies import MAGNITUDE_ZERO
from faintpath.stars import Stars
from faintpath.wings import AWAY, BRIGHT, left_beside, starlight, whole


def star(magnitude: float, west: float = 0) -> Stars:
    """Return a star of the colour of the Sun, some pixels beside the middle."""
    one = Sky.empty().add(0, west, 1).stars()
    visible = np.array([magnitude + 1.44])  # G - K for this colour
    return replace(one, g=visible, bp=visible + 0.33, rp=visible - 0.49)


def left(stars: Stars, detector: int = 3) -> np.ndarray:
    images = [replace(Sky.empty().image(0, TIMES[0]).exposure, detector=detector)] * 2
    ra, dec = place(0, 0)
    return left_beside(images, stars, np.full(2, ra), np.full(2, dec))


def test_the_light_of_a_star_in_the_infrared():
    vega = star(0)

    assert starlight(vega, 3)[0] == pytest.approx(MAGNITUDE_ZERO[3], rel=0.05)
    assert starlight(vega, 5)[0] < starlight(vega, 4)[0] < starlight(vega, 3)[0]
    assert starlight(replace(vega, g=np.array([np.nan])), 3) == 0


def test_close_to_a_bright_star_more_can_be_wrong():
    light = [left(star(4, west))[0] for west in (1.5, 3, 5, 8, 10)]

    assert light == sorted(light, reverse=True)
    assert light[1] > 10 * light[3]
    assert left(star(4, AWAY[-1] / 6.15 + 1)).tolist() == [0, 0]


def test_several_stars_add_up():
    one, other = star(4, 5), star(4, -5)

    both = left(Stars.joined([one, other]))

    np.testing.assert_allclose(both, np.hypot(left(one), left(other)))


def test_nothing_is_left_without_stars():
    assert left(star(4)[:0]).tolist() == [0, 0]
    assert left_beside([], star(4), np.zeros(0), np.zeros(0)).size == 0


def test_bright_stars_get_their_whole_light():
    assert whole(np.nan) == whole(-5) == whole(100) == whole(BRIGHT[0]) == 1
    factors = [whole(light) for light in (4e4, 1e5, 5e5, 1e6, 2e6, 1e8)]
    assert factors == sorted(factors)
    assert factors[1] == pytest.approx(1.034, abs=0.001)
    assert factors[2] == pytest.approx(1.041, abs=0.001)
    assert factors[4] == factors[5] == pytest.approx(1.085, abs=0.001)


def test_far_from_the_equator_degrees_of_right_ascension_are_small():
    images = [Sky.empty().image(0, TIMES[0]).exposure]
    north, east = (
        replace(star(4), ra=np.array([ra]), dec=np.array([dec]))
        for ra, dec in ((40.0, 60 + 30 / 3600), (40 + 60 / 3600, 60.0))
    )

    (up,), (beside,) = (
        left_beside(images, one, np.array([40.0]), np.array([60.0])) for one in (north, east)
    )

    assert beside == pytest.approx(up, rel=0.02)


def test_the_last_detector_leaves_more():
    beside = star(4, 5)

    share = [left(beside, detector)[0] / starlight(beside, detector)[0] for detector in (1, 5, 6)]

    assert share[0] == pytest.approx(share[1])
    assert share[2] > 1.5 * share[1]
