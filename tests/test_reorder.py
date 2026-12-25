import numpy as np
import pytest
from test_orbit_search import IMAGES, VIEWS

from faintpath.motion import Viewpoints, moments
from faintpath.reorder import ORDERS, in_other_order


def test_blocks_of_time_change_places():
    orders = set()
    for seed in range(40):
        other = in_other_order(VIEWS, seed)
        # The images of a moment stay together, and all moments are still there.
        np.testing.assert_array_equal(other.mjd[::2], other.mjd[1::2])
        np.testing.assert_allclose(np.sort(other.mjd[::2]), VIEWS.mjd[::2] + 1 / 1440, atol=1e-9)
        new = np.searchsorted(VIEWS.mjd[::2], other.mjd[::2]) - 1
        np.testing.assert_allclose(other.place[::2], VIEWS.place[::2][new])
        # There are four blocks. Inside of them nothing changes.
        cuts = np.flatnonzero(np.diff(new) != 1)
        assert len(cuts) == 3
        assert np.diff(cuts, prepend=-1, append=len(new) - 1).min() >= 2
        orders.add(tuple(new))
    assert len(orders) > 25
    assert len(ORDERS) == 11


def test_the_images_can_be_in_any_order():
    mixed = np.random.default_rng(1).permutation(IMAGES)
    before, after = (
        in_other_order(v, 3) for v in (VIEWS, Viewpoints(VIEWS.mjd[mixed], VIEWS.place[mixed]))
    )
    np.testing.assert_allclose(after.mjd, before.mjd[mixed])
    assert moments(np.array([5.0, 1.0, 5.001, 3.0])).tolist() == [2, 0, 2, 1]


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 7, 8, 9])
def test_very_short_visits(count: int):
    few = Viewpoints(VIEWS.mjd[: 2 * count : 2], VIEWS.place[: 2 * count : 2])
    for seed in range(5):
        other = in_other_order(few, seed)
        np.testing.assert_allclose(np.sort(other.mjd), few.mjd)
        assert count == 1 or np.abs(other.mjd - few.mjd).max() > 0.1
