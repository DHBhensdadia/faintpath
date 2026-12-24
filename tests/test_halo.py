import numpy as np
import pytest

from faintpath.halo import REACH, Halo


def cone() -> Halo:
    """Return a halo that falls off along the rows and rises along the columns."""
    rows, columns = (np.indices((4 * REACH + 1, 4 * REACH + 1)) - 2 * REACH) / 2
    return Halo(1e-3 + 1e-5 * columns - 2e-5 * rows)


@pytest.mark.parametrize("place", [(40.0, 50.0), (39.6, 50.45), (3.2, 97.0)])
def test_shares_follow_the_distance_from_the_star(place: tuple[float, float]):
    rows, columns, shares = cone().light(np.array(place), (100, 110))

    expected = 1e-3 + 1e-5 * (columns - place[1]) - 2e-5 * (rows - place[0])
    inside = np.maximum(np.abs(rows - place[0]), np.abs(columns - place[1])) <= REACH
    np.testing.assert_allclose(shares[inside], expected[inside], rtol=1e-9)
    assert not shares[~inside].any()


def test_the_halo_begins_where_the_star_shape_ends():
    rows, columns, _ = cone().light(np.array([50.2, 49.7]), (101, 101))

    seen = np.zeros((101, 101), bool)
    seen[rows, columns] = True
    assert not seen[47:54, 47:54].any()
    seen[47:54, 47:54] = True
    assert seen[35:66, 35:66].all()
    assert seen.sum() == 31**2


def test_only_pixels_of_the_image_get_light():
    rows, columns, _ = cone().light(np.array([-4.0, 30.0]), (20, 32))
    nothing, _, _ = cone().light(np.array([-40.0, 30.0]), (20, 32))

    assert (rows.min(), rows.max()) == (0, 11)
    assert (columns.min(), columns.max()) == (15, 31)
    assert len(nothing) == 0


@pytest.mark.parametrize("detector", range(1, 7))
def test_the_measured_halo_is_faint_and_falls_off(detector: int):
    table = Halo.of(detector).table

    rows, columns = (np.indices(table.shape) - 2 * REACH) / 2
    away = np.hypot(rows, columns)
    window = np.maximum(np.abs(rows), np.abs(columns)) < 3.5
    near, far = (
        np.mean(table[(away > low) & (away < high) & ~window]) for low, high in ((3, 5), (11, 15))
    )
    assert np.isfinite(table).all()
    assert table.min() >= 0
    assert 1e-4 < near < 1e-3
    assert far < near / 5
    # Each pixel has four values in the table.
    assert 0.005 < table[~window].sum() / 4 < 0.04
