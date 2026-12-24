import numpy as np
import pytest
from conftest import DEC, MOVER, RA, VISIT

from faintpath.baseline import Baseline
from faintpath.exposure import Exposure
from faintpath.orbits import TrialOrbits, add_along, spread
from faintpath.square import SquareField

FIELD = SquareField(RA, DEC, 621)


def test_moving_world_is_found_where_it_is(photos: list[Exposure]):
    search = Baseline().prepare(FIELD, photos[:16], photos[16:])

    candidates = search(photos[:16])

    times, ras, decs = np.array(MOVER.path).T
    best = candidates[0]
    assert best.signal > 10
    assert best.signal > 1.5 * candidates[1].signal
    assert best.ra == pytest.approx(np.interp(best.mjd, times, ras), abs=10 / 3600)
    assert best.dec == pytest.approx(np.interp(best.mjd, times, decs), abs=10 / 3600)


def test_fixed_stars_disappear(photos: list[Exposure]):
    other_visit = photos[16:]
    search = Baseline().prepare(FIELD, other_visit, photos[:16])

    assert max((c.signal for c in search(other_visit)), default=0) < 6


def test_paths_are_centred_on_the_middle_of_the_visit():
    distance, paths = TrialOrbits(FIELD).paths(np.linspace(VISIT - 8, VISIT + 8, 9))

    assert paths.shape == (66, 9, 2)
    assert not paths[:, 4].any()
    length = np.hypot(*(paths[:, -1] - paths[:, 0]).T)
    assert length[distance.argmin()] > 3 * length[distance.argmax()]


def test_images_are_added_along_the_path():
    images = np.zeros((3, 40, 40))
    path = np.array([[-3, 1], [0, 0], [3, -1]])
    for image, (row, column) in zip(images, path, strict=True):
        image[20 + row, 15 + column] = 1

    total = add_along(images, path)

    assert total[20, 15] == 3
    assert total.sum() == 3


def test_image_shifted_out_of_the_field_adds_nothing():
    assert not add_along(np.ones((1, 10, 10)), np.array([[10, 0]])).any()


def test_spread_ignores_outliers_and_gaps():
    noise = np.random.default_rng(1).normal(0, 2, 10_000)
    noise[:50], noise[50:100] = np.nan, 1e6

    assert spread(noise) == pytest.approx(2, rel=0.05)
