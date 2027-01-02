"""A body is there again in other images. Chance is not."""

from dataclasses import replace

import numpy as np
import pytest
from test_orbit_search import BODY, IMAGES, WIDTH, add, noise
from test_possible import GROUND, LATER, POSSIBLE, prepared

from faintpath.again import (
    BESIDE,
    CHANGES,
    LOST,
    SURE,
    Again,
    Area,
    _beside,
    added,
    dimming,
    look,
    signal_of,
    steady,
)
from faintpath.orbit_search import MOST
from faintpath.possible import Possible, Table, followed, measured
from faintpath.square import SquareField

STEP = 3.0
SIDE = 241
LEAVING = np.array([2e-4])
"""How fast the body moves away from us. Nobody knows it."""
DISTANCES = 80.0, 500.0
BRIGHT = 1.8
"""Signal of the body in each image."""


def centre() -> SquareField:
    """Return a field around the place where the body is half a year later."""
    wide = SquareField(GROUND.visit.field.ra, GROUND.visit.field.dec, SIDE * STEP)
    middle = followed(GROUND.visit, BODY[None], LEAVING, wide, LATER)[0].mean(axis=0)
    ra, dec = wide.places(middle[:1] + 60, middle[1:] - 80)
    return replace(wide, ra=float(ra[0]), dec=float(dec[0]))


FIELD = centre()


def later(strength: float, seed: int = 5, side: int = SIDE, body: Table = BODY) -> Area:
    """Return the images of another visit, with a body if it has any strength."""
    random = np.random.default_rng(seed)
    images = np.concatenate([noise(seed * 100 + k)[:, :side, :] for k in range(3)], axis=1)
    images = np.concatenate([images, images[:, ::-1]], axis=2)[:, :side, :side]
    steps = STEP * (np.arange(side) - side // 2)
    north, west = np.moveaxis(followed(GROUND.visit, body[None], LEAVING, FIELD, LATER)[0], -1, 0)
    away = (north[:, None, None] - steps[:, None]) ** 2 + (west[:, None, None] - steps) ** 2
    images = images + strength * np.exp(-away / (4 * WIDTH**2))
    weight = random.uniform(0.5, 2, IMAGES)[:, None, None] * np.ones((side, side))
    return Area("later", FIELD, LATER, images * np.sqrt(weight), weight, STEP)


@pytest.fixture(scope="module")
def there() -> Again:
    found = look(GROUND, POSSIBLE, DISTANCES, [later(BRIGHT, seed=7)], steady(9))
    assert found is not None
    return found


@pytest.fixture(scope="module")
def nothing() -> Again:
    found = look(GROUND, POSSIBLE, DISTANCES, [later(0)], steady(9))
    assert found is not None
    return found


def test_a_body_is_found_again_half_a_year_later(there: Again):
    true = followed(GROUND.visit, BODY[None], LEAVING, FIELD, LATER)[0]
    light = later(BRIGHT, seed=7).ground().along(true[None])[0][0]
    assert light - 0.1 < there.found < light + 0.5
    assert there.usual == pytest.approx(BRIGHT * np.sqrt(IMAGES), rel=0.1)
    assert there.elsewhere.max() < there.found - 3
    assert there.covered > 0.9
    assert there.times > 1000
    assert np.sqrt(((there.paths[0] - true) ** 2).sum(axis=1).mean()) < 4


@pytest.mark.parametrize("trial", [29, 142])
def test_a_body_is_found_again_if_noise_has_moved_its_orbit(
    trial: int, monkeypatch: pytest.MonkeyPatch
):
    """In 1 of 9 cases, the best orbit has over 9 σ² more than the true one, as here.

    The second body is also missed if only 16,000 orbits are followed.
    """
    monkeypatch.setattr("faintpath.again.PLACES", 2)  # chance does not matter here
    strength = 8 / np.sqrt(IMAGES)
    ground = prepared(add(noise(9000 + trial), BODY, strength))
    top = ground.climb(BODY[None], (1 / DISTANCES[1], 1 / DISTANCES[0]))
    signal, truth = (float(ground.measure(body)[0][0]) for body in (top, BODY[None]))
    assert signal**2 - truth**2 > 9

    possible = Possible.of(ground, top[0], DISTANCES)
    area = later(strength, seed=trial + 50)
    found = look(ground, possible, DISTANCES, [area], steady(signal))

    assert found is not None
    true = followed(GROUND.visit, BODY[None], LEAVING, FIELD, LATER)[0]
    assert np.sqrt(((found.paths[0] - true) ** 2).sum(axis=1).mean()) < 10


def test_chance_is_not_there_again(nothing: Again):
    assert nothing.found < 5.5
    assert nothing.found < nothing.elsewhere.max() + 1
    assert nothing.times < 0.1


def test_a_bright_thing_beside_the_strip_is_no_body():
    """An orbit that loses its light in the visit of the candidate explains nothing."""
    spread = POSSIBLE.bodies.std(axis=0)
    other = BODY + 2 * spread * np.array([0, 0, 1, 1, 0])
    best = float(POSSIBLE.signal.max())
    assert measured(GROUND, other[None])[0] ** 2 < best**2 - 1.5 * LOST

    found = look(GROUND, POSSIBLE, DISTANCES, [later(4, body=other)], steady(9))

    assert found is not None
    assert measured(GROUND, found.body[None])[0] ** 2 > best**2 - LOST


@pytest.mark.parametrize("real", [0.6, 1.0, 1.4])
def test_the_real_noise_is_measured(real: float):
    """The model of the fixed sky is careful in a crowd. Then the stated noise is too high."""
    paths = followed(GROUND.visit, POSSIBLE.bodies[:40], np.zeros(40), FIELD, LATER)
    images = later(BRIGHT)
    found = replace(images, light=images.light * real).measured(paths)
    assert found.noise == pytest.approx(real, rel=0.06)
    signal = found.ground().measure(np.zeros((1, 5)))[0]
    assert signal == pytest.approx(images.ground().measure(np.zeros((1, 5)))[0], rel=0.1)
    assert found.measured(paths + 1e5).noise == pytest.approx(real, rel=0.06)
    paths[:, :5] += np.reshape([1e5, -1e5, 800, -800, np.nan], (5, 1))
    assert found.measured(paths).noise == pytest.approx(real, rel=0.06)


def test_a_wrong_stated_noise_does_not_change_the_answer(there: Again):
    """The images state twice the variance that they have."""
    images = later(BRIGHT, seed=7)
    careful = replace(images, light=images.light / 2, weight=images.weight / 2)
    found = look(GROUND, POSSIBLE, DISTANCES, [careful], steady(9))
    assert found is not None
    assert found.areas[0].noise == pytest.approx(0.5**0.5 * there.areas[0].noise, rel=0.01)
    assert found.found == pytest.approx(there.found, rel=0.03)
    assert found.usual == pytest.approx(there.usual, rel=0.03)
    assert found.elsewhere.mean() == pytest.approx(there.elsewhere.mean(), rel=0.05)


@pytest.mark.parametrize("real", [0.7, 1.0])
def test_the_small_picture_has_the_signal_of_the_path_in_its_middle(real: float):
    area = replace(later(0), noise=real)
    path = np.tile([STEP * 4, -STEP * 7], (IMAGES, 1))
    picture = added(area, path, 30.0)
    _, light, weight, _ = area.ground().along(path[None])
    assert picture[10, 10] == pytest.approx(light.sum() / np.sqrt(weight.sum()), abs=0.01)


@pytest.mark.parametrize("real", [0.7, 1.0])
def test_no_image_shows_more_than_its_limit(real: float):
    """What a bright body is expected to show has the same limit as what it can show."""
    bright = replace(later(0), light=np.full((IMAGES, SIDE, SIDE), 1e6, np.float32), noise=real)
    ground = bright.ground()
    shown = ground.light / np.sqrt(ground.weight)
    assert shown.max(axis=(1, 2)) == pytest.approx(bright.most)
    assert shown.min(axis=(1, 2)) == pytest.approx(bright.most)
    sure = ground.weight[:, 0, 0][None].astype(float)
    assert signal_of(1e6, sure, bright.most)[0] == pytest.approx(
        ground.light[:, 0, 0].sum() / np.sqrt(sure.sum())
    )


def test_chance_is_measured_at_other_places():
    random = np.random.default_rng(1)
    steps = np.abs([_beside(random, 10.0) for _ in range(300)]).max(axis=1)
    assert steps.min() > 10 * BESIDE[0]
    assert steps.max() < 10 * BESIDE[1]


def test_places_that_no_image_shows_say_nothing():
    far = replace(later(0), field=replace(FIELD, dec=FIELD.dec + 5))
    assert look(GROUND, POSSIBLE, DISTANCES, [far], steady(9)) is None


def test_images_with_hardly_any_good_place_say_nothing():
    blind = later(0)
    corner = np.zeros(blind.weight.shape[1:])
    corner[:6, :6] = 1
    blind = replace(blind, weight=blind.weight * corner, light=blind.light * corner)
    found = look(GROUND, POSSIBLE, DISTANCES, [blind], steady(9))
    assert found is not None
    assert found.covered < 0.1
    assert found.times == pytest.approx(1, abs=0.1)


def test_images_of_a_part_of_the_strip_say_less(nothing: Again):
    small = later(0, side=61)
    found = look(GROUND, POSSIBLE, DISTANCES, [small], steady(9))
    assert found is not None
    assert 0.05 < found.covered < 0.9
    assert nothing.times < found.times
    assert found.times > 1 - found.covered


def test_one_orbit_has_to_fit_all_areas(there: Again):
    """A second area with nothing in it takes away half of the signal."""
    both = look(GROUND, POSSIBLE, DISTANCES, [later(BRIGHT, seed=7), later(0, seed=6)], steady(9))
    assert both is not None
    assert len(both.paths) == 2
    assert both.found == pytest.approx(there.found / np.sqrt(2), abs=1.2)
    assert both.times < there.times


def test_each_image_of_a_moment_has_its_own_limit():
    """As in a search: no image counts more than 4 σ, and then those of one moment are added."""
    single = later(3.0)
    light, weight = np.repeat(single.light, 2, axis=0), np.repeat(single.weight, 2, axis=0)
    light[1::2] *= 40
    both = replace(single, light=light, weight=weight, first=2 * np.arange(IMAGES))
    root = MOST * np.sqrt(weight)
    limited = np.clip(light, -root, root)

    ground = both.ground()
    for found, apart in ((ground.light, limited), (ground.weight, weight)):
        np.testing.assert_allclose(found, apart[::2] + apart[1::2], rtol=1e-6)
    assert both.counts.tolist() == [2] * IMAGES

    path = followed(GROUND.visit, BODY[None], LEAVING, FIELD, LATER)[0]
    _, added_up, seen, _ = ground.along(path[None])
    signal = added_up.sum() / np.sqrt(seen.sum())
    assert added(both, path, 30.0)[10, 10] == pytest.approx(signal, rel=0.05)
    some = np.arange(IMAGES) < IMAGES // 2
    half = added_up[0][some].sum() / np.sqrt(seen[0][some].sum())
    assert added(both, path, 30.0, some)[10, 10] == pytest.approx(half, rel=0.05)


@pytest.mark.parametrize(("strength", "times"), [(6, 1), (12, 3)])
def test_a_body_is_very_bright_if_it_is_in_single_images(strength: float, times: float):
    single = later(strength)
    light, weight = np.repeat(single.light, 4, axis=0), np.repeat(single.weight, 4, axis=0)
    four = replace(single, light=light, weight=weight, first=4 * np.arange(IMAGES))
    path = followed(GROUND.visit, BODY[None], LEAVING, FIELD, LATER)[0]
    assert dimming(four, path) == pytest.approx(times, rel=0.1)
    assert dimming(single, path) == pytest.approx(times, rel=0.1)
    expected = signal_of(1e6, np.full((1, IMAGES), 1.0), four.most)
    assert expected == pytest.approx(MOST * np.sqrt(4 * IMAGES))


def test_a_very_bright_body_is_expected_with_the_same_limit_for_each_image():
    found = look(GROUND, POSSIBLE, DISTANCES, [later(40)], steady(9) * 20)
    assert found is not None
    assert found.found == pytest.approx(4 * np.sqrt(IMAGES), rel=0.05)
    assert found.usual == pytest.approx(4 * np.sqrt(IMAGES), rel=0.1)


def test_how_often_says_what_it_should():
    example = Again(
        found=3.0,
        expected=np.full(10, 10.0),
        elsewhere=np.array([2.5, 3.0, 3.5, 2.8, 3.2]),
        covered=1.0,
        body=BODY,
        leaving=0.0,
        paths=(),
    )
    assert example.times == 1 / SURE
    assert replace(example, covered=0.5).times == pytest.approx(0.5, abs=1e-3)
    assert replace(example, found=10.0).times == SURE
    assert replace(example, expected=np.full(10, 3.0)).times == pytest.approx(0.9, abs=0.5)
    # In the middle of what chance gives, and below what a body usually shows.
    unsure = replace(example, found=5.0, expected=np.linspace(2, 12, 11))
    assert 1 < unsure.times < SURE


def test_a_body_can_be_brighter_or_fainter_in_another_visit():
    factors = steady(8)
    assert np.median(factors) == pytest.approx(1, abs=0.1)
    low, high = np.quantile(factors, [0.16, 0.84])
    assert (high - low) / 2 == pytest.approx(np.hypot(CHANGES, 1 / 8), rel=0.15)
    assert factors.min() >= 0.1
    assert factors.max() == pytest.approx(3)
