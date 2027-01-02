from dataclasses import replace

import numpy as np
import pytest
from conftest import DEC, RA
from conftest import VISIT as VISITED
from scipy.ndimage import gaussian_filter
from test_tracks import views

from faintpath import orbit_search as module
from faintpath.motion import Viewpoints, earth
from faintpath.orbit_search import OWN, WIDTH, OrbitSearch, limit, together
from faintpath.square import SquareField
from faintpath.tracks import Visit

STEP = 3.0
SIDE = 121
FIELD = SquareField(RA, DEC, SIDE * STEP)
IMAGES = 30
SEARCH = OrbitSearch(FIELD, STEP)
BODY = np.array([40.0, -25.0, 1.2, -0.7, 1 / 120])
"""North, west, motion and 1 / distance of a body in the middle of the visit."""


def moments() -> Viewpoints:
    """Return 15 pairs of images. Two minutes are between the images of a pair."""
    single = views(IMAGES // 2)
    mjd = np.repeat(single.mjd, 2) + np.tile([0, 2 / 1440], IMAGES // 2)
    return Viewpoints(mjd, np.repeat(single.place, 2, axis=0))


VIEWS = moments()
DAYS_OF_EARTH = (earth(VISITED + 12) - earth(VISITED - 12)) / 2
"""Way of the Earth in twelve days."""
WEIGHT = np.random.default_rng(0).uniform(0.5, 2, IMAGES)[:, None, None] * np.ones((SIDE, SIDE))
VISIT = Visit(FIELD, VIEWS, WEIGHT.sum(axis=(1, 2)))
DETECTORS = np.repeat([1, 2, 3], IMAGES // 3)
"""They look at the field one after the other, as in most real visits."""


def noise(seed: int = 1) -> np.ndarray:
    """Return images without anything, in σ. Close places see the same noise."""
    white = np.random.default_rng(seed).normal(size=(IMAGES, SIDE + 40, SIDE + 40))
    smooth = np.array([gaussian_filter(one, WIDTH / STEP) for one in white])[:, 20:-20, 20:-20]
    return smooth / smooth.std()


def add(images: np.ndarray, body: np.ndarray, strength: float, visit: Visit = VISIT) -> np.ndarray:
    """Return the images with a body that has this many σ in each of them."""
    steps = STEP * (np.arange(SIDE) - SIDE // 2)
    north, west = np.moveaxis(visit.paths(body[None])[0], -1, 0)
    away = (north[:, None, None] - steps[:, None]) ** 2 + (west[:, None, None] - steps) ** 2
    return images + strength * np.exp(-away / (4 * WIDTH**2))


def light(images: np.ndarray, weight: np.ndarray = WEIGHT) -> np.ndarray:
    """Return light times weight, as the model of the fixed sky gives it."""
    return images * np.sqrt(weight)


def uneven(body: np.ndarray) -> np.ndarray:
    """Return a weight that falls towards a hidden star beside the path of a body."""
    steps = STEP * (np.arange(SIDE) - SIDE // 2)
    away = np.hypot(steps[:, None] - body[0] - 8, steps - body[1] + 6)
    return WEIGHT * np.clip(away / 20, 0.02, 1)


def away(found: module.Found, body: np.ndarray) -> np.ndarray:
    """Return the usual distance of each path from the path of a body in arcseconds."""
    steps = found.visit.paths(found.bodies) - found.visit.paths(body[None])
    return np.sqrt((steps**2).sum(axis=-1).mean(axis=1))


EMPTY = noise()


def test_a_faint_body_is_found_on_its_path():
    found = SEARCH(light(add(EMPTY, BODY, 1.8)), WEIGHT, VIEWS, DETECTORS)

    whole = 1.8 * np.sqrt(IMAGES)
    assert found.signal[0] == pytest.approx(whole, abs=1.5)
    assert found.signal[0] > found.signal[1] + 2
    assert away(found, BODY)[0] < 3
    near, far = found.distances()
    assert near[0] < 1 / found.bodies[0, 4] < far[0]
    assert 1 / far[0] - 0.001 < BODY[4] < 1 / near[0] + 0.001
    assert found.light[0] == pytest.approx(1.8 * np.mean(WEIGHT**0.5) / np.mean(WEIGHT), rel=0.2)


def test_paths_that_leave_the_field_do_not_make_the_noise_smaller():
    """All images are from the first and the last days. In between, near bodies cross the field."""
    first = views(IMAGES // 2, days=2)
    ends = Viewpoints(
        np.concatenate([first.mjd - 12, first.mjd + 12]),
        np.concatenate([first.place - DAYS_OF_EARTH, first.place + DAYS_OF_EARTH]),
    )
    visit = Visit(FIELD, ends, WEIGHT.sum(axis=(1, 2)))
    images = light(add(EMPTY, BODY, 1.8, visit))

    for nearest in (80, 30):
        found = replace(SEARCH, nearest=nearest)(images, WEIGHT, ends, DETECTORS)
        assert found.signal[0] == pytest.approx(1.8 * np.sqrt(IMAGES), abs=1.5)


def test_distances_are_as_exact_as_stated():
    rng = np.random.default_rng(5)
    close = 1 / rng.uniform(90, 300, 12)
    motion = VISIT.fastest(close)[:, None] * rng.uniform(-0.6, 0.6, (12, 2))
    bodies = np.column_stack([rng.uniform(-60, 60, (12, 2)), motion, close])
    off = []
    for seed in range(len(bodies)):
        body = bodies[seed]
        found = SEARCH(light(add(noise(seed), body, 2.5)), WEIGHT, VIEWS, DETECTORS)
        near, far = found.distances()
        unsure = (1 / near[0] - 1 / far[0]) / 2 if np.isfinite(far[0]) else 1 / near[0]
        off.append((found.bodies[0, 4] - body[4]) / unsure)

    assert 0.4 < np.sqrt(np.mean(np.square(off))) < 1.5


COLOURS = np.array([3.4, 0.2, 2.0])
"""A body that the second detector hardly sees, in σ for each image."""


def coloured(seed: int, body: np.ndarray, strength: np.ndarray = COLOURS) -> np.ndarray:
    """Return noise with a body that has another brightness in each detector."""
    empty = noise(seed)
    grey = add(empty, body, 1.0) - empty
    return light(empty + strength[DETECTORS - 1][:, None, None] * grey)


def test_a_body_with_strong_colours_gets_a_better_orbit(monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(8)
    close = 1 / rng.uniform(90, 200, 12)
    motion = VISIT.fastest(close)[:, None] * rng.uniform(-0.6, 0.6, (12, 2))
    bodies = np.column_stack([rng.uniform(-60, 60, (12, 2)), motion, close])
    images = [coloured(seed, bodies[seed]) for seed in range(len(bodies))]

    once_more = [SEARCH(one, WEIGHT, VIEWS, DETECTORS) for one in images]
    monkeypatch.setattr(module, "WORTH", np.inf)
    before = [SEARCH(one, WEIGHT, VIEWS, DETECTORS) for one in images]

    for new, old in zip(once_more, before, strict=True):
        np.testing.assert_array_equal(new.signal, old.signal)
        weak = old.signal <= 5.5
        np.testing.assert_array_equal(new.bodies[weak], old.bodies[weak])
        np.testing.assert_array_equal(new.first, old.bodies)  # these have the signals
    off = [
        [away(found, bodies[k])[0] for k, found in enumerate(each)] for each in (once_more, before)
    ]
    assert np.mean(off[0]) < 0.9 * np.mean(off[1])
    right = [
        found.close[0, 0] < 1 / d < found.close[0, 1]
        for found, d in zip(once_more, 1 / close, strict=True)
    ]
    assert 6 <= sum(right) <= 11


def test_the_light_of_each_detector_counts_alone():
    images = coloured(3, BODY, np.array([6, -0.6, 4]))
    grey = module.Ground(images, WEIGHT, VISIT, STEP)
    ground = grey.with_own_light(DETECTORS)

    signal, average = ground.measure(BODY[None])

    _, one, weight, _ = grey.along(VISIT.paths(BODY[None]))
    each = [
        one[0, n == DETECTORS].sum() / np.sqrt(weight[0, n == DETECTORS].sum()) for n in (1, 2, 3)
    ]
    assert signal[0] == pytest.approx(np.sqrt(np.sum(np.maximum(each, 0) ** 2)))
    assert signal[0] > grey.measure(BODY[None])[0][0]
    assert average == pytest.approx(grey.measure(BODY[None])[1])
    top = ground.climb(BODY[None], (1 / 500, 1 / 80))
    steps = np.random.default_rng(2).normal(size=(2000, 5)) * [0.5, 0.5, 0.1, 0.1, 5e-5]
    assert ground.measure(top + steps)[0].max() < ground.measure(top)[0][0] + 0.01


def test_no_better_orbit_is_left_beside_the_fitted_one():
    """Near bodies have several tops. The search keeps one orbit for each place, and can miss the best."""
    rng = np.random.default_rng(4)
    close = 1 / rng.uniform(32, 60, 10)
    motion = VISIT.fastest(close)[:, None] * rng.uniform(-0.6, 0.6, (10, 2))
    bodies = np.column_stack([rng.uniform(-40, 40, (10, 2)), motion, close])
    search = replace(SEARCH, nearest=30)
    left = []
    for seed in range(len(bodies)):
        body = bodies[seed]
        images = coloured(seed, body)
        found = search(images, WEIGHT, VIEWS, DETECTORS)
        *joined, moments, kinds = together(
            limit(images, WEIGHT, module.MOST), WEIGHT, VIEWS, DETECTORS
        )
        assert len(moments.mjd) == len(kinds)
        ground = module.Ground(*joined, found.visit, STEP).with_own_light(kinds)
        true = ground.climb(body[None], (1 / 500, 1 / 30))
        both = [ground.measure(one)[0][0] for one in (true, found.bodies[:1])]
        left.append(both[0] - both[1])
    assert max(left) < 0.1


def test_the_range_of_distances_counts_all_tops():
    one = module.likely(np.array([8.0]), np.array([0.02]), np.array([0.001]))
    assert one == pytest.approx((0.019, 0.021), abs=2e-5)

    tops = np.array([8.1, 8.0, 3.0]), np.array([0.020, 0.026, 0.05]), np.array([2e-4, 2e-4, 1e-3])
    low, high = module.likely(*tops)
    assert low == pytest.approx(0.0198, abs=1e-4)
    assert high == pytest.approx(0.026, abs=1e-4)

    # The first top is far better, and then the other ones do not matter.
    clear = module.likely(np.array([12.0, 8.0, 3.0]), *tops[1:])
    assert clear == pytest.approx((0.0198, 0.0202), abs=1e-5)

    # Without any swing nobody knows how far the body is.
    low, high = module.likely(np.array([8.0]), np.array([0.002]), np.array([0.004]))
    assert low == -np.inf
    assert high == pytest.approx(0.0067, abs=3e-4)
    assert module.likely(np.array([8.0]), np.array([0.01]), np.array([np.nan])) == (-np.inf, np.inf)


def test_images_that_do_not_show_a_body_tell_nothing_about_its_distance():
    calm = light(add(0 * EMPTY, BODY, 1))
    calm[DETECTORS == 2] = 0
    whole = module.Ground(calm, WEIGHT, VISIT, STEP)
    weight = np.where(DETECTORS[:, None, None] == 2, 0, WEIGHT)
    without = module.Ground(calm, weight, VISIT, STEP)

    grey, own, less = (
        ground.unsure(BODY[None], np.array([8.0]))[0]
        for ground in (whole, whole.with_own_light(DETECTORS), without)
    )

    assert own == pytest.approx(less, rel=0.05)
    assert abs(own / grey - 1) > 0.15


def test_a_faint_body_beside_a_bright_one_keeps_its_own_orbit():
    second = BODY + np.array([20, 6, 0, 0, 0])
    images = add(add(EMPTY, BODY, 5), second, 2)

    found = SEARCH(light(images), WEIGHT, VIEWS, DETECTORS)

    assert away(found, BODY)[0] < 2
    assert away(found, second)[1] < 3


def test_the_climb_ends_at_the_top():
    images = add(EMPTY, BODY, 4)
    found = SEARCH(light(images), WEIGHT, VIEWS, DETECTORS)
    joined = together(limit(light(images), WEIGHT, module.MOST), WEIGHT, VIEWS, DETECTORS)
    ground = module.Ground(*joined[:2], found.visit, STEP)
    top = ground.measure(found.bodies[:1])[0][0]

    steps = np.random.default_rng(2).normal(size=(2000, 5)) * [0.5, 0.5, 0.1, 0.1, 5e-5]

    assert ground.measure(found.bodies[0] + steps)[0].max() < top + 0.01


@pytest.mark.parametrize("own_light", [False, True])
def test_the_climb_ends_at_the_top_beside_a_hidden_star(own_light: bool):
    weight = uneven(BODY)
    ground = module.Ground(light(add(EMPTY, BODY, 4), weight), weight, VISIT, STEP)
    if own_light:
        ground = ground.with_own_light(DETECTORS)
    steps = np.array([0.02, 0.02, 0.002, 0.002, 1e-6])
    beside = BODY + np.array([2, 1, 0.1, 0, 0])

    paths, ways = VISIT.paths_and_ways(beside[None])
    _, _, own, change = ground.along(paths)
    slope = np.einsum("bma,bmai->i", change, ways) / np.sqrt(own.sum())
    up, down = (ground.measure(beside + way * np.diag(steps))[0] for way in (1, -1))
    np.testing.assert_allclose(slope, (up - down) / (2 * steps), rtol=0.01)

    top = ground.climb(beside[None], (1 / 500, 1 / 80))
    around = np.random.default_rng(2).normal(size=(2000, 5)) * [0.5, 0.5, 0.1, 0.1, 5e-5]
    assert ground.measure(top + around)[0].max() < ground.measure(top)[0][0] + 0.01


def test_noise_alone_gives_no_strong_signal():
    found = SEARCH(light(EMPTY), WEIGHT, VIEWS, DETECTORS)

    assert 3 < found.signal[0] < 6
    assert np.all(np.diff(found.signal) <= 0)
    # Weak ones are also in the list, down to the lowest one.
    assert np.count_nonzero(found.signal < module.MORE_THAN_ONE) > 20
    assert found.signal[-1] < module.LOWEST + 0.1
    # The noise is measured, so its size does not matter.
    louder = SEARCH(1.2 * light(EMPTY), WEIGHT, VIEWS, DETECTORS)
    assert louder.signal[0] == pytest.approx(found.signal[0], abs=0.2)


def without_the_look_at_bright_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leave out the second check for motion, to see what the first one does alone."""
    monkeypatch.setattr(OrbitSearch, "_like_bodies", lambda *these: np.ones(len(these[2]), bool))


def test_what_stands_still_is_no_candidate(monkeypatch: pytest.MonkeyPatch):
    still = np.array([30.0, 20, 0, 0, 1e-9])
    images = light(add(EMPTY, still, 1.8))
    far = replace(SEARCH, farthest=1e5)  # so far away that nothing moves

    assert far(images, WEIGHT, VIEWS, DETECTORS).signal[0] < 6
    without_the_look_at_bright_ones(monkeypatch)
    assert far(images, WEIGHT, VIEWS, DETECTORS).signal[0] < 6
    monkeypatch.setattr(module, "MOVES", -np.inf)
    assert far(images, WEIGHT, VIEWS, DETECTORS).signal[0] > 7


def short(days: float) -> Viewpoints:
    """Return the same images during fewer days."""
    single = views(IMAGES // 2, days)
    mjd = np.repeat(single.mjd, 2) + np.tile([0, 2 / 1440], IMAGES // 2)
    return Viewpoints(mjd, np.repeat(single.place, 2, axis=0))


@pytest.mark.parametrize("days", [1, 3, 8, 24])
@pytest.mark.parametrize("strength", [6, 20])
def test_a_bright_star_that_changes_is_no_candidate(
    monkeypatch: pytest.MonkeyPatch, days: float, strength: float
):
    """Each image shows it far above the limit for single images, so its places look flat."""
    moments = short(days)
    visit = Visit(FIELD, moments, WEIGHT.sum(axis=(1, 2)))
    between = np.array([31.5, 19.5, 0, 0, 1e-9])  # as far as possible from the places of the raster
    still = light(add(EMPTY, between, strength, visit))
    noise_alone = SEARCH(light(EMPTY), WEIGHT, moments, DETECTORS).signal.max(initial=4)

    found = SEARCH(still, WEIGHT, moments, DETECTORS)
    assert found.signal.max(initial=0) < noise_alone + 1.5
    without_the_look_at_bright_ones(monkeypatch)
    if (days, strength) != (24, 6):  # there the first check is enough
        assert SEARCH(still, WEIGHT, moments, DETECTORS).signal[0] > noise_alone + 4


def test_a_planet_is_found_beside_a_brighter_star_that_changes():
    star = np.array([-60.0, 45, 0, 0, 1e-9])
    found = SEARCH(light(add(add(EMPTY, BODY, 2.5), star, 20)), WEIGHT, VIEWS, DETECTORS)

    assert found.signal[0] > 12
    assert away(found, BODY)[0] < 3


@pytest.mark.parametrize("days", [1, 3, 8])
@pytest.mark.parametrize("distance", [100, 480])
def test_a_bright_planet_that_creeps_is_still_a_candidate(days: float, distance: float):
    slow = np.array([20.0, -30, 0, 0, 1 / distance])
    moments = short(days)
    visit = Visit(FIELD, moments, WEIGHT.sum(axis=(1, 2)))

    found = SEARCH(light(add(EMPTY, slow, 20, visit)), WEIGHT, moments, DETECTORS)
    assert found.signal[0] > 20
    assert away(found, slow)[0] < 1


def beside_hidden_stars(rng: np.random.Generator, place: np.ndarray) -> np.ndarray:
    """Return a weight with five hidden stars around a place, a little different in each image."""
    steps = STEP * (np.arange(SIDE) - SIDE // 2)
    weight = WEIGHT
    for _ in range(5):
        far, angle = rng.uniform(6, 25), rng.uniform(0, 2 * np.pi)
        north, west = place + far * np.array([np.cos(angle), np.sin(angle)])
        size = rng.uniform(3, 9, IMAGES)[:, None, None]
        away = (steps[:, None] - north) ** 2 + (steps - west) ** 2
        weight = weight * (1 - 0.98 * np.exp(-away / (2 * size**2)))
    return weight


def searched(
    days: float, weight: np.ndarray, bodies: list[tuple[np.ndarray, np.ndarray]]
) -> module.Found:
    """Search images in which bodies have a certain number of σ, where nothing is hidden."""
    moments = short(days)
    visit = Visit(FIELD, moments, weight.sum(axis=(1, 2)))
    images = EMPTY + sum(
        strength[:, None, None] * (add(EMPTY, body, 1, visit) - EMPTY) for body, strength in bodies
    ) * np.sqrt(weight / WEIGHT)
    return SEARCH(light(images, weight), weight, moments, DETECTORS)


def flickering(rng: np.random.Generator, strength: float) -> np.ndarray:
    """Return the strength of a star with a strong colour that changes from image to image."""
    colours = rng.lognormal(0, 1, 3)[DETECTORS - 1]
    return strength * colours * rng.lognormal(0, 1, IMAGES)


# Each of these passed as a candidate with up to 20 σ when one part of the check was missing.
@pytest.mark.parametrize(
    ("days", "strength", "seed"),
    [(1, 6, 5), (1, 20, 38), (3, 20, 38), (3, 20, 119), (3, 6, 160), (8, 20, 287)],
)
def test_a_star_that_flickers_is_no_candidate(days: float, strength: float, seed: int):
    rng = np.random.default_rng([seed, 2])
    place = rng.uniform(-60, 60, 2)
    weight = beside_hidden_stars(rng, place)
    star = np.array([*place, 0, 0, 1e-9])

    found = searched(days, weight, [(star, flickering(rng, strength))])
    assert found.signal.max(initial=0) < 7


@pytest.mark.parametrize(
    ("days", "strength", "seed"), [(3, 20, 4), (3, 6, 16), (8, 20, 15), (24, 20, 199)]
)
def test_two_stars_that_flicker_are_no_candidate(days: float, strength: float, seed: int):
    rng = np.random.default_rng([seed, 3])
    place = rng.uniform(-60, 60, 2)
    weight = beside_hidden_stars(rng, place)
    angle, far = rng.uniform(0, 6.3), rng.uniform(8, 25)
    other = place + far * np.array([np.cos(angle), np.sin(angle)])
    stars = [
        (np.array([*here, 0, 0, 1e-9]), flickering(rng, bright))
        for here, bright in ((place, strength), (other, 0.4 * strength))
    ]

    assert searched(days, weight, stars).signal.max(initial=0) < 7


@pytest.mark.parametrize(
    ("days", "strength", "seed"), [(3, 6, 47), (3, 6, 81), (3, 6, 97), (3, 20, 49), (8, 6, 1)]
)
def test_a_slow_planet_beside_hidden_stars_is_a_candidate(days: float, strength: float, seed: int):
    rng = np.random.default_rng([seed, 1])
    place = rng.uniform(-60, 60, 2)
    weight = beside_hidden_stars(rng, place)
    colours = rng.lognormal(0, 0.4, 3)[DETECTORS - 1]
    close = 1 / rng.uniform(100, 480)
    fastest = Visit(FIELD, short(days), weight.sum(axis=(1, 2))).fastest(np.array([close]))[0]
    planet = np.array([*place, *(rng.uniform(-0.5, 0.5, 2) * fastest), close])

    found = searched(days, weight, [(planet, strength * colours)])
    assert found.signal[0] > 7
    assert np.hypot(*(found.bodies[0, :2] - place)) < 5


@pytest.mark.parametrize("days", [0.8, 3])
@pytest.mark.parametrize("seed", range(6))
def test_a_bright_planet_with_colours_that_creeps_is_a_candidate(days: float, seed: int):
    """Its light differs by a quarter from image to image, because each sees another colour."""
    rng = np.random.default_rng([seed, 4])
    slow = np.array([20.0, -30, 0, 0, 1 / 480])
    found = searched(days, WEIGHT, [(slow, 20 * rng.lognormal(0, 0.25, IMAGES))])

    assert found.signal[0] > 20
    assert away(found, slow)[0] < 1


def of_changing(strength: np.ndarray, body: np.ndarray = BODY) -> np.ndarray:
    """Return noise with a body that has another brightness in each image."""
    return EMPTY + strength[:, None, None] * (add(EMPTY, body, 1) - EMPTY)


@pytest.mark.parametrize("seed", range(6))
def test_a_few_images_alone_are_no_candidate(monkeypatch: pytest.MonkeyPatch, seed: int):
    """Beside a very bright star, a few images can make a signal on an orbit that fits by chance."""
    order = np.random.default_rng([seed, 5]).permutation(IMAGES // 2)
    # The two images of a moment see the same light.
    images = light(of_changing(np.repeat(np.where(order < 7, 12.0, 0.0), 2)))

    assert SEARCH(images, WEIGHT, VIEWS, DETECTORS).signal.max(initial=0) < 7
    monkeypatch.setattr(module, "CHANGES", 1.0)
    found = SEARCH(images, WEIGHT, VIEWS, DETECTORS)
    assert found.signal[0] > 8
    assert away(found, BODY)[0] < 5


@pytest.mark.parametrize("image", [0, 13, 29])
def test_a_planet_that_passes_a_star_is_a_candidate(image: int):
    """The images there are much brighter. The search knows this only from the other images."""
    path = VISIT.paths(BODY[None])[0]
    there = np.linalg.norm(path - path[image], axis=1) < WIDTH
    assert 2 <= there.sum() <= 4  # one moment, or two while the planet hardly moves

    found = SEARCH(light(of_changing(np.where(there, 40.0, 5.0))), WEIGHT, VIEWS, DETECTORS)

    assert found.signal[0] > 18
    assert away(found, BODY)[0] < 2


def test_one_place_of_a_path_may_show_something_else():
    slow = np.array([30.0, 20, 0, 0, 1e-9])
    path, still = VISIT.paths(np.array([BODY, slow]))
    steady, once, twice = np.full((3, IMAGES), 9.0)
    once[8:10] = twice[8:10] = twice[20:22] = 60

    def changes(strength: np.ndarray, body: np.ndarray, *, passing: bool) -> float:
        images = light(of_changing(strength, body))
        ground = module.Ground(images, WEIGHT, VISIT, STEP)
        return ground.changes(path if body is BODY else still, DETECTORS, passing=passing)

    assert changes(steady, BODY, passing=False) < 1
    assert changes(once, BODY, passing=False) > 9
    assert changes(once, BODY, passing=True) < 1
    assert changes(twice, BODY, passing=True) > 9
    # What stands still is at one place all the time.
    assert changes(once, slow, passing=True) > 9


@pytest.mark.parametrize("wrong", [[0, 0, 1.6, 0, 0], [0, 0, 0, 3, 0], [0, 0, 0, 0, 0.004]])
def test_a_bright_planet_found_on_a_wrong_orbit_is_a_candidate(wrong: list[float]):
    """That orbit shows the planet in some images only. The right one is close to it."""
    turns = np.tile([1, 1, 2, 2, 3, 3], IMAGES // 6)
    ground = SEARCH._ground(light(add(EMPTY, BODY, 40)), WEIGHT, VIEWS, turns)
    orbits = VISIT.orbits(module.STEP_OF_ORBITS, SEARCH.nearest, SEARCH.farthest)
    body = BODY + wrong

    maps, detectors = SEARCH._whole(ground, body)
    assert maps.changes(maps.visit.paths(body[None])[0], detectors, passing=True) > 9
    assert SEARCH._like_a_body(ground, body, orbits, 1)


@pytest.mark.parametrize("wrong", [0.1, 0.2])
def test_wrong_places_in_the_images_are_no_motion(wrong: float):
    """The images show a very bright star a little too far in the south first, then in the north."""
    moments = short(3)
    visit = Visit(FIELD, moments, WEIGHT.sum(axis=(1, 2)))
    images = np.array(
        [
            add(EMPTY, np.array([30.0 + shift, 20, 0, 0, 1e-9]), 300, visit)[image]
            for image, shift in enumerate(np.sqrt(3) * wrong * np.linspace(-1, 1, IMAGES))
        ]
    )

    assert SEARCH(light(images), WEIGHT, moments, DETECTORS).signal.max(initial=0) < 8


def test_steady_light_is_explained_by_the_square_of_its_signal():
    weight = np.array([[4.0, 4, 1, 1, 1, 9, 1e-9]])
    detectors = np.array([1, 1, 2, 2, 2, 3, 3])
    steady = weight * np.array([5, 5, 2, 2, 2, 0, 1e12])  # the last image shows nothing

    assert module.explained(steady, weight, detectors, 1.0) == pytest.approx(8 * 25 + 3 * 4)
    # No body takes light away. Only a little of it can be a brightness that changes.
    negative = weight * np.array([5, 5, 2, 2, 2, -2, 0])
    assert module.explained(negative, weight, detectors, 0.05) < 8 * 25 + 3 * 4 + 9 * 4 / 2


def test_the_images_tell_how_much_light_changes():
    """The formula is the likelihood of a brightness that is spread like a bell curve."""
    rng = np.random.default_rng(3)
    weight = rng.uniform(5, 20, (1, 3000))
    detectors = np.repeat([1, 2, 3], 1000)
    fits = {}
    for change in (0, 0.2, 0.7):
        bright = 10 * (1 + change * rng.normal(size=3000))
        images = weight * bright + np.sqrt(weight) * rng.normal(size=3000)
        fits[change] = [module.explained(images, weight, detectors, m)[0] for m in (0.05, 0.3, 1.0)]

        spread = change * 10
        likelihood = (
            images**2 / weight
            - (images / weight - 10) ** 2 / (1 / weight + spread**2)
            - np.log1p(weight * spread**2)
        ).sum()
        assert fits[change][2] == pytest.approx(likelihood, abs=0.0002 * likelihood + 30)
    assert fits[0][2] < fits[0][0] + 9
    assert fits[0.2][0] + 1000 < fits[0.2][1] == fits[0.2][2]
    assert fits[0.7][1] + 1000 < fits[0.7][2]


@pytest.mark.parametrize("strength", [4, 8])
def test_what_stands_still_in_one_detector_is_no_candidate(
    monkeypatch: pytest.MonkeyPatch, strength: float
):
    """A very red star that is brighter than in other visits looks like this."""
    images = EMPTY.copy()
    star = add(EMPTY, np.array([30.0, 20, 0, 0, 1e-9]), strength)
    images[DETECTORS == 2] = star[DETECTORS == 2]
    noise_alone = SEARCH(light(EMPTY), WEIGHT, VIEWS, DETECTORS).signal[0]

    found = SEARCH(light(images), WEIGHT, VIEWS, DETECTORS)
    assert found.signal[0] == pytest.approx(noise_alone, abs=0.1)
    without_the_look_at_bright_ones(monkeypatch)
    found = SEARCH(light(images), WEIGHT, VIEWS, DETECTORS)
    assert found.signal[0] == pytest.approx(noise_alone, abs=0.1)
    monkeypatch.setattr(module, "MORE_THAN_ONE", -np.inf)
    assert SEARCH(light(images), WEIGHT, VIEWS, DETECTORS).signal[0] > noise_alone + 1


def test_the_rules_count_in_units_of_the_measured_noise():
    """Where the model states too much noise, a body must not need more signal than elsewhere."""
    slow = np.array([20.0, -30, 0.3, 0.2, 1 / 400])
    found = 0
    for seed in range(20):
        images = add(noise(seed), slow, 7 / np.sqrt(IMAGES))
        result = SEARCH(0.75 * light(images), WEIGHT, VIEWS, DETECTORS)
        found += bool(np.any((away(result, slow) < 8) & (result.signal > 5)))

    assert found >= 19


def test_a_body_may_be_seen_by_a_single_detector():
    images = light(add(EMPTY, BODY, 1.8))
    one = np.full(IMAGES, 3)
    assert away(SEARCH(images, WEIGHT, VIEWS, one), BODY)[0] < 3


def test_the_search_loses_nothing_against_a_climb_from_the_truth():
    rng = np.random.default_rng(6)
    for seed in range(8):
        close = 1 / rng.uniform(85, 400)
        motion = VISIT.fastest(np.array(close)) * rng.uniform(-0.65, 0.65, 2)
        body = np.array([*rng.uniform(-60, 60, 2), *motion, close])
        images = light(add(noise(seed), body, 2.5))
        found = SEARCH(images, WEIGHT, VIEWS, DETECTORS)

        joined = together(limit(images, WEIGHT, module.MOST), WEIGHT, VIEWS, DETECTORS)
        ground = module.Ground(*joined[:2], found.visit, STEP)
        best = ground.climb(body[None], (1 / 500, 1 / 80))

        signals, _ = ground.measure(np.concatenate([found.bodies[:1], best]))
        assert signals[0] > signals[1] - 0.05


def test_the_search_around_a_body_gives_the_signal_of_the_whole_search():
    rng = np.random.default_rng(7)
    same = 0
    for seed in range(8):
        close = 1 / rng.uniform(85, 400)
        motion = VISIT.fastest(np.array(close)) * rng.uniform(-0.65, 0.65, 2)
        body = np.array([*rng.uniform(-60, 60, 2), *motion, close])
        images = light(add(noise(seed), body, rng.uniform(1, 2.5)))
        whole = SEARCH(images, WEIGHT, VIEWS, DETECTORS)
        own = np.hypot(*(whole.bodies[:, :2] - body[:2]).T) < module.SAME

        near = SEARCH.around(images, WEIGHT, VIEWS, DETECTORS, body[None], whole.noise)

        same += abs(near[0] - max(whole.signal[own], default=0)) < 0.05
    assert same >= 7


def test_nothing_is_found_around_an_empty_place_or_outside():
    empty = light(EMPTY)
    whole = SEARCH(empty, WEIGHT, VIEWS, DETECTORS)
    places = np.array([[0.0, 0, 1.2, -0.7, 1 / 120], [900, 0, 0, 0, 1 / 120]])

    near = SEARCH.around(empty, WEIGHT, VIEWS, DETECTORS, places, whole.noise)

    assert near[0] < 5.5
    assert near[1] == 0


def test_the_search_around_two_bodies_gives_each_its_own_signal():
    second = np.array([-50.0, 45, -0.5, 0.5, 1 / 90])
    images = light(add(add(EMPTY, BODY, 3), second, 2))
    empty = BODY - [60, 0, 0, 0, 0]

    near = SEARCH.around(images, WEIGHT, VIEWS, DETECTORS, np.array([BODY, second, empty]), 1)

    alone = [SEARCH.around(images, WEIGHT, VIEWS, DETECTORS, b[None], 1)[0] for b in (BODY, second)]
    assert near[:2] == pytest.approx(alone)
    assert near[0] > near[1] + 2 > 9
    assert near[2] < 6


def test_nothing_is_reported_at_the_border_of_the_field():
    body = np.array([SIDE * STEP / 2 - module.EDGE / 2, 0, 0.2, -0.3, 1 / 300])
    images = light(add(EMPTY, body, 4))

    assert SEARCH.around(images, WEIGHT, VIEWS, DETECTORS, body[None], 1)[0] == 0


@pytest.mark.parametrize("strength", [20, 1000])
def test_a_bright_body_is_one_candidate(strength: float):
    found = SEARCH(light(add(EMPTY, BODY, strength)), WEIGHT, VIEWS, DETECTORS)

    assert away(found, BODY)[0] < 1
    assert found.signal[0] > 15
    assert np.all(found.signal[1:] < 6)
    expected = strength * np.mean(WEIGHT**0.5) / np.mean(WEIGHT)
    assert found.light[0] == pytest.approx(expected, rel=0.2)


def test_two_bodies_are_two_candidates():
    second = np.array([-50.0, 45, -0.5, 0.5, 1 / 90])
    images = add(add(EMPTY, BODY, 3), second, 2.5)

    found = SEARCH(light(images), WEIGHT, VIEWS, DETECTORS)

    assert away(found, BODY)[0] < 2
    assert away(found, second)[1] < 2
    assert found.signal[2] < 6


def test_a_flash_in_one_image_is_no_candidate():
    images = EMPTY.copy()
    images[7, 55:60, 55:60] += 1000
    assert SEARCH(light(images), WEIGHT, VIEWS, DETECTORS).signal[0] < 6


def test_a_body_that_comes_into_the_field_is_found():
    fast = np.array([-150.0, 0, 9, 0, 1 / 90])
    weight = WEIGHT.copy()
    images = light(add(EMPTY, fast, 3))
    inside = np.abs(VISIT.paths(fast[None])[0]).max(axis=1) < SIDE / 2 * STEP
    assert 8 < np.count_nonzero(inside) < 25

    found = SEARCH(images, weight, VIEWS, DETECTORS)

    # In the middle of the visit it must be far enough from the border.
    assert away(found, fast).min() < 3 or np.abs(VISIT.paths(fast[None])[0]).max() > 150


def test_images_of_one_moment_are_added():
    order = np.random.default_rng(1).permutation(IMAGES)
    mixed = Viewpoints(VIEWS.mjd[order], VIEWS.place[order])

    added, weight, times, kinds = together(
        light(EMPTY)[order], WEIGHT[order], mixed, DETECTORS[order]
    )

    assert len(added) == len(weight) == len(times.mjd) == IMAGES // 2
    np.testing.assert_allclose(added, light(EMPTY)[::2] + light(EMPTY)[1::2], atol=1e-5)
    np.testing.assert_allclose(weight, WEIGHT[::2] + WEIGHT[1::2], rtol=1e-6)
    np.testing.assert_allclose(times.mjd, VIEWS.mjd[::2] + 1 / 1440, atol=1e-9)
    np.testing.assert_allclose(times.place, VIEWS.place[::2])
    np.testing.assert_array_equal(kinds, DETECTORS[::2])


def test_images_of_two_detectors_are_never_added():
    turns = np.tile([2, 1], IMAGES // 2)
    added, weight, times, kinds = together(light(EMPTY), WEIGHT, VIEWS, turns)

    assert len(added) == len(weight) == len(times.mjd) == IMAGES
    np.testing.assert_array_equal(kinds, turns[::-1])


def test_several_processes_give_the_same_result(monkeypatch: pytest.MonkeyPatch):
    images = light(add(EMPTY, BODY, 1.8))
    one = SEARCH(images, WEIGHT, VIEWS, DETECTORS)
    monkeypatch.setattr(module, "LONG", 100)

    two = replace(SEARCH, processes=2)(images, WEIGHT, VIEWS, DETECTORS)

    np.testing.assert_allclose(two.signal, one.signal, rtol=0.01)
    np.testing.assert_allclose(two.bodies[0], one.bodies[0], rtol=1e-6)


def test_places_without_any_image():
    weight = WEIGHT.copy()
    weight[:, 40:80, :50] = 0
    images = np.where(weight > 0, light(add(EMPTY, BODY, 2.5)), 0)

    found = SEARCH(images, weight, VIEWS, DETECTORS)

    assert np.all(np.isfinite(found.signal))
    assert away(found, BODY)[0] < 3 or found.signal[0] < 6
    assert OWN > 2 * WIDTH


def test_a_candidate_is_the_planet_that_gives_most_of_its_light():
    images = np.zeros((4, 21, 21))
    images[:, 10, 10] = 5, 3, 1, 1  # a planet that stands still in the middle
    images[2:, 10, 20] = 3  # something else
    planets = np.array([np.zeros((4, 2)), np.full((4, 2), 24.0)])
    right = np.zeros((4, 2))
    turned = np.array([[0.0, 0], [0, 0], [0, 30], [0, 30]])
    beside = np.array([[0.0, 60], [0, 0], [0, 30], [0, 30]])  # begins outside of the maps

    touched = np.array([[0.0, 0], [0, 30], [0, 30], [0, 30]])

    shows = module.shows(images, STEP, np.array([right, turned, beside, touched]), planets)

    assert shows.tolist() == [[True, False], [True, False], [False, False], [False, False]]
    dark = module.shows(-images, STEP, np.array([right, right + 24]), planets)
    assert not dark[0].any(), "less than nothing is no light"
    assert not dark[1, 0]
