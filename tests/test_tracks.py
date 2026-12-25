import numpy as np
import pytest
from conftest import DEC, RA, VISIT

from faintpath.bench.planets import Planets, draw, earth
from faintpath.motion import Viewpoints, dynamical_time
from faintpath.square import SquareField
from faintpath.tracks import ARCSECONDS, Visit

FIELD = SquareField(RA, DEC, 600)
STEP = 4.0


def views(count: int = 40, days: float = 16) -> Viewpoints:
    """Return a visit from an orbit around the Earth."""
    mjd = np.sort(np.random.default_rng(3).uniform(-days / 2, days / 2, count)) + VISIT
    turn = 2 * np.pi * 14.7 * mjd
    orbit = np.stack([np.cos(turn), np.zeros(count), np.sin(turn)], axis=1) * 7000 / 149597870.7
    return Viewpoints(dynamical_time(mjd), np.array([earth(m) for m in mjd]) + orbit)


VIEWS = views()
VISITED = Visit(FIELD, VIEWS, np.linspace(1, 2, 40))


def bodies(planets: Planets) -> np.ndarray:
    """Return the five numbers of planets, from their places and speeds in space."""
    days = VISITED.mjd - float(dynamical_time(planets.mjd))
    away = planets.position + days * planets.velocity - np.linspace(1, 2, 40) @ VIEWS.place / 60
    ra, dec = np.radians([RA, DEC])
    axes = np.array(
        [
            [-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)],
            [np.sin(ra), -np.cos(ra), 0],
            [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)],
        ]
    )
    north, west, deep = (away @ axes.T).T
    up, left, _ = (planets.velocity @ axes.T).T
    angles = np.stack([north, west, up, left], axis=1) / deep[:, None] * ARCSECONDS
    return np.column_stack([angles, 1 / deep])


def drawn(population: str, count: int, nearest: float = 80) -> Planets:
    """Return random planets of the test bench. It has its own code for the motion."""
    return draw(
        population,
        count,
        seed=1,
        ra=RA,
        dec=DEC,
        size=500,
        mjd=VISIT,
        distances=(nearest, 500),
        together=1,
    )


@pytest.mark.parametrize("nearest", [30, 80])
def test_paths_agree_with_the_test_bench(nearest: float):
    planets = drawn("any-orbit", 50, nearest)
    utc = VISIT + (VIEWS.mjd - dynamical_time(VISIT))
    seen = [planets.seen_from(VIEWS.place[k], mjd) for k, mjd in enumerate(utc.tolist())]
    truth = [FIELD.offsets(*one) for one in seen]

    paths = VISITED.paths(bodies(planets))

    # The change of the distance during the visit is left out. At the border it moves the place.
    assert np.abs(paths - np.transpose(truth, (2, 0, 1))).max() < 0.3


def test_places_are_seen_from_the_centre_of_the_earth():
    planets = drawn("near-circular", 20)
    utc = VISIT + VISITED.mjd - float(dynamical_time(VISIT))

    places = VISITED.from_earth(bodies(planets))

    truth = np.stack(FIELD.offsets(*planets.seen_from(earth(utc), utc)), axis=1)
    np.testing.assert_allclose(places, truth, atol=0.02)


def test_changes_of_a_path_agree_with_small_steps():
    start = bodies(drawn("any-orbit", 4))
    paths, ways = VISITED.paths_and_ways(start)
    np.testing.assert_array_equal(paths, VISITED.paths(start))

    for k, step in enumerate((1e-2, 1e-2, 1e-3, 1e-3, 1e-7)):
        more, less = start.copy(), start.copy()
        more[:, k] += step
        less[:, k] -= step
        slope = (VISITED.paths(more) - VISITED.paths(less)) / (2 * step)
        np.testing.assert_allclose(ways[..., k], slope, rtol=1e-3, atol=1e-4)


def test_the_metric_is_the_mean_square_of_the_distance_of_two_paths():
    start = np.array([0, 0, 0.5, -0.3, 1 / 100])
    step = np.array([1.5, -2, 0.2, 0.1, 2e-5])
    first, second = VISITED.paths(np.array([start, start + step]))

    distance = np.linspace(1, 2, 40) @ np.sum((first - second) ** 2, axis=1) / 60

    assert step @ VISITED.metric @ step == pytest.approx(distance, rel=0.01)


def test_no_bound_body_is_faster():
    planets = drawn("any-orbit", 3000)
    five = bodies(planets)

    share = np.hypot(five[:, 2], five[:, 3]) / VISITED.fastest(five[:, 4])

    assert 0.97 < share.max() < 1.01  # the place in the field changes the distance from the Sun


def test_the_grid_has_an_orbit_close_to_every_body():
    five = bodies(drawn("any-orbit", 300))
    orbits = VISITED.orbits(STEP, 80, 500)

    # The search tries all places, so only motion and distance count.
    metric = VISITED.metric
    rest = metric[2:, 2:] - metric[2:, :2] @ np.linalg.solve(metric[:2, :2], metric[:2, 2:])
    steps = five[:, None, 2:] - orbits[None, :, 2:]
    away = np.sqrt(np.einsum("boi,ij,boj->bo", steps, rest, steps).min(axis=1))

    assert away.max() < STEP * np.sqrt(3) / 2 * 1.1
    assert np.median(away) < STEP / 2 * 1.1
    np.testing.assert_array_equal(orbits[:, :2], 0)
    assert np.all(np.hypot(*orbits[:, 2:4].T) <= VISITED.fastest(orbits[:, 4]) * (1 + 1e-9))
    assert np.all((orbits[:, 4] >= 1 / 500) & (orbits[:, 4] <= 1 / 80))


def test_the_grid_grows_with_the_range_of_distances():
    far, near = VISITED.orbits(STEP, 80, 500), VISITED.orbits(STEP, 30, 500)
    assert 10 * len(far) < len(near)
    assert len(VISITED.orbits(STEP / 2, 80, 500)) > 3 * len(far)


def test_images_of_one_moment_need_few_orbits():
    moment = Visit(FIELD, Viewpoints(VIEWS.mjd[[0, 0]], VIEWS.place[[0, 0]]), np.ones(2))
    assert 0 < len(moment.orbits(STEP, 80, 500)) < 30
