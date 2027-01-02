"""The orbits that fit a candidate: the true one is among them, and they are followed exactly."""

import numpy as np
import pytest
from conftest import DEC, RA
from test_orbit_search import BODY, DETECTORS, EMPTY, FIELD, STEP, VIEWS, WEIGHT, add, light
from test_tracks import bodies, drawn

from faintpath.engine import Candidate
from faintpath.motion import GRAVITY, LIGHT, Orbits, Viewpoints, directions, earth
from faintpath.orbit_search import Ground, limit, together
from faintpath.possible import LOOSE, Possible, escape, followed, numbers
from faintpath.tracks import Visit

LATER = Viewpoints(VIEWS.mjd + 180, np.array([earth(mjd + 180) for mjd in VIEWS.mjd]))
"""Half a year later."""


def prepared(images: np.ndarray) -> Ground:
    """Return the maps as the search uses them."""
    shown, whole, moments, _ = together(limit(light(images), WEIGHT, 4), WEIGHT, VIEWS, DETECTORS)
    return Ground(shown, whole, Visit(FIELD, moments, whole.sum(axis=(1, 2))), STEP)


def candidate(ground: Ground, body: np.ndarray, signal: float = 9) -> Candidate:
    """Return what a search would report for a body."""
    north, west = ground.visit.from_earth(body[None])[0]
    ra, dec = FIELD.places(np.array(north), np.array(west))
    return Candidate(signal, 0, float(ra), float(dec), 1 / body[4], motion=(-body[3], body[2]))


GROUND = prepared(add(EMPTY, BODY, 1.8))
POSSIBLE = Possible.of(GROUND, candidate(GROUND, BODY), (80, 500), 4000)


def test_an_orbit_is_the_reverse_of_its_five_numbers():
    planets = drawn("any-orbit", 30)
    visit = GROUND.visit
    five = bodies(planets)

    for leaving in (0.0, 1e-3):
        again = visit.of(visit.real(five, np.full(30, leaving)))
        np.testing.assert_allclose(again, five, rtol=1e-5, atol=1e-5)


def test_the_true_path_is_followed_for_half_a_year():
    """`Orbits` agrees with JPL within 0.001 arcseconds, see `test_motion`."""
    random = np.random.default_rng(2)
    visit = GROUND.visit
    far = random.uniform(40, 300, 20)[:, None]
    place = earth(visit.mjd) + far * directions(*random.normal((RA, DEC), 0.03, (20, 2)).T)
    speed = random.normal(size=(20, 3))
    speed *= 0.7 * np.sqrt(2 * GRAVITY / far) / np.linalg.norm(speed, axis=1)[:, None]
    orbits = Orbits(visit.mjd, place, speed)
    leaving = orbits.at(visit.mjd - far / LIGHT)[1][:, 0] @ directions(RA, DEC)

    for views in (VIEWS, LATER):
        found = followed(visit, visit.of(orbits), leaving, FIELD, views)
        truth = np.stack(FIELD.offsets(*orbits.seen_from(views)), axis=-1)
        np.testing.assert_allclose(found, truth, atol=0.02)


def test_the_numbers_of_a_candidate_lead_back_to_the_body():
    np.testing.assert_allclose(numbers(GROUND.visit, candidate(GROUND, BODY))[0], BODY, atol=1e-3)


def test_the_true_orbit_is_among_the_possible_ones():
    away = GROUND.visit.paths(POSSIBLE.bodies) - GROUND.visit.paths(BODY[None])
    off = np.sqrt((away**2).sum(axis=-1).mean(axis=1))

    assert len(POSSIBLE) > 1000
    assert off.min() < 0.5
    assert POSSIBLE.share[off < 2].sum() > 0.9  # a third of a pixel, in arcseconds
    assert POSSIBLE.signal.min() ** 2 > POSSIBLE.signal.max() ** 2 - LOOSE
    assert POSSIBLE.share.sum() == pytest.approx(1)
    low, high = np.quantile(POSSIBLE.bodies[:, 4], [0, 1])
    assert low < BODY[4] < high


def test_half_a_year_later_the_body_is_at_one_of_the_possible_places():
    """Nobody knows how fast it comes nearer, so the places are a long strip."""
    for leaving in (-4e-4, 0.0, 4e-4):
        true = followed(GROUND.visit, BODY[None], np.array([leaving]), FIELD, LATER)[0]
        places = POSSIBLE.places(FIELD, LATER)
        off = np.sqrt(((places - true) ** 2).sum(axis=-1).mean(axis=1))
        assert off.min() < 12
    middle = places.mean(axis=1)
    assert np.ptp(middle, axis=0).max() > 300


def test_all_orbits_are_held_by_the_sun():
    orbits = GROUND.visit.real(POSSIBLE.bodies, POSSIBLE.leaving)
    energy = np.sum(orbits.speed**2, axis=1) / 2 - GRAVITY / np.linalg.norm(orbits.place, axis=1)
    assert np.all(energy < 1e-9)
    fastest = escape(GROUND.visit, POSSIBLE.bodies)
    assert np.all(np.abs(POSSIBLE.leaving) <= fastest)
    assert np.abs(POSSIBLE.leaving).max() > 0.9 * fastest.max()


def test_the_same_candidate_gives_the_same_orbits():
    again = Possible.of(GROUND, candidate(GROUND, BODY), (80, 500), 4000)
    np.testing.assert_array_equal(again.bodies, POSSIBLE.bodies)
