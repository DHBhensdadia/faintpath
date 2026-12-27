import numpy as np
import pytest

from faintpath.motion import GRAVITY, Orbits, Viewpoints, directions, dynamical_time, earth
from faintpath.reach import farthest_move, holds_from, safe_area
from faintpath.square import SquareField

VISIT = np.linspace(61030, 61052, 40)
PLACES = [(27.35, -0.157), (200.0, 60.0), (300.0, -75.0)]


@pytest.mark.parametrize(("ra", "dec"), PLACES)
def test_synthetic_planets_stay_inside_the_promised_area(ra: float, dec: float):
    """1,000 planets on random bound orbits, that are in the safe area in the middle of the visit."""
    rng = np.random.default_rng(5)
    field, edge, distance = SquareField(ra, dec, 900), 50.0, 120.0
    side = safe_area(field, VISIT, distance, edge)
    assert side > 50
    count = 1000
    moments = dynamical_time(VISIT)
    middle = (moments[0] + moments[-1]) / 2
    north, west = rng.uniform(-side / 2, side / 2, (2, count))
    towards = directions(*field.places(north, west))
    place = earth(middle) + towards * distance * (1 + rng.exponential(0.3, count))[:, None]
    escape = np.sqrt(2 * GRAVITY / np.linalg.norm(place, axis=1))[:, None]
    way = rng.normal(size=(count, 3))
    speed = way / np.linalg.norm(way, axis=1)[:, None] * escape * rng.uniform(0, 1, (count, 1))
    planets = Orbits(middle, place, speed)

    ra_seen, dec_seen = planets.seen_from(Viewpoints(moments, earth(moments)))

    away = np.abs(field.offsets(ra_seen, dec_seen)).max(axis=(0, 2))
    assert np.all(away <= field.size / 2 - edge + 0.5)
    assert away.max() > field.size / 2 - edge - 100, "the promise is not too careful"


def test_nearer_bodies_and_longer_visits_move_farther():
    ra, dec = PLACES[0]
    moves = [farthest_move(ra, dec, VISIT, distance) for distance in (30, 100, 500)]
    assert moves[0] > 2.5 * moves[1] > 5 * moves[2] > 0
    assert farthest_move(ra, dec, VISIT[:10], 100) < 0.5 * moves[1]
    assert farthest_move(ra, dec, VISIT[:1], 100) == pytest.approx(0, abs=1e-6)


def test_the_distance_from_which_a_field_holds_everything():
    ra, dec = PLACES[1]
    nearest = holds_from(ra, dec, VISIT, 200.0)
    assert farthest_move(ra, dec, VISIT, nearest) == pytest.approx(200, abs=0.1)
    assert holds_from(ra, dec, VISIT, 400.0) < nearest
    assert safe_area(SquareField(ra, dec, 300), VISIT, 30, 50) == 0
