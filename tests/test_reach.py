import numpy as np
import pytest

from faintpath.motion import GRAVITY, Orbits, Viewpoints, directions, dynamical_time, earth
from faintpath.reach import farthest_move, holds_from
from faintpath.square import SquareField

VISIT = np.append(np.linspace(61030, 61052, 40), np.full(20, 61050.0))
"""More images at the end than at the beginning."""
PLACES = [(27.35, -0.157), (200.0, 60.0), (300.0, -75.0)]


@pytest.mark.parametrize(("ra", "dec"), PLACES)
def test_synthetic_planets_stay_inside_the_promised_area(ra: float, dec: float):
    """1,000 planets on random bound orbits, in the middle at the average time of the images."""
    rng = np.random.default_rng(5)
    field, room, count = SquareField(ra, dec, 0), 200.0, 1000
    distance = holds_from(ra, dec, VISIT, room)
    assert 30 < distance < 300
    moments = dynamical_time(VISIT)
    middle = moments.mean()
    towards = directions(np.full(count, ra), np.full(count, dec))
    place = earth(middle) + towards * distance * (1 + rng.exponential(0.3, count))[:, None]
    escape = np.sqrt(2 * GRAVITY / np.linalg.norm(place, axis=1))[:, None]
    way = rng.normal(size=(count, 3))
    speed = way / np.linalg.norm(way, axis=1)[:, None] * escape * rng.uniform(0, 1, (count, 1))
    planets = Orbits(middle, place, speed)

    ra_seen, dec_seen = planets.seen_from(Viewpoints(moments, earth(moments)))

    away = np.abs(field.offsets(ra_seen, dec_seen)).max(axis=(0, 2))
    assert np.all(away <= room + 0.5)
    assert away.max() > 0.8 * room, "the promise is not too careful"


def test_nearer_bodies_and_longer_visits_move_farther():
    ra, dec = PLACES[0]
    moves = [farthest_move(ra, dec, VISIT, distance) for distance in (30, 100, 500)]
    assert moves[0] > 2.5 * moves[1] > 5 * moves[2] > 0
    assert farthest_move(ra, dec, VISIT[:10], 100) < 0.5 * moves[1]
    even = farthest_move(ra, dec, VISIT[:40], 100)
    assert moves[1] > 1.2 * even, "it is counted from the average time"
    assert farthest_move(ra, dec, VISIT[:1], 100) == pytest.approx(0, abs=1e-6)


def test_the_distance_from_which_a_field_holds_everything():
    ra, dec = PLACES[1]
    nearest = holds_from(ra, dec, VISIT, 200.0)
    assert farthest_move(ra, dec, VISIT, nearest) == pytest.approx(200, abs=0.1)
    assert holds_from(ra, dec, VISIT, 400.0) < nearest
