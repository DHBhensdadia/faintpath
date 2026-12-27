import json
from pathlib import Path

import numpy as np
import pytest
from conftest import photo
from scipy.integrate import solve_ivp

from faintpath import motion
from faintpath.motion import (
    AU,
    GRAVITY,
    LIGHT,
    Orbits,
    Viewpoints,
    dynamical_time,
    earth,
    sky,
    sun,
)
from faintpath.worlds import World

JPL = Path(__file__).parent / "jpl"
ARCSECOND = 1 / 3600


def some_orbits(count: int, near: float, far: float, speeds: tuple[float, float]) -> Orbits:
    """Return bodies with any direction. A speed of 1 is just enough to leave for ever."""
    rng = np.random.default_rng(5)
    place, speed = rng.normal(size=(2, count, 3))
    distance = rng.uniform(near, far, (count, 1))
    place *= distance / np.linalg.norm(place, axis=1, keepdims=True)
    speed *= rng.uniform(*speeds, (count, 1)) / np.linalg.norm(speed, axis=1, keepdims=True)
    return Orbits(61000.0, place, speed * np.sqrt(2 * GRAVITY / distance))


def test_time_of_the_planets_is_69_seconds_ahead():
    ahead = (dynamical_time([61000.0])[0] - 61000) * 86400
    assert ahead == pytest.approx(69.184, abs=0.002)


def test_the_centre_lies_between_sun_and_planets():
    mjd = np.linspace(60700, 61100, 50)
    around = np.linalg.norm(earth(mjd) - sun(mjd), axis=1)
    assert around.min() == pytest.approx(0.9833, abs=2e-4)
    assert around.max() == pytest.approx(1.0167, abs=2e-4)
    assert np.linalg.norm(sun(mjd), axis=1).max() < 0.011


@pytest.mark.parametrize("speeds", [(0.1, 0.95), (1.0, 1.0), (1.05, 3.0)], ids=str)
def test_orbits_agree_with_a_numerical_integration(speeds: tuple[float, float]):
    orbits = some_orbits(12, 1, 60, speeds)
    days = np.array([-700.0, -1.0, 0.0, 30.0, 900.0])

    place, speed = orbits.at(orbits.mjd + days)

    def pull(_: float, state: np.ndarray) -> np.ndarray:
        return np.append(state[3:], -GRAVITY * state[:3] / np.linalg.norm(state[:3]) ** 3)

    for k, start in enumerate(np.hstack([orbits.place, orbits.speed])):
        for end in (0, -1):
            path = solve_ivp(pull, (0, days[end]), start, rtol=1e-12, atol=1e-14, method="DOP853")
            np.testing.assert_allclose(place[k, end], path.y[:3, -1], atol=1e-8)
            np.testing.assert_allclose(speed[k, end], path.y[3:, -1], atol=1e-10)
    np.testing.assert_allclose(place[:, 2], orbits.place, rtol=1e-14)


def test_narrow_and_fast_orbits_keep_their_energy():
    orbits = some_orbits(20000, 0.1, 50, (0.001, 5))
    place, speed = orbits.at(orbits.mjd + np.array([-9000.0, 2.0, 9000.0]))

    motion = np.sum(speed**2, -1) / 2
    energy = motion - GRAVITY / np.linalg.norm(place, axis=-1)
    before = np.sum(orbits.speed**2, -1) / 2 - GRAVITY / np.linalg.norm(orbits.place, axis=-1)
    # Close to the Sun, energy is the small difference of two large numbers.
    assert np.all(np.abs(energy - before[:, None]) < 1e-10 * np.maximum(motion, -before[:, None]))


def test_an_unsolved_orbit_is_an_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(motion, "ROUNDS", 1)
    with pytest.raises(ValueError, match="could not be solved"):
        some_orbits(5, 1, 2, (0.5, 0.9)).at([62000.0])


def test_a_body_is_seen_where_its_light_left():
    fast = Orbits(61000.0, np.array([[100.0, 0, 0]]), np.array([[0, 0.02, 0]]))
    here = Viewpoints(np.array([61000.0, 61010.0]), np.zeros((2, 3)))

    ra, _ = fast.seen_from(here)

    late = 100 / LIGHT
    expected = np.degrees([-0.02 * late / 100, 0.02 * (10 - late) / 100])
    np.testing.assert_allclose((ra[0] + 180) % 360 - 180, expected, atol=0.01 * ARCSECOND)


def test_directions_cover_the_whole_sky():
    ra, dec = sky(np.array([[1.0, 0, 0], [0, -2, 0], [0, 0, 5], [1, 1, np.sqrt(2)]]))
    assert ra.tolist() == pytest.approx([0, 270, 0, 45])
    assert dec.tolist() == pytest.approx([0, 0, 90, 45])


def test_viewpoints_are_at_the_spacecraft():
    views = Viewpoints.of([photo(60000.0, 1), photo(60001.0, 2)])
    offset = (views.place - earth(views.mjd)) * AU
    np.testing.assert_allclose(offset, [[7000, 0, 0]] * 2, atol=1e-3)
    assert views.mjd[1] - views.mjd[0] == pytest.approx(1)


def seen_by_jpl() -> tuple[Viewpoints, dict[str, np.ndarray]]:
    """Return three moments, and where JPL says that SPHEREx sees two worlds."""
    known = json.loads((JPL / "seen_from_spherex.json").read_text())
    mjd = dynamical_time(known["utc"])
    views = Viewpoints(mjd, earth(mjd) + np.array(known["spacecraft_km"]) / AU)
    return views, {name: np.array(table).T for name, table in known["worlds"].items()}


def path_from_jpl(name: str) -> World:
    table = (JPL / f"{name.lower()}.txt").read_text().split("$$SOE\n")[1].split("$$EOE")[0]
    rows = [line.split(",") for line in table.splitlines()]
    values = np.array([[float(row[k]) for k in (0, 2, 3, 4, 5, 6, 7)] for row in rows])
    unknown = np.full((len(values), 2), np.nan)
    return World(name, values[:, 0] - 2400000.5, values[:, 1:4], values[:, 4:], unknown)


def test_a_trial_orbit_follows_eris():
    views, truth = seen_by_jpl()
    path = path_from_jpl("Eris")
    start = path.mjd[0]
    turn = sun(start + 0.5) - sun(start - 0.5)
    orbit = Orbits(start, path.place[:1] + sun(start), path.speed[:1] + turn)

    ra, dec = orbit.seen_from(views)

    np.testing.assert_allclose(ra[0], truth["Eris"][0], atol=0.001 * ARCSECOND)
    np.testing.assert_allclose(dec[0], truth["Eris"][1], atol=0.001 * ARCSECOND)
