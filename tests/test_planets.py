import numpy as np
import pytest

from faintpath.bench.planets import (
    AU,
    SUN_GRAVITY,
    Planets,
    draw,
    earth,
    observer,
    peak_brightness,
    plant,
    star_image,
)
from faintpath.exposure import Exposure


def planets_in_field(population: str, count: int, seed: int) -> Planets:
    return draw(population, count, seed, ra=40.0, dec=5.0, size=470.0, mjd=60000.0)


@pytest.mark.parametrize("population", ["any-orbit", "near-circular"])
def test_planets_start_inside_the_field(population: str):
    planets = planets_in_field(population, 500, seed=1)

    ra, dec = planets.seen_from(earth(60000.0), 60000.0)

    across = (ra - 40) * np.cos(np.radians(5)) * 3600
    assert np.abs(across).max() < 236
    assert np.abs(dec - 5).max() * 3600 < 236


def test_any_orbit_is_bound_and_goes_everywhere():
    planets = planets_in_field("any-orbit", 4000, seed=1)

    distance = np.linalg.norm(planets.position, axis=1)
    energy = (planets.velocity**2).sum(axis=1) / 2 - SUN_GRAVITY / distance
    direction = planets.velocity / np.linalg.norm(planets.velocity, axis=1)[:, None]
    assert energy.max() < 0
    assert np.abs(direction.mean(axis=0)).max() < 0.04
    assert 79 < distance.min() < distance.max() < 501


def test_near_circular_orbits_follow_the_ecliptic():
    planets = planets_in_field("near-circular", 500, seed=1)

    distance = np.linalg.norm(planets.position, axis=1)
    speed = np.linalg.norm(planets.velocity, axis=1)
    np.testing.assert_allclose(speed, np.sqrt(SUN_GRAVITY / distance), rtol=1e-9)
    # In the direction in which all planets go around the Sun.
    turning = np.cross(planets.position, planets.velocity)
    tilt = np.radians(23.4393)
    assert (turning @ [0, -np.sin(tilt), np.cos(tilt)]).min() > 0


def test_same_seed_gives_the_same_planets():
    first, again = (planets_in_field("any-orbit", 50, seed=3) for _ in range(2))
    other = planets_in_field("any-orbit", 50, seed=4)

    np.testing.assert_array_equal(first.position, again.position)
    assert not np.array_equal(first.position, other.position)


def test_planets_of_one_image_keep_apart():
    planets = planets_in_field("any-orbit", 100, seed=5)
    ra, dec = np.array(planets.seen_from(earth(60000.0), 60000.0)).reshape(2, -1, 5)

    for ras, decs in zip(ra, dec, strict=True):
        away = (
            np.hypot(
                np.subtract.outer(ras, ras) * np.cos(np.radians(5)), np.subtract.outer(decs, decs)
            )
            * 3600
        )
        assert away[~np.eye(5, dtype=bool)].min() > 85


def test_star_light_adds_up_wherever_the_star_is(photos: list[Exposure]):
    rng = np.random.default_rng(1)

    light = [star_image(photos[0], *rng.uniform(30, 90, 2))[1].sum() for _ in range(100)]

    np.testing.assert_allclose(light, 1, rtol=1e-9)


@pytest.mark.parametrize("row", [-0.4, 0.3, 149.8])
def test_star_at_the_edge_keeps_the_light_inside(photos: list[Exposure], row: float):
    pixels, shares = star_image(photos[0], row, 60.2)
    rows, everywhere = star_image(photos[0], row % 1 + 60, 60.2)

    assert photos[0].image[pixels].shape == shares.shape
    assert 0.2 < shares.sum() < 0.95
    first = pixels[0].start - round(np.floor(row)) + 60 - rows[0].start
    np.testing.assert_allclose(shares, everywhere[first : first + len(shares)], rtol=1e-6)


def test_star_outside_of_the_image_leaves_no_light(photos: list[Exposure]):
    for place in ((-50.0, 20.0), (20.0, 5000.0)):
        pixels, shares = star_image(photos[0], *place)
        assert photos[0].image[pixels].shape == shares.shape
        assert shares.size == 0


def test_planted_light_is_right(photos: list[Exposure]):
    exposure = photos[0]
    planet = planets_in_field("any-orbit", 5, seed=6)[:1]

    planted = plant(planet, [exposure], [observer(exposure)])[0]

    # An AB magnitude is defined by 3631 Jy. A grey planet has the colour of the Sun.
    jansky = 3631 * 10 ** (-0.4 * (planet.magnitude[0] + 4.51 - 4.81))
    steradian = (6.15 * np.pi / 180 / 3600) ** 2
    added = (planted.image.astype(float) - exposure.image).sum() * 1e6 * steradian
    assert added == pytest.approx(jansky, rel=1e-4)
    assert peak_brightness(planet.magnitude, exposure)[0] == pytest.approx(jansky / 1e6 / steradian)
    np.testing.assert_array_equal(planted.flags, exposure.flags)


def test_the_spacecraft_moves_the_view(photos: list[Exposure]):
    away = (observer(photos[0]) - earth(photos[0].mjd)) * AU

    np.testing.assert_allclose(away, [7000, 0, 0], atol=0.1)
