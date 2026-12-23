"""Synthetic planets: where they are, how bright they are, and how they look in an image.

This is the truth that a search engine is tested against. It shares no code with any engine, so a
mistake cannot hide by being made on both sides.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates

from faintpath.exposure import STAR_SHAPE_SAMPLING, Exposure

AU = 149_597_870.7
"""Astronomical unit in km."""
SUN_GRAVITY = 2.9591220828559e-4
"""Gravitational constant times the mass of the Sun, AU³/day²."""
ARCSECOND = np.pi / 180 / 3600
PIXEL = 6.15
"""Nominal size of a detector pixel in arcseconds."""

SUN_V = 4.81
SUN = {1: 4.51, 2: 4.60, 3: 5.00}
"""Absolute magnitude of the Sun (AB) in V and in detectors 1 to 3."""

POPULATIONS = ("any-orbit", "near-circular")

REACH = 4
"""Pixels around a planet that can receive its light."""


@dataclass(frozen=True)
class Planets:
    """Synthetic planets on straight paths through space.

    Over one visit, the Sun bends the path of a planet beyond 80 AU by less than 0.2 arcseconds.
    """

    mjd: float
    """Moment at which the positions are given."""
    magnitude: NDArray[np.float64]
    """Visual magnitude. The planets reflect all colours equally."""
    position: NDArray[np.float64]
    """Barycentric positions in AU, one row for each planet."""
    velocity: NDArray[np.float64]
    """Barycentric velocities in AU per day."""

    def __len__(self) -> int:
        """Return the number of planets."""
        return len(self.magnitude)

    def __getitem__(self, chosen: slice) -> "Planets":
        """Return some of the planets."""
        return Planets(
            self.mjd, self.magnitude[chosen], self.position[chosen], self.velocity[chosen]
        )

    def seen_from(
        self, observer: NDArray[np.float64], mjd: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return right ascension and declination in degrees at a moment."""
        x, y, z = (self.position + self.velocity * (mjd - self.mjd) - observer).T
        return np.degrees(np.arctan2(y, x)) % 360, np.degrees(np.arctan2(z, np.hypot(x, y)))


def earth(mjd: float) -> NDArray[np.float64]:
    """Return the barycentric position of the centre of the Earth in AU."""
    place = get_body_barycentric("earth", Time(mjd, format="mjd", scale="utc"))
    return place.xyz.to_value("au")


def draw(
    population: str,
    count: int,
    seed: int,
    *,
    ra: float,
    dec: float,
    size: float,
    mjd: float,
    magnitudes: tuple[float, float] = (15.0, 21.5),
    distances: tuple[float, float] = (80.0, 500.0),
    together: int = 5,
) -> Planets:
    """Draw synthetic planets in a square field.

    Parameters
    ----------
    population
        ``any-orbit``: every direction and every speed that keeps the planet in the Solar System,
        as in the Dark Energy Survey. ``near-circular``: the speed of a circular orbit, in a
        direction within 30° of the ecliptic.
    count
        Number of planets.
    ra, dec, size
        Centre in degrees and side length in arcseconds of the area for the planets.
    mjd
        Moment at which the planets are inside this area.
    magnitudes, distances
        Limits. Magnitudes are drawn evenly, distances (AU) evenly in parallax.
    together
        Planets that share an image. They stay at least 86 arcseconds apart.
    """
    rng = np.random.default_rng([seed, POPULATIONS.index(population)])
    offsets = np.concatenate([_apart(rng, together, size) for _ in range(-(-count // together))])
    distance = 1 / rng.uniform(1 / distances[1], 1 / distances[0], count)
    magnitude = rng.uniform(*magnitudes, count)

    a, d = np.radians([ra, dec])
    east = np.array([-np.sin(a), np.cos(a), 0])
    north = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
    centre = np.cross(east, north)
    toward = centre + (offsets[:count] * ARCSECOND) @ np.array([east, north])
    toward /= np.linalg.norm(toward, axis=1)[:, None]
    position = earth(mjd) + distance[:, None] * toward
    circular = np.sqrt(SUN_GRAVITY / np.linalg.norm(position, axis=1))

    if population == "any-orbit":
        velocity = rng.normal(size=(count, 3))
        velocity /= np.linalg.norm(velocity, axis=1)[:, None]
        velocity *= (np.sqrt(2) * circular * rng.random(count) ** (1 / 3))[:, None]
    else:
        tilt = np.radians(23.4393)
        forward = np.cross([0, -np.sin(tilt), np.cos(tilt)], centre)
        angle = np.arctan2(forward @ north, forward @ east)
        angle += np.radians(rng.uniform(-30, 30, count))
        velocity = np.stack([np.cos(angle), np.sin(angle)], axis=1) @ np.array([east, north])
        velocity *= circular[:, None]
    return Planets(mjd, magnitude, position, velocity)


def _apart(rng: np.random.Generator, count: int, size: float) -> NDArray[np.float64]:
    """Draw positions in a square that keep a distance from each other."""
    places: list[NDArray[np.float64]] = []
    while len(places) < count:
        place = rng.uniform(-size / 2, size / 2, 2)
        if all(np.hypot(*(place - other)) > 14 * PIXEL for other in places):
            places.append(place)
    return np.array(places)


def peak_brightness(magnitude: NDArray[np.float64], exposure: Exposure) -> NDArray[np.float64]:
    """Return the light of a planet as if it all fell into one pixel, in MJy/sr."""
    jansky = 3631 * 10 ** (-0.4 * (magnitude + SUN[exposure.detector] - SUN_V))
    return jansky * 1e-6 / (exposure.pixel_area * ARCSECOND**2)


def star_image(
    exposure: Exposure, row: float, column: float
) -> tuple[tuple[slice, slice], NDArray[np.float64]]:
    """Return the pixels that a star at a position lights up, and the share of light in each."""
    first = np.rint([row, column]).astype(int) - REACH
    steps = np.arange(2 * REACH + 1)
    middle = exposure.star_shape.shape[0] // 2
    away = [first[0] + steps - row, first[1] + steps - column]
    places = [middle + STAR_SHAPE_SAMPLING * a for a in np.meshgrid(*away, indexing="ij")]
    shares = map_coordinates(exposure.star_shape, places, order=3)
    # The samples of the shape are too coarse to add up to exactly 1 at every place.
    shares /= shares.sum()

    height, width = exposure.image.shape
    top, left = np.clip(-first, 0, len(steps))
    bottom, right = np.clip(np.array([height, width]) - first, 0, len(steps))
    pixels = (
        slice(max(first[0], 0), max(first[0] + bottom, 0)),
        slice(max(first[1], 0), max(first[1] + right, 0)),
    )
    return pixels, shares[top:bottom, left:right]


def plant(
    planets: Planets, exposures: Sequence[Exposure], observers: Sequence[NDArray[np.float64]]
) -> list[Exposure]:
    """Return copies of the images that also show the planets."""
    planted = []
    for exposure, observer in zip(exposures, observers, strict=True):
        image = exposure.image.copy()
        places = exposure.pixel(*planets.seen_from(observer, exposure.mjd))
        light = peak_brightness(planets.magnitude, exposure)
        for (row, column), amount in zip(places.tolist(), light.tolist(), strict=True):
            pixels, shares = star_image(exposure, row, column)
            image[pixels] += amount * shares
        planted.append(replace(exposure, image=image))
    return planted


def observer(exposure: Exposure) -> NDArray[np.float64]:
    """Return the barycentric position of the telescope in AU."""
    return earth(exposure.mjd) + exposure.spacecraft / AU
