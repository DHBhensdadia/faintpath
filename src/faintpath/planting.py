"""Plant synthetic planets into real images.

They move on random orbits that are bound to the Sun, and they look like real stars: with the star
shapes that were corrected with real stars, and with the light of each image at its own wavelength.

The test bench has its own code for this. It uses other star shapes, straight paths and planets of
one colour, so that the two can judge each other.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from faintpath.calibration import exact_wavelengths
from faintpath.exposure import Exposure
from faintpath.light import TO_MICROJANSKY
from faintpath.motion import GRAVITY, Orbits, Viewpoints, directions
from faintpath.shapes import REACH, StarShapes
from faintpath.square import SquareField

type Table = NDArray[np.float64]

APART = 70.0
"""Planets in the same images stay this far away from each other, in arcseconds. Then none of them
changes the light around another one."""


def random_orbits(
    field: SquareField,
    views: Viewpoints,
    weights: NDArray,
    count: int,
    distances: tuple[float, float],
    rng: np.random.Generator,
) -> Orbits:
    """Return bodies that are somewhere in a field in the middle of a visit.

    Every direction of the motion is equally likely, and every speed up to the one that would let
    the body escape from the Sun, as in the Dark Energy Survey.

    Parameters
    ----------
    field
        The area in which they are.
    views
        Moments and places of the images.
    weights
        How much each image counts. This decides what the middle of the visit is.
    count
        Number of bodies.
    distances
        Smallest and largest distance in AU. Their logarithm is spread evenly.
    rng
        Source of chance.
    """
    north, west = rng.uniform(-field.size / 2, field.size / 2, (2, count))
    distance = np.exp(rng.uniform(*np.log(distances), count))
    mjd, middle = views.middle(weights)
    place = middle + distance[:, None] * directions(*field.places(north, west))
    escape = np.sqrt(2 * GRAVITY / np.linalg.norm(place, axis=1))
    speed = rng.normal(size=(count, 3))
    speed *= (escape * rng.random(count) ** (1 / 3) / np.linalg.norm(speed, axis=1))[:, None]
    return Orbits(mjd, place, speed)


def in_copies(north: Table, west: Table, most: int) -> list[NDArray[np.intp]]:
    """Share planets among copies of the images, so that they never come close to each other.

    Parameters
    ----------
    north, west
        Their paths in arcseconds: a row for each planet and a column for each image.
    most
        Number of copies.

    Returns
    -------
    copies
        The numbers of the planets in each copy. From the first planet on that needs one copy too
        many, all are left out. So the others are still a fair sample.
    """
    copies: list[list[int]] = []
    for k in range(len(north)):
        for copy in copies:
            away = np.hypot(north[copy] - north[k], west[copy] - west[k])
            if away.min() > APART:
                copy.append(k)
                break
        else:
            if len(copies) == most:
                break
            copies.append([k])
    return [np.array(copy) for copy in copies]


@dataclass(frozen=True)
class Places:
    """Where some bodies are in one image, and which wavelength it shows there."""

    pixels: Table
    """Row and column inside the piece, one pair for each body."""
    shown: NDArray[np.bool_]
    """Whether the body is inside the piece."""
    wavelength: Table
    band: Table

    @classmethod
    def of(cls, exposure: Exposure, ra: Table, dec: Table) -> "Places":
        """Find bodies at these positions."""
        numbers, inside = exposure.inside(ra, dec)
        pixels, waves = np.zeros((len(ra), 2)), np.full((len(ra), 2), np.nan)
        pixels[numbers] = inside
        shown = np.isin(np.arange(len(ra)), numbers)
        rows, columns = np.rint(inside).astype(int).T
        waves[numbers] = exact_wavelengths(exposure)[rows, columns]
        return cls(pixels, shown, *waves.T)


def plant(
    exposures: Sequence[Exposure], places: Sequence[Places], light: Sequence[Table]
) -> list[Exposure]:
    """Return copies of the images that also show some points.

    Parameters
    ----------
    exposures
        Images, or pieces of them.
    places
        Where the points are, for each image.
    light
        Their light in µJy, for each image.
    """
    shapes: dict[int, StarShapes] = {}
    planted = []
    for exposure, own, amounts in zip(exposures, places, light, strict=True):
        numbers = np.flatnonzero(own.shown)
        if not len(numbers):
            planted.append(exposure)
            continue
        if exposure.detector not in shapes:
            shapes[exposure.detector] = StarShapes.of(exposure)
        pixels = own.pixels[numbers]
        corner = np.array([exposure.row, exposure.column])
        shares = shapes[exposure.detector].shares(pixels + corner)
        middles = np.rint(pixels).astype(int)
        units = exposure.pixel_areas()[tuple(middles.T)] * TO_MICROJANSKY
        image = np.pad(exposure.image, REACH)
        width = 2 * REACH + 1
        for (row, column), share, amount in zip(
            middles.tolist(), shares, amounts[numbers] / units, strict=True
        ):
            image[row : row + width, column : column + width] += amount * share
        planted.append(replace(exposure, image=image[REACH:-REACH, REACH:-REACH]))
    return planted
