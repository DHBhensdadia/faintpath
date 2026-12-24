"""Follow trial orbits through the images of a field, and find the places where light adds up."""

from dataclasses import dataclass

import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter

from faintpath.engine import Candidate
from faintpath.square import SquareField

type Images = NDArray[np.float64]

PIXEL = 6.15
"""Distance of two places on the grid of the field in arcseconds."""
ARCSECOND = np.pi / 180 / 3600
EDGE = 8
"""Places at the border of the field in which no candidate is reported."""
LOWEST_SIGNAL = 3.5
APART = 5
"""Two candidates are at least this many places apart."""


def spread(values: Images) -> float:
    """Return the standard deviation of normal noise, unharmed by a few extreme values."""
    values = values[np.isfinite(values)]
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def add_along(images: Images, path: NDArray[np.int_]) -> Images:
    """Add images that are shifted by whole pixels, given as (rows, columns) for each image."""
    side = images.shape[1]
    total = np.zeros(images.shape[1:])
    for k, (r, c) in enumerate(path.tolist()):
        if abs(r) < side and abs(c) < side:
            image = images[k, ...]
            to = np.s_[max(0, -r) : side - max(0, r), max(0, -c) : side - max(0, c)]
            total[to] += image[max(0, r) : side + min(0, r), max(0, c) : side + min(0, c)]
    return total


def signal_map(light: Images, weight: Images, path: NDArray[np.int_]) -> Images:
    """Return the signal of an object at every place, if it moves along a path, in σ."""
    total = add_along(weight, path)
    middle = slice(total.shape[0] // 2 - 20, total.shape[0] // 2 + 20)
    seen = total > 0.3 * np.median(total[middle, middle])
    signal = np.full(total.shape, np.nan)
    signal[seen] = add_along(light, path)[seen] / np.sqrt(total[seen])
    signal = (signal - np.median(signal[seen])) / spread(signal)
    return np.nan_to_num(signal, nan=-9)


@dataclass(frozen=True)
class TrialOrbits:
    """Circular orbits, seen from the moving Earth."""

    field: SquareField
    distances: tuple[float, ...] = tuple((1 / np.linspace(1 / 500, 1 / 80, 22)).tolist())
    tilts: tuple[float, ...] = (-20.0, 0.0, 20.0)
    """Angles between the motion on the sky and the direction of the ecliptic, in degrees."""

    def paths(self, mjd: NDArray[np.float64]) -> tuple[Images, NDArray[np.int_]]:
        """Return the distance of every orbit, and its path in whole pixels (rows, columns)."""
        a, d = np.radians([self.field.ra, self.field.dec])
        east = np.array([-np.sin(a), np.cos(a), 0])
        north = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
        tilt = np.radians(23.4393)
        forward = np.cross([0, -np.sin(tilt), np.cos(tilt)], np.cross(east, north))
        angle = np.arctan2(forward @ north, forward @ east)

        middle = mjd.mean()
        times = Time(np.append(mjd, middle), format="mjd")
        earth = get_body_barycentric("earth", times).xyz.to_value("au").T
        shift = earth[:-1] - earth[-1]
        found, paths = [], []
        for distance in self.distances:
            for turn in self.tilts:
                motion = 1_296_000 / distance**1.5 * (mjd - middle) / 365.25
                direction = angle + np.radians(turn)
                up = -(shift @ north) / distance / ARCSECOND + motion * np.sin(direction)
                left = -(shift @ east) / distance / ARCSECOND + motion * np.cos(direction)
                paths.append(np.rint(np.stack([up, -left], axis=1) / PIXEL).astype(int))
                found.append(distance)
        return np.array(found), np.array(paths)


def find_candidates(
    maps: Images, distances: Images, places: tuple[Images, Images], mjd: float
) -> list[Candidate]:
    """Return the places with the most signal, strongest first.

    Parameters
    ----------
    maps
        The signal at every place in σ, for each trial orbit.
    distances
        Distance of each trial orbit in AU.
    places
        Right ascension and declination of every place.
    mjd
        Moment for which the places are given.
    """
    ra, dec = places
    best = maps.max(axis=0)
    peaks = (best == maximum_filter(best, 2 * APART + 1)) & (best > LOWEST_SIGNAL)
    inside = np.zeros_like(peaks)
    inside[EDGE:-EDGE, EDGE:-EDGE] = True
    found = [
        Candidate(
            float(best[r, c]),
            mjd,
            float(ra[r, c]) % 360,
            float(dec[r, c]),
            float(distances[maps[:, r, c].argmax()]),
        )
        for r, c in np.argwhere(peaks & inside)
    ]
    return sorted(found, key=lambda c: -c.signal)
