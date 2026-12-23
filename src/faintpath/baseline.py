"""The first and simplest engine. Every later engine has to do better.

1. All images are placed on one grid with north up.
2. The fixed sky is predicted from other visits, which saw the same colours at nearly the same
   place on the detector, and subtracted.
3. The rest is added along the paths of 66 circular orbits between 80 and 500 AU.

Known weak points: one noise level for the whole field, no use of NASA's flags, a round star shape,
few orbits.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, maximum_filter

from faintpath.engine import Candidate
from faintpath.exposure import Exposure
from faintpath.square import SquareField

type Images = NDArray[np.float64]

PIXEL = 6.15
ARCSECOND = np.pi / 180 / 3600
EDGE = 8
"""Pixels at the border of the field in which no candidate is reported."""
LOWEST_SIGNAL = 3.5
APART = 5
"""Two candidates are at least this many pixels apart."""
SMOOTHING = 0.75
STAR_ERROR = 0.12
"""Share of a star's light by which the predicted sky is typically wrong."""


def spread(values: Images) -> float:
    """Return the standard deviation of normal noise, unharmed by a few extreme values."""
    values = values[np.isfinite(values)]
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


@dataclass(frozen=True)
class _Resampling:
    """Where the points of the grid fall on a detector."""

    rows: slice
    columns: slice
    row: NDArray[np.intp]
    column: NDArray[np.intp]
    down: Images
    right: Images

    @classmethod
    def onto(cls, exposure: Exposure, ra: Images, dec: Images) -> "_Resampling":
        place = exposure.pixel(ra, dec)
        first = np.floor(place).astype(int)
        rest = place - first
        low, high = first.min((0, 1)), first.max((0, 1)) + 2
        width = exposure.image.shape[1]
        return cls(
            slice(int(low[0]), int(high[0])),
            slice(max(0, int(low[1]) - 148), min(width, int(high[1]) + 148)),
            first[..., 0] - low[0],
            first[..., 1] - max(0, int(low[1]) - 148),
            rest[..., 0],
            rest[..., 1],
        )

    def __call__(self, image: NDArray[np.float32]) -> Images:
        piece = image[self.rows, self.columns].astype(float)
        piece -= np.nanmedian(piece, axis=1, keepdims=True)
        r, c, d, e = self.row, self.column, self.down, self.right
        upper = piece[r, c] * (1 - e) + piece[r, c + 1] * e
        lower = piece[r + 1, c] * (1 - e) + piece[r + 1, c + 1] * e
        return upper * (1 - d) + lower * d


def predicted_sky(
    detector: NDArray[np.int_],
    row: Images,
    others: Images,
    other_detector: NDArray[np.int_],
    other_row: Images,
) -> Images:
    """Predict every image from the three most similar images of other visits."""
    complete = np.isfinite(others).mean(axis=(1, 2)) > 0.8
    predictions = []
    for this_detector, this_row in zip(detector, row, strict=True):
        useful = np.flatnonzero(complete & (other_detector == this_detector))
        nearest = useful[np.argsort(np.abs(other_row[useful] - this_row), kind="stable")[:3]]
        predictions.append(np.nan_to_num(np.nanmedian(others[nearest], axis=0)))
    return np.array(predictions)


def subtract_sky(images: Images, sky: Images) -> tuple[Images, Images]:
    """Subtract the predicted sky.

    Returns
    -------
    light, weight
        The remaining light multiplied by its weight, and the weight, both smoothed.
    """
    light, weight = np.zeros_like(images), np.zeros_like(images)
    for k, (image, model) in enumerate(zip(images, sky, strict=True)):
        good = np.isfinite(image)
        bright = good & (model > np.percentile(model, 90))
        scale = np.sum(image[bright] * model[bright]) / np.sum(model[bright] ** 2)
        rest = image - scale * model
        rest -= np.median(rest[good])
        noise = spread(rest) ** 2 + (STAR_ERROR * gaussian_filter(np.abs(model), 0.7)) ** 2
        usable = good & (np.abs(np.where(good, rest, 0)) <= 8 * np.sqrt(noise))
        light[k] = gaussian_filter(np.where(usable, rest, 0) * usable / noise, SMOOTHING)
        weight[k] = gaussian_filter(usable / noise, SMOOTHING)
    return light, weight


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


class BaselineSearch:
    """The baseline engine, prepared for one field."""

    def __init__(
        self, field: SquareField, searched: Sequence[Exposure], others: Sequence[Exposure]
    ) -> None:
        """Place the images of other visits on the grid and predict the fixed sky."""
        self.field = field
        side = round(field.size / PIXEL)
        steps = (np.arange(side) - side // 2) * PIXEL / 3600
        dec, ra = np.meshgrid(field.dec + steps, steps, indexing="ij")
        ra = field.ra - ra / np.cos(np.radians(field.dec))
        self.ra, self.dec = ra, dec

        def resampling(exposure: Exposure) -> _Resampling:
            return _Resampling.onto(exposure, ra, dec)

        def middle_row(exposure: Exposure) -> float:
            return float(exposure.pixel(field.ra, field.dec)[0]) + exposure.row  # ty: ignore[invalid-argument-type]

        self._places = {e.name: resampling(e) for e in searched}
        self._sky = dict(
            zip(
                (e.name for e in searched),
                predicted_sky(
                    np.array([e.detector for e in searched]),
                    np.array([middle_row(e) for e in searched]),
                    np.array([resampling(e)(e.image) for e in others]),
                    np.array([e.detector for e in others]),
                    np.array([middle_row(e) for e in others]),
                ),
                strict=True,
            )
        )

    def __call__(self, searched: Sequence[Exposure]) -> list[Candidate]:
        """Search the images."""
        images = np.array([self._places[e.name](e.image) for e in searched])
        light, weight = subtract_sky(images, np.array([self._sky[e.name] for e in searched]))
        mjd = np.array([e.mjd for e in searched])
        distances, paths = TrialOrbits(self.field).paths(mjd)
        maps = np.array([signal_map(light, weight, path) for path in paths])
        return self._candidates(maps, distances, float(mjd.mean()))

    def _candidates(self, maps: Images, distances: Images, mjd: float) -> list[Candidate]:
        best = maps.max(axis=0)
        peaks = (best == maximum_filter(best, 2 * APART + 1)) & (best > LOWEST_SIGNAL)
        inside = np.zeros_like(peaks)
        inside[EDGE:-EDGE, EDGE:-EDGE] = True
        found = [
            Candidate(
                float(best[r, c]),
                mjd,
                float(self.ra[r, c]) % 360,
                float(self.dec[r, c]),
                float(distances[maps[:, r, c].argmax()]),
            )
            for r, c in np.argwhere(peaks & inside)
        ]
        return sorted(found, key=lambda c: -c.signal)


@dataclass(frozen=True)
class Baseline:
    """The baseline engine."""

    name: str = "baseline"

    def prepare(
        self, field: SquareField, searched: Sequence[Exposure], others: Sequence[Exposure]
    ) -> BaselineSearch:
        """Study a field."""
        return BaselineSearch(field, searched, others)
