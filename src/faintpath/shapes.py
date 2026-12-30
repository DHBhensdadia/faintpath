"""Which share of a star's light falls into each pixel around it.

We begin with the star shapes that NASA measured in many zones of each detector. Real stars are a
little sharper: the middle of NASA's shapes is up to 3.5 % too low, so that a faint object would
come out too bright, and stars seem to move by up to 0.3" inside a pixel. One correction for each
detector, learned from thousands of stars, removes both. The same stars also show that the
counted light depends on the place inside the pixel: in most detectors it is a few percent less near
the corners. `benchmarks/star_shapes.py` measures all this.
"""

from collections.abc import Iterable
from importlib.resources import files
from typing import Self

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import spline_filter1d

from faintpath.calibration import ShapeTable, star_shape_table
from faintpath.exposure import STAR_SHAPE_SAMPLING, Exposure

REACH = 3
"""Pixels on each side of a star. The shapes end 3.3 pixels away from it."""
WINDOW = np.arange(-REACH, REACH + 1)
EDGE = 5
"""Samples without light around a shape."""
TOGETHER = 2000
"""Places calculated in one go, to save memory."""
PHASES = 32
"""Steps inside a pixel for which the shares of one shape are stored. Between them, the error is less
than 0.1 % of the star's light."""
FOURTH = 3
"""Place of the fourth derivative in the list of weights, after the light and two derivatives."""
type Kinds = tuple[tuple[int, int, float], ...]
"""For each result: which weights along the rows and the columns, and a factor."""
SHARES: Kinds = ((0, 0, 1.0),)
CHANGES: Kinds = (
    *SHARES,
    (1, 0, 1.0),
    (0, 1, 1.0),
    (2, 0, 1 / 2),
    (0, 2, 1 / 2),
    (1, 1, 1.0),
    (0, FOURTH, 1 / 24),
)
EQUAL = np.zeros(7)
"""A pixel that is equally sensitive everywhere."""


class OneShape:
    """One star shape, prepared for many stars."""

    def __init__(self, table: NDArray[np.float32]) -> None:
        """Take the shares for stars at even steps inside a pixel, along its rows and columns."""
        self._table = table

    def shares(self, places: NDArray[np.float64]) -> NDArray[np.float32]:
        """Return the shares of the light in the 7 x 7 pixels around the pixel of each star."""
        steps = (places - np.rint(places) + 0.5) * PHASES
        first = np.minimum(steps.astype(np.intp), PHASES - 1)
        down, right = (steps - first).astype(np.float32).T[:, :, None, None]
        row, column = first.T
        left, other = (
            (1 - down) * self._table[row, side] + down * self._table[row + 1, side]
            for side in (column, column + 1)
        )
        return (1 - right) * left + right * other


class StarShapes:
    """The star shapes of one detector, for stars at any place."""

    def __init__(
        self,
        table: ShapeTable,
        correction: NDArray[np.floating],
        scale: float = 1.0,
        sensitivity: NDArray[np.floating] = EQUAL,
    ) -> None:
        """Prepare the shapes of all zones.

        Parameters
        ----------
        table
            The shapes measured by NASA.
        correction
            What has to be added, as the share of the light in a pixel by its distance from the
            star, with five values for each pixel.
        scale
            Share of the light inside the window. It joins our shapes to NASA's brightness scale.
        sensitivity
            How the counted light changes with the place of a star inside its pixel, as factors for
            `pixel_waves`.
        """
        self.rows, self.columns = table.rows, table.columns
        self.scale, self.sensitivity = scale, sensitivity
        shapes = table.shapes * STAR_SHAPE_SAMPLING**2 + correction
        wide = np.pad(shapes, ((0, 0), (0, 0), (EDGE, EDGE), (EDGE, EDGE)))
        self._splines = spline_filter1d(spline_filter1d(wide, axis=2), axis=3).astype(np.float32)

    @classmethod
    def of(cls, exposure: Exposure) -> Self:
        """Return the shapes for the detector of an image."""
        return cls(star_shape_table(exposure), *corrections()[exposure.detector])

    @classmethod
    def by_detector(cls, exposures: Iterable[Exposure]) -> dict[int, Self]:
        """Return the shapes for each detector of some images. They are read only once."""
        first: dict[int, Exposure] = {}
        for exposure in exposures:
            first.setdefault(exposure.detector, exposure)
        return {detector: cls.of(exposure) for detector, exposure in first.items()}

    def shares(self, places: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the shares of the light in the 7 x 7 pixels around the pixel of each star.

        Parameters
        ----------
        places
            Rows and columns on the detector, counted from 0, one pair for each star.
        """
        return self._in_parts(places, SHARES)[0]

    def at(self, place: NDArray[np.float64]) -> OneShape:
        """Return the shape at a place on the detector. In a small field it fits all stars."""
        steps = np.linspace(-0.5, 0.5, PHASES + 1) * (1 - 1e-9)  # the edges belong to this pixel
        inside = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1).reshape(-1, 2)
        size = PHASES + 1, PHASES + 1, len(WINDOW), len(WINDOW)
        return OneShape(self._light(inside, SHARES, place)[0].astype(np.float32).reshape(size))

    def changes(self, places: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the shares of the light, and how they change if the star moves or gets smeared.

        Returns
        -------
        changes
            Seven arrays like those of `shares`: the shares themselves, their change for a shift of
            one pixel down and one to the right, and their change for a smear that adds 1 to the
            variance of the light along the rows, along the columns, or to their covariance, in
            square pixels. For a small shift or smear, the change is this times its size. The last
            one makes a stronger smear along the columns exact. It belongs to the fourth moment of
            the smear: 3 times the variance squared, if it is a normal distribution.
        """
        return self._in_parts(places, CHANGES)

    def _in_parts(self, places: NDArray[np.float64], kinds: Kinds) -> NDArray[np.float64]:
        found = np.empty((len(kinds), len(places), len(WINDOW), len(WINDOW)))
        for start in range(0, len(places), TOGETHER):
            part = slice(start, start + TOGETHER)
            found[:, part] = self._light(places[part], kinds)
        return found

    def _light(
        self,
        places: NDArray[np.float64],
        kinds: Kinds,
        shape_at: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        # The pixels are a whole number of samples apart, so all of them have the same weights.
        rows, down = _samples(places[:, 0])
        columns, across = _samples(places[:, 1])
        rows, columns = rows[:, :, :, None, None], columns[:, None, None, :, :]
        zones = self._zones(places if shape_at is None else np.reshape(shape_at, (1, 2)))
        if shape_at is None:
            near = sum(
                self._splines[
                    row[:, None, None, None, None], column[:, None, None, None, None], rows, columns
                ]
                * part[:, None, None, None, None]
                for row, column, part in zones
            )
        else:
            one = sum(self._splines[row[0], column[0]] * part[0] for row, column, part in zones)
            near = one[rows, columns]
        needed = {i for i, _, _ in kinds}
        halves = {i: np.einsum("nrack,na->nrck", near, down[i]) for i in needed}
        found = np.array(
            [factor * np.einsum("nrck,nk->nrc", halves[i], across[j]) for i, j, factor in kinds]
        )
        counted = self.scale * (1 + pixel_waves(places) @ self.sensitivity)
        return found * (counted / found[0].sum(axis=(1, 2)))[:, None, None]

    def _zones(self, places: NDArray[np.float64]) -> list[tuple[NDArray, NDArray, NDArray]]:
        """Return the four zones around each place, and how much each of them counts."""
        below, down = _between(self.rows, places[:, 0])
        left, right = _between(self.columns, places[:, 1])
        return [
            (below + i, left + j, (high * wide).astype(np.float32))
            for i, high in enumerate((1 - down, down))
            for j, wide in enumerate((1 - right, right))
        ]


def pixel_waves(places: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return seven waves of the place inside a pixel. Each has the mean 0 over the whole pixel."""
    row, column = 2 * np.pi * (places - np.rint(places)).T
    single = np.cos(row), np.sin(row), np.cos(column), np.sin(column)
    return np.stack(
        [*single, np.cos(row) * np.cos(column), np.cos(2 * row), np.cos(2 * column)], axis=-1
    )


def corrections() -> dict[int, tuple[NDArray[np.float64], float, NDArray[np.float64]]]:
    """Return the correction, the scale, and the sensitivity inside a pixel for each detector."""
    with (files("faintpath") / "star_shapes.npz").open("rb") as file, np.load(file) as stored:
        names = "detector", "correction", "scale", "sensitivity"
        return {
            int(detector): (correction.astype(float), float(scale), sensitivity.astype(float))
            for detector, correction, scale, sensitivity in zip(
                *(stored[name] for name in names), strict=True
            )
        }


def _between(
    middles: NDArray[np.float64], places: NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Return the last zone before each place, and how far it is on the way to the next one."""
    before = np.clip(np.searchsorted(middles, places) - 1, 0, len(middles) - 2)
    way = (places - middles[before]) / (middles[before + 1] - middles[before])
    return before, np.clip(way, 0, 1)


def _samples(places: NDArray[np.float64]) -> tuple[NDArray[np.intp], NDArray[np.float32]]:
    """Return the six samples around each pixel of the window, and their weights.

    There are four sets of weights: for the light, and for its first, second and fourth derivative
    by the place of the star. Only the last one needs the outer samples. It is the difference of
    second derivatives, because a cubic curve has no fourth one.
    """
    centre = STAR_SHAPE_SAMPLING * REACH + 1 + EDGE  # the star itself
    exact = centre + STAR_SHAPE_SAMPLING * (np.rint(places) - places)
    first = np.floor(exact).astype(np.intp)
    t = exact - first
    u = 1 - t
    light = u**3, 3 * t**3 - 6 * t**2 + 4, 3 * u**3 - 6 * u**2 + 4, t**3
    slope = -(u**2), 3 * t**2 - 4 * t, 4 * u - 3 * u**2, t**2
    bend = u, 3 * t - 2, 3 * u - 2, t
    second = np.stack(bend, axis=-1) * STAR_SHAPE_SAMPLING**2
    left, middle, right = (np.pad(second, ((0, 0), side)) for side in ((0, 2), (1, 1), (2, 0)))
    weights = [
        np.pad(np.stack(light, axis=-1) / 6, ((0, 0), (1, 1))),
        np.pad(np.stack(slope, axis=-1) / 2 * -STAR_SHAPE_SAMPLING, ((0, 0), (1, 1))),
        middle,
        (left - 2 * middle + right) * STAR_SHAPE_SAMPLING**2,
    ]
    samples = first[:, None, None] + STAR_SHAPE_SAMPLING * WINDOW[:, None] + np.arange(-2, 4)
    return samples, np.array(weights, np.float32)
