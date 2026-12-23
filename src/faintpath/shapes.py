"""Which share of a star's light falls into each pixel around it.

We begin with the star shapes that NASA measured in many zones of each detector. Real stars are a
little sharper: the middle of NASA's shapes is up to 3.5 % too low, so that a faint object would
come out too bright, and stars seem to move by up to 0.3" inside a pixel. One correction for each
detector, learned from thousands of stars, removes both. The same stars also show that the
counted light depends on the place inside the pixel: in most detectors it is a few percent less near
the corners. `benchmarks/star_shapes.py` measures all this.
"""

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
EQUAL = np.zeros(7)
"""A pixel that is equally sensitive everywhere."""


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
        self._splines = spline_filter1d(spline_filter1d(wide, axis=2), axis=3)

    @classmethod
    def of(cls, exposure: Exposure) -> Self:
        """Return the shapes for the detector of an image."""
        return cls(star_shape_table(exposure), *corrections()[exposure.detector])

    def shares(self, places: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the shares of the light in the 7 x 7 pixels around the pixel of each star.

        Parameters
        ----------
        places
            Rows and columns on the detector, counted from 0, one pair for each star.
        """
        parts = [
            self._shares(places[start : start + TOGETHER])
            for start in range(0, len(places), TOGETHER)
        ]
        return np.concatenate([np.empty((0, len(WINDOW), len(WINDOW))), *parts])

    def _shares(self, places: NDArray[np.float64]) -> NDArray[np.float64]:
        below, part_down = _zones(self.rows, places[:, 0])
        left, part_right = _zones(self.columns, places[:, 1])
        # The pixels are a whole number of samples apart, so all of them have the same weights.
        rows, down = _samples(places[:, 0])
        columns, across = _samples(places[:, 1])
        found = np.zeros((len(places), len(WINDOW), len(WINDOW)))
        for i, high in enumerate((1 - part_down, part_down)):
            for j, wide in enumerate((1 - part_right, part_right)):
                near = self._splines[
                    (below + i)[:, None, None, None, None],
                    (left + j)[:, None, None, None, None],
                    rows[:, :, :, None, None],
                    columns[:, None, None, :, :],
                ]
                found += np.einsum("nrack,na,nk,n->nrc", near, down, across, high * wide)
        counted = self.scale * (1 + pixel_waves(places) @ self.sensitivity)
        return found * (counted / found.sum(axis=(1, 2)))[:, None, None]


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


def _zones(
    middles: NDArray[np.float64], places: NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Return the last zone before each place, and how far it is on the way to the next one."""
    before = np.clip(np.searchsorted(middles, places) - 1, 0, len(middles) - 2)
    way = (places - middles[before]) / (middles[before + 1] - middles[before])
    return before, np.clip(way, 0, 1)


def _samples(places: NDArray[np.float64]) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Return the four samples around each pixel of the window, and their weights."""
    middle = STAR_SHAPE_SAMPLING * REACH + 1 + EDGE  # the star itself
    exact = middle + STAR_SHAPE_SAMPLING * (np.rint(places) - places)
    first = np.floor(exact).astype(np.intp)
    t = exact - first
    weights = np.stack(
        [(1 - t) ** 3, 3 * t**3 - 6 * t**2 + 4, 3 * (1 - t) ** 3 - 6 * (1 - t) ** 2 + 4, t**3]
    )
    samples = first[:, None, None] + STAR_SHAPE_SAMPLING * WINDOW[:, None] + np.arange(-1, 3)
    return samples, weights.T / 6
