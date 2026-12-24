"""The faint light that a bright star spreads far beyond the window of its star shape.

A pixel ten pixels away from a star gets only some millionths of its light. For a star of
magnitude 10 this is more than a planet we look for. The halo is not round: there is a spike on
one side, fixed to the camera, so on the sky it points elsewhere at every visit. NASA's shapes end
before the halo begins. `benchmarks/star_shapes.py` measures it with isolated bright stars.
"""

from importlib.resources import files
from typing import Self

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates

from faintpath.shapes import REACH as WINDOW_REACH

REACH = 15
"""Pixels on each side of a star that are measured."""
SAMPLING = 2
"""Measured values for each pixel, in both directions."""


class Halo:
    """The halo of the stars in one detector."""

    def __init__(self, table: NDArray[np.floating]) -> None:
        """Take the share of the light in a pixel by its distance from the star."""
        self.table = table

    @classmethod
    def of(cls, detector: int) -> Self:
        """Return the measured halo of a detector."""
        with (files("faintpath") / "halo.npz").open("rb") as file, np.load(file) as stored:
            return cls(stored["halo"][list(stored["detector"]).index(detector)].astype(float))

    def light(
        self, place: NDArray[np.float64], shape: tuple[int, int]
    ) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
        """Return which pixels of an image get light from a star, and their shares of it.

        Parameters
        ----------
        place
            Row and column of the star in the image. It may be outside.
        shape
            Rows and columns of the image.
        """
        middle = np.rint(place).astype(int)
        first = np.maximum(middle - REACH, 0)
        end = np.maximum(np.minimum(middle + REACH + 1, shape), first)
        rows, columns = np.mgrid[first[0] : end[0], first[1] : end[1]].reshape(2, -1)
        outside = np.maximum(np.abs(rows - middle[0]), np.abs(columns - middle[1])) > WINDOW_REACH
        rows, columns = rows[outside], columns[outside]
        away = np.stack([rows - place[0], columns - place[1]])
        shares = map_coordinates(self.table, SAMPLING * (away + REACH), order=1)
        return rows, columns, shares
