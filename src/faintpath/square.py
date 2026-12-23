"""A square area of the sky."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SquareField:
    """A square area of the sky. North is up."""

    ra: float
    """Centre in degrees."""
    dec: float
    size: float
    """Side length in arcseconds. A field of size 0 is a point."""

    def grid(self, steps: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return right ascensions and declinations that fill the field evenly."""
        half = self.size / 2 / 3600 * np.linspace(-1, 1, steps)
        north, east = np.repeat(half, steps), np.tile(half, steps)
        if abs(self.dec) < 80:
            decs = self.dec + north
            return self.ra + east / np.cos(np.radians(decs)), decs
        # Meridians meet at the poles, so the steps to the east follow great circles there.
        up, side = np.radians(self.dec + north), np.radians(east)
        x, y, z = np.cos(up) * np.cos(side), np.sin(side), np.sin(up) * np.cos(side)
        return self.ra + np.degrees(np.arctan2(y, x)), np.degrees(np.arcsin(z))
