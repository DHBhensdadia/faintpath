"""A square area of the sky."""

from dataclasses import dataclass

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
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

    def raster(self, step: float, side: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return right ascensions and declinations of a raster with one of its points in the middle.

        Rows go to the north and columns to the west, so that a picture with the first row at the
        bottom shows the sky as we see it.

        Parameters
        ----------
        step
            Distance between two points in arcseconds.
        side
            Points in a row. The one with the number side // 2 is in the middle of the field.
        """
        steps = step * (np.arange(side, dtype=float) - side // 2)
        return self.places(np.repeat(steps[:, None], side, 1), np.repeat(steps[None], side, 0))

    def coordinates(self, step: float, side: int) -> fits.Header:
        """Return the header that tells other programs where the points of such a raster are."""
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [self.ra, self.dec]
        wcs.wcs.cdelt = [-step / 3600, step / 3600]
        wcs.wcs.crpix = [side // 2 + 1, side // 2 + 1]
        return wcs.to_header()

    def places(
        self, north: NDArray[np.float64], west: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return right ascensions and declinations. The reverse of `offsets`."""
        up, side, dec = np.radians(north / 3600), np.radians(west / 3600), np.radians(self.dec)
        forward = np.cos(dec) - up * np.sin(dec)
        high = np.sin(dec) + up * np.cos(dec)
        ra = self.ra - np.degrees(np.arctan2(side, forward))
        return ra % 360, np.degrees(np.arctan2(high, np.hypot(side, forward)))

    def offsets(
        self, ra: NDArray[np.float64], dec: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return how far places are to the north and to the west of the middle, in arcseconds.

        On the other side of the sky there is no such distance, and the result is NaN.
        """
        turn, high, low = np.radians(self.ra - ra), np.radians(dec), np.radians(self.dec)
        forward = np.sin(low) * np.sin(high) + np.cos(low) * np.cos(high) * np.cos(turn)
        forward = np.where(forward > 0, forward, np.nan)
        north = np.cos(low) * np.sin(high) - np.sin(low) * np.cos(high) * np.cos(turn)
        west = np.cos(high) * np.sin(turn)
        return np.degrees(north / forward) * 3600, np.degrees(west / forward) * 3600
