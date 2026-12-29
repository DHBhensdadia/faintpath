"""The light around an object, spread out by wavelength as in a real spectrograph.

A spectrograph lets the light of a narrow slit through and spreads it out by wavelength. SPHEREx has
none, but each of its images shows the object at another wavelength. Put side by side, thin slices of
the images give the same picture: an ordinary star is an even line, and in the line of a brown dwarf
there are gaps where molecules take the light. Other stars in the slit are lines above and below.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray

from faintpath.calibration import exact_wavelengths
from faintpath.field import Piece
from faintpath.spectrum import centres, detector_at

REACH = 46.0
"""Arcseconds of the slit to the north and to the south."""
STEP = 3.075
"""Arcseconds between two rows. A pixel has 6.15."""
WIDE, HIGH = 5.0, 2.6
"""Pixels count by their distance from the middle of the slit and from the row: a bell curve with
these widths in arcseconds."""
FAR = 3.0
"""Pixels further away than this many widths do not count."""
PIXELS = 11
"""Around the object that are looked at, in each direction."""
FEWEST = 2
"""Pixels that are needed for a value."""
SKY = 35
"""Percentile of the pixels around the object that is the brightness of the sky."""


@dataclass(frozen=True)
class NearLight:
    """Pixels around an object from many images."""

    wavelength: NDArray[np.float64]
    """In µm."""
    detector: NDArray[np.intp]
    north: NDArray[np.float64]
    """Arcseconds from the object."""
    east: NDArray[np.float64]
    light: NDArray[np.float64]
    """Brightness above the sky in MJy/sr."""
    variance: NDArray[np.float64]

    @classmethod
    def of(cls, pieces: Sequence[Piece], ra: NDArray[np.float64], dec: NDArray[np.float64]) -> Self:
        """Take the pixels around an object, which is at one place in each image."""
        parts = [
            _around(piece, float(a), float(b))
            for piece, a, b in zip(pieces, ra.tolist(), dec.tolist(), strict=True)
        ]
        whole = np.concatenate([*parts, np.zeros((6, 0))], axis=1)
        return cls(whole[0], whole[1].astype(np.intp), *whole[2:])

    @classmethod
    def joined(cls, parts: Sequence[Self]) -> Self:
        """Put the pixels of several fields together."""
        names = "wavelength", "detector", "north", "east", "light", "variance"
        return cls(*(np.concatenate([getattr(part, name) for part in parts]) for name in names))

    def strip(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the slit in all channels, and its noise, in MJy/sr.

        Each row is a place, from south to north, and each column a channel. NaN where no pixel is.
        """
        rows = np.arange(-REACH, REACH + STEP / 2, STEP)
        middles, detectors = centres(), detector_at(centres())
        light, noise = np.full((2, len(rows), len(middles)), np.nan)
        nearest = np.abs(np.log(self.wavelength[:, None] / middles)) + 9.0 * (
            self.detector[:, None] != detectors
        )
        channel = nearest.argmin(axis=1)
        for k in range(len(middles)):
            own = channel == k
            away = np.hypot((self.north[own] - rows[:, None]) / HIGH, self.east[own] / WIDE)
            weight = np.where(away < FAR, np.exp(-0.5 * away**2), 0) / self.variance[own]
            enough = np.count_nonzero(weight, axis=1) >= FEWEST
            total = weight[enough].sum(axis=1)
            light[enough, k] = weight[enough] @ self.light[own] / total
            noise[enough, k] = np.sqrt(weight[enough] ** 2 @ self.variance[own]) / total
        return light, noise


def _around(piece: Piece, ra: float, dec: float) -> NDArray[np.float64]:
    """Return the good pixels around a place in one image, a column for each."""
    exposure = piece.exposure
    place = exposure.pixel(np.array([ra]), np.array([dec]))[0]
    height, width = exposure.image.shape
    if not np.all((place > -0.5) & (place < [height - 0.5, width - 0.5])):  # also for NaN
        return np.zeros((6, 0))
    row, column = np.rint(place).astype(int).tolist()
    rows = slice(max(row - PIXELS, 0), min(row + PIXELS + 1, height))
    columns = slice(max(column - PIXELS, 0), min(column + PIXELS + 1, width))
    light, variance = (part[rows, columns].ravel() for part in (piece.clean, exposure.variance))
    down, right = np.mgrid[rows, columns]
    pixel_ra, pixel_dec = exposure.position(np.stack([down.ravel(), right.ravel()], -1) * 1.0)
    north = (pixel_dec - dec) * 3600
    east = ((pixel_ra - ra + 180) % 360 - 180) * 3600 * np.cos(np.radians(dec))
    good = np.isfinite(light) & np.isfinite(variance) & (variance > 0)
    if not good.any():
        return np.zeros((6, 0))
    light = light - np.percentile(light[good], SKY)
    near = good & (np.abs(north) < REACH + FAR * HIGH) & (np.abs(east) < FAR * WIDE)
    waves = exact_wavelengths(exposure.part(rows, columns))[..., 0].ravel()
    detector = np.full(len(light), exposure.detector)
    return np.stack([waves, detector, north, east, light, variance])[:, near].astype(float)
