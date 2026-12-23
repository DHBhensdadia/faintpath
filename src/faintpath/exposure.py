"""One SPHEREx photo, or a rectangular piece of it, with everything needed to interpret it."""

from dataclasses import dataclass, fields, replace
from functools import cached_property
from pathlib import Path
from typing import Self

import numpy as np
from astropy.io.fits import Header
from astropy.wcs import WCS
from numpy.typing import NDArray

from faintpath.flags import usable

STAR_SHAPE_SAMPLING = 5
"""Samples of the star shape per detector pixel."""


@dataclass(frozen=True)
class Exposure:
    """A piece of one SPHEREx spectral image in its original detector pixels.

    Positions inside the piece are given as (row, column), counted from 0 at the centre of its
    first pixel.
    """

    name: str
    """Path of the file in NASA's public cloud copy."""
    detector: int
    mjd: float
    """Middle of the exposure, UTC."""
    image: NDArray[np.float32]
    """Brightness in MJy/sr. The background glow is not removed."""
    flags: NDArray[np.int32]
    variance: NDArray[np.float32]
    row: int
    """Detector row of the first row of this piece."""
    column: int
    header: str
    """Header of the brightness layer of the complete file."""
    spacecraft: NDArray[np.float64]
    """Position relative to the centre of the Earth in km, along the ICRS axes."""
    pixel_area: float
    """Median area of a pixel in square arcseconds."""
    star_shape: NDArray[np.float64]
    """Share of a star's light in a pixel, by its distance from the star. Five samples per pixel."""
    wavelength_columns: NDArray[np.int32]
    wavelength_rows: NDArray[np.int32]
    wavelengths: NDArray[np.float32]
    """Central wavelength and band width in µm, at each of these rows and columns."""
    version: str = ""
    """Code of the server for the version of the file."""

    @cached_property
    def wcs(self) -> WCS:
        """The relation between sky and detector pixels of the complete image."""
        return WCS(Header.fromstring(self.header)).celestial

    def pixel(self, ra: NDArray[np.float64], dec: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return (row, column) inside this piece for positions on the sky in degrees."""
        column, row = self.wcs.all_world2pix(ra, dec, 0)
        return np.stack([row - self.row, column - self.column], axis=-1)

    def part(self, rows: slice, columns: slice) -> Self:
        """Return a smaller piece. The rows and columns are counted inside this one."""
        return replace(
            self,
            image=self.image[rows, columns],
            flags=self.flags[rows, columns],
            variance=self.variance[rows, columns],
            row=self.row + rows.start,
            column=self.column + columns.start,
        )

    def usable(self) -> NDArray[np.bool_]:
        """Tell for every pixel whether its brightness can be trusted."""
        return usable(self.image, self.flags, self.variance)

    def save(self, path: Path) -> None:
        """Write everything to one compressed file."""
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a file written by `save`."""
        with np.load(path, allow_pickle=False) as stored:
            values = {name: stored[name] for name in stored.files}
        return cls(**{name: v.item() if v.ndim == 0 else v for name, v in values.items()})
