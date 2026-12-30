"""One SPHEREx photo, or a rectangular piece of it, with everything needed to interpret it."""

from dataclasses import dataclass, fields, replace
from functools import cached_property
from pathlib import Path
from typing import Self

import numpy as np
from astropy.io.fits import Header
from astropy.wcs import WCS
from numpy.typing import ArrayLike, NDArray

from faintpath.flags import usable

SIDE = 2040
"""Rows and columns of a complete image."""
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
    """Central wavelength and band width in µm, at each of these rows and columns.

    This table comes with the image. It is good enough for pictures and for the sky glow, but not
    for a spectrum. See `faintpath.calibration`.
    """
    version: str = ""
    """Code of the server for the version of the file."""

    @cached_property
    def wcs(self) -> WCS:
        """The relation between sky and detector pixels of the complete image."""
        return WCS(Header.fromstring(self.header)).celestial

    def marked(self, flags: NDArray[np.int32]) -> Self:
        """Return the same image with other flags."""
        other = replace(self, flags=flags)
        if "wcs" in vars(self):
            vars(other)["wcs"] = self.wcs  # it takes 20 ms, and depends only on the header
        return other

    def pixel(self, ra: NDArray[np.float64], dec: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return (row, column) inside this piece for positions on the sky in degrees.

        They are NaN for positions that are farther away than a whole image. There, the exact
        relation has no solution.
        """
        ra, dec = np.asarray(ra), np.asarray(dec)
        column, row = self.wcs.wcs_world2pix(ra, dec, 0)  # off by 15 pixels in the corners
        near = (np.abs(row - SIDE / 2) < 1.5 * SIDE) & (np.abs(column - SIDE / 2) < 1.5 * SIDE)
        places = np.full((*near.shape, 2), np.nan)
        if near.any():
            exact = self.wcs.all_world2pix(ra[near], dec[near], 0)
            places[near] = np.stack(exact[::-1], axis=-1) - [self.row, self.column]
        return places

    def position(self, places: NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
        """Return right ascension and declination of each (row, column) inside this piece."""
        rows, columns = places[..., 0] + self.row, places[..., 1] + self.column
        return tuple(self.wcs.all_pix2world(columns, rows, 0))

    @property
    def positions_are_good(self) -> bool:
        """Whether NASA could measure the positions of the image from its stars.

        A value of 1 means that the corners are off by some pixels, and above 1 everything can be.
        """
        return Header.fromstring(self.header).get("FINAST") == 0

    def inside(
        self, ra: NDArray[np.float64], dec: NDArray[np.float64]
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Return which of these positions are in this piece, and their (row, column)."""
        return self._within(ra, dec, np.array([self.row, self.column]), self.image.shape)

    def on_detector(
        self, ra: NDArray[np.float64], dec: NDArray[np.float64]
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Return which positions the complete image shows, and their (row, column) in it."""
        return self._within(ra, dec, np.zeros(2, int), (SIDE, SIDE))

    def _within(
        self,
        ra: NDArray[np.float64],
        dec: NDArray[np.float64],
        corner: NDArray[np.int64],
        shape: tuple[int, ...],
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Return which positions are in a part of the detector, and their (row, column) there."""

        def fits(places: NDArray[np.float64], spare: float) -> NDArray[np.bool_]:
            low, high = -0.5 - spare, np.array(shape) - 0.5 + spare
            return np.all((places >= low) & (places < high), axis=-1)

        # The exact relation holds only near the detector. The simple one is off by 15 pixels.
        column, row = self.wcs.wcs_world2pix(ra, dec, 0)
        near = np.flatnonzero(fits(np.stack([row, column], -1) - corner, 40))
        if not len(near):
            return near, np.empty((0, 2))
        places = self.pixel(np.asarray(ra)[near], np.asarray(dec)[near])
        places += np.array([self.row, self.column]) - corner
        good = fits(places, 0)
        return near[good], places[good]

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

    def approximate_wavelengths(self) -> NDArray[np.float64]:
        """Return the central wavelength and the band width of every pixel in µm."""
        height, width = self.image.shape
        # The table counts detector pixels from 1.
        rows = _between(self.wavelength_rows, self.row + 1 + np.arange(height))
        columns = _between(self.wavelength_columns, self.column + 1 + np.arange(width))
        return np.einsum("ri,ijk,cj->rck", rows, self.wavelengths.astype(float), columns)

    def pixel_areas(self) -> NDArray[np.float64]:
        """Return the area of every pixel in square arcseconds. It differs by up to 2.5 %."""
        height, width = self.image.shape
        rows = np.linspace(0, height - 1, height // 32 + 2)
        columns = np.linspace(0, width - 1, width // 32 + 2)
        y, x = np.meshgrid(rows + self.row, columns + self.column, indexing="ij")
        along = self._sky(y, x + 0.5) - self._sky(y, x - 0.5)
        up = self._sky(y + 0.5, x) - self._sky(y - 0.5, x)
        areas = np.linalg.norm(np.cross(along, up), axis=-1) * np.degrees(3600) ** 2
        return _between(rows, np.arange(height)) @ areas @ _between(columns, np.arange(width)).T

    def _sky(self, y: NDArray[np.float64], x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return unit vectors for places on the detector."""
        ra, dec = np.radians(self.wcs.all_pix2world(x.ravel(), y.ravel(), 0))
        parts = np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)
        return np.stack(parts, axis=-1).reshape(*x.shape, 3)

    def save(self, path: Path) -> None:
        """Write everything to one compressed file."""
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a file written by `save`."""
        with np.load(path, allow_pickle=False) as stored:
            values = {name: stored[name] for name in stored.files}
        return cls(**{name: v.item() if v.ndim == 0 else v for name, v in values.items()})


def _between(nodes: ArrayLike, places: ArrayLike) -> NDArray[np.float64]:
    """Return the share of each node in a linear interpolation, one row for each place."""
    nodes, places = np.asarray(nodes, float), np.asarray(places, float)
    left = np.clip(np.searchsorted(nodes, places, "right") - 1, 0, len(nodes) - 2)
    share = (places - nodes[left]) / (nodes[left + 1] - nodes[left])
    weights = np.zeros((len(places), len(nodes)))
    each = np.arange(len(places))
    weights[each, left], weights[each, left + 1] = 1 - share, share
    return weights
