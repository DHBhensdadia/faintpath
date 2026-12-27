"""All images of a field from one detector, as one long list of pixels in their original places."""

from collections.abc import Container, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_matrix

from faintpath.calibration import exact_wavelengths
from faintpath.exposure import Exposure
from faintpath.field import Piece
from faintpath.halo import Halo
from faintpath.light import GROWTH, NOISE_FACTOR
from faintpath.motion import Viewpoints
from faintpath.shapes import REACH, OneShape, StarShapes
from faintpath.square import SquareField

PIXEL = 6.15
"""About the width of a pixel in arcseconds."""
STEP = PIXEL / 2
"""Distance between two places of the raster in arcseconds. With a whole pixel, a planet between two
places would lose up to a third of its signal."""
MARGIN = 8
"""Places outside of the field on each side. Light from there also falls into the field."""
FEWEST = 2 * REACH + 1
"""Rows and columns that an image has to show."""


@dataclass(frozen=True)
class Frame:
    """The part of one image that shows the field."""

    exposure: Exposure
    searched: bool
    """Whether it belongs to the visit that is searched."""
    pixels: slice
    """Its pixels in the long list."""
    wavelength: NDArray[np.float32]
    """In µm, for every pixel."""
    shape: OneShape
    """What a star in the field looks like."""
    raster: NDArray[np.float32]
    """Row and column of every place of the raster."""

    @property
    def corner(self) -> NDArray[np.int64]:
        """Row and column on the detector of its first pixel."""
        return np.array([self.exposure.row, self.exposure.column])

    def nearest(self, places: NDArray[np.float64]) -> NDArray[np.float32]:
        """Return the wavelength in the pixel that is closest to each place."""
        limits = np.array(self.wavelength.shape) - 1
        rows, columns = np.clip(np.rint(places).astype(int), 0, limits).T
        return self.wavelength[rows, columns]


def places_across(field: SquareField) -> int:
    """Return how many places of the raster are in a row of the field.

    Every second one, beginning with the first, is a place of the raster with whole pixels.
    """
    pixels = round(field.size / PIXEL)
    return 2 * pixels - pixels % 2


def raster_side(field: SquareField) -> int:
    """Return how many places are in a row of the whole raster, with those outside of the field."""
    return places_across(field) + 2 * MARGIN


class Stack:
    """The pixels of all images, and how points on the sky spread their light over them."""

    def __init__(
        self, field: SquareField, pieces: Sequence[Piece], searched: Container[str]
    ) -> None:
        """Cut the field out of every image.

        Parameters
        ----------
        field
            The area of the sky.
        pieces
            Images of one detector.
        searched
            Names of the images of the visit that is searched.
        """
        self.field = field
        self.detector = pieces[0].exposure.detector
        self.shapes = StarShapes.of(pieces[0].exposure)
        self.halo = Halo.of(self.detector)
        self.side = raster_side(field)
        self.sky = field.raster(STEP, self.side)
        half = (self.side - 1) / 2 * STEP
        middle = (self.side // 2) * STEP
        growth = GROWTH[self.detector]
        frames, light, quiet, good, start = [], [], [], [], 0
        for piece in pieces:
            exposure = piece.exposure
            places = _near(exposure.pixel(*(part.ravel() for part in self.sky)))
            first = np.maximum(np.floor(places.min(0)).astype(int) - 1, 0)
            end = np.minimum(np.ceil(places.max(0)).astype(int) + 2, exposure.image.shape)
            if np.any(end - first < FEWEST):
                continue
            rows, columns = (slice(int(a), int(b)) for a, b in zip(first, end, strict=True))
            here = exposure.part(rows, columns)
            measured = piece.clean[rows, columns].astype(float)
            pixel_places = np.argwhere(np.ones(measured.shape, bool)).astype(float)
            north, west = field.offsets(*here.position(pixel_places))
            # The raster goes from -middle to -middle + 2 * half.
            near = (np.abs(north + middle - half) < half) & (np.abs(west + middle - half) < half)
            known = np.isfinite(measured) & near.reshape(measured.shape)
            if not known.any():
                continue
            measured = np.where(known, measured, 0)
            variance = np.where(known, here.variance - growth * measured, np.nan)
            usual = np.nanmedian(variance)
            pixels = slice(start, start + measured.size)
            wavelength = exact_wavelengths(here)[..., 0]
            shape = self.shapes.at(places.mean(axis=0) + np.array([exposure.row, exposure.column]))
            raster = (places - first).astype(np.float32)
            own = exposure.name in searched
            frames.append(Frame(here, own, pixels, wavelength, shape, raster))
            light.append(measured.ravel())
            quiet.append(np.where(known, np.maximum(variance, usual / 2), usual).ravel())
            good.append(known.ravel())
            start = pixels.stop
        if not frames:
            raise ValueError(f"no image of detector {self.detector} shows the field")
        self.frames = frames
        self.light = np.concatenate(light)
        """Without the glow of the sky, and 0 where it is not known."""
        self.quiet = np.concatenate(quiet) * NOISE_FACTOR[self.detector] ** 2
        """Variance of a pixel without the light of stars."""
        self.good = np.concatenate(good)
        self.noise = float(np.sqrt(np.median(self.quiet[self.good])))
        """Usual noise of a pixel."""
        self.searched = np.array([frame.searched for frame in frames])
        self.views = Viewpoints.of([frame.exposure for frame in frames])

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.frames)

    def variance(self, light: NDArray[np.floating]) -> NDArray[np.float64]:
        """Return the variance of every pixel if this light falls on it."""
        return self.quiet + GROWTH[self.detector] * np.maximum(light, 0)

    def points(
        self, numbers: NDArray[np.intp], images: Sequence[int], reach: int = REACH
    ) -> tuple[csc_matrix, NDArray[np.float32]]:
        """Return the matrix of points at some places of the raster, and the wavelengths there.

        Parameters
        ----------
        numbers
            The places, counted row by row.
        images
            Numbers of the images. The matrix has a column for every point in each of them, first
            all of the first image. The wavelengths have a row for each image.
        reach
            Pixels on each side of a point that count.
        """
        frames = [self.frames[k] for k in images]
        places = [frame.raster[numbers].astype(float) for frame in frames]
        inner = slice(REACH - reach, REACH + reach + 1)
        shares = (
            f.shape.shares(p + f.corner)[None, :, inner, inner]
            for f, p in zip(frames, places, strict=True)
        )
        waves = np.array([f.nearest(p) for f, p in zip(frames, places, strict=True)])
        return self.spread(places, shares, images, reach)[0], waves

    def spread(
        self,
        places: Sequence[NDArray[np.float64]],
        shares: Iterable[Sequence[NDArray] | NDArray],
        images: Sequence[int] | None = None,
        reach: int = REACH,
    ) -> list[csc_matrix]:
        """Return the matrices that turn the light of points into the light of pixels.

        Each has a row for every pixel, and a column for every point in every image. All points of
        the first image come first.

        Parameters
        ----------
        places
            For each image the (row, column) of every point.
        shares
            For each image some sets of shares, with the axes set, point, row and column. Each set
            gives one matrix. They are used one after the other, so they never need to be in the
            memory together.
        images
            Numbers of these images, if they are not all.
        reach
            Pixels on each side of a point that have a share.
        """
        frames = self.frames if images is None else [self.frames[k] for k in images]
        # First find out how many pixels there are. Then no list needs to be copied into a longer one.
        counts = [
            np.prod([inside.sum(axis=1) for _, inside in _window(*each, reach)], axis=0)
            for each in zip(frames, places, strict=True)
        ]
        limits = np.append(0, np.cumsum(np.concatenate(counts))).astype(np.int32)
        indices = np.empty(limits[-1], np.int32)
        values: list[NDArray[np.float32]] = []
        start = 0
        for frame, place, share in zip(frames, places, shares, strict=True):
            values = values or [np.empty(limits[-1], np.float32) for _ in share]
            (rows, down), (columns, right) = _window(frame, place, reach)
            inside = down[:, :, None] & right[:, None, :]
            width = frame.wavelength.shape[1]
            pixels = frame.pixels.start + rows[:, :, None] * width + columns[:, None, :]
            own = slice(start, start + int(inside.sum()))
            indices[own] = pixels[inside]
            for one, part in zip(values, share, strict=True):
                one[own] = part[inside]
            start = own.stop
        shape = len(self.light), len(limits) - 1
        return [csc_matrix((one, indices, limits), shape=shape) for one in values]

    def places(
        self, ra: NDArray[np.float64], dec: NDArray[np.float64]
    ) -> list[NDArray[np.float64]]:
        """Return (row, column) of points in every image.

        The axes are point and image. Points that no image can show get a place far outside.
        """
        return [
            _near(frame.exposure.pixel(ra[:, k], dec[:, k])) for k, frame in enumerate(self.frames)
        ]

    def wide_light(
        self, places: Sequence[NDArray[np.float64]], light: NDArray[np.floating]
    ) -> csc_matrix:
        """Return the matrix for the halos of bright stars. The others have empty columns.

        Parameters
        ----------
        places
            For each image the (row, column) of every star.
        light
            Usual light of every star.
        """
        brightest = self.halo.table.max()
        chosen = np.flatnonzero(light * brightest > 0.3 * self.noise)
        counts = np.zeros((len(self), len(light)), np.int32)
        # The columns are filled in their order, so the matrix needs no second copy of the lists.
        rows, values = [np.zeros(0, np.int32)], [np.zeros(0, np.float32)]
        for k, (frame, place) in enumerate(zip(self.frames, places, strict=True)):
            shape = frame.wavelength.shape
            for star in chosen.tolist():
                down, right, shares = self.halo.light(place[star], shape)
                rows.append((frame.pixels.start + down * shape[1] + right).astype(np.int32))
                values.append(shares.astype(np.float32))
                counts[k, star] = len(shares)
        limits = np.append(0, np.cumsum(counts)).astype(np.int32)
        parts = np.concatenate(values), np.concatenate(rows), limits
        return csc_matrix(parts, shape=(len(self.light), counts.size))


def _near(places: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the same places, but those that an image can never show get one that is far outside."""
    far = -1000.0
    return np.clip(np.nan_to_num(places, nan=far), far, -9 * far)


def _window(
    frame: Frame, places: NDArray[np.float64], reach: int
) -> list[tuple[NDArray[np.int64], NDArray[np.bool_]]]:
    """Return the rows and the columns around each place in an image, and which of them exist."""
    # Round on the detector, as the star shapes do.
    middle = np.rint(places + frame.corner).astype(np.int64) - frame.corner
    near = middle[:, :, None] + np.arange(-reach, reach + 1)
    each = zip(near.transpose(1, 0, 2), frame.wavelength.shape, strict=True)
    return [(numbers, (numbers >= 0) & (numbers < size)) for numbers, size in each]
