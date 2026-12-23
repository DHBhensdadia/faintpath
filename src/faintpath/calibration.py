"""NASA's calibration of the detectors: exact wavelengths, and how the light of a star spreads.

An image brings only a short version of both. Its wavelengths are wrong by a third of a band width
near some edges of the detectors, and the shape of the stars changes from place to place.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray

from faintpath.archive import (
    CLOUD_COPY,
    DETECTORS,
    NASA_SERVER,
    ArchiveError,
    data_folder,
    download,
)
from faintpath.exposure import Exposure

CALIBRATION = "cal-swcs-v5-2026-191"
STAR_SHAPES = dict.fromkeys(DETECTORS, "cal-epsf-v1-2026-191") | {3: "cal-epsf-v2-2026-191"}


@dataclass(frozen=True)
class ShapeTable:
    """The star shapes of a detector, measured by NASA in a grid of zones.

    A shape tells which share of the light falls into a pixel, by its distance from the star:
    33 x 33 values, five for each pixel. They add up to 1.
    """

    rows: NDArray[np.float64]
    """Middles of the zones, as detector rows counted from 0."""
    columns: NDArray[np.float64]
    shapes: NDArray[np.float64]
    """By zone row, zone column, and then the distance from the star in rows and columns."""


def exact_wavelengths(exposure: Exposure) -> NDArray[np.float32]:
    """Return the central wavelength and the band width of every pixel in µm.

    The file for a detector has 33 MB. It is downloaded once and kept.
    """
    height, width = exposure.image.shape
    rows = slice(exposure.row, exposure.row + height)
    columns = slice(exposure.column, exposure.column + width)
    with fits.open(_file("spectral_wcs", CALIBRATION, exposure.detector)) as file:
        # NASA puts a copy of the small table into both files, which proves that they match.
        table = file["WCS-WAVE"].data["VALUES"][0]
        if table.shape != exposure.wavelengths.shape or np.any(table != exposure.wavelengths):
            raise ArchiveError(
                f"{exposure.name} was made with another calibration of the wavelengths "
                f"than {CALIBRATION}"
            )
        parts = [file[layer].section[rows, columns] for layer in ("CWAVE", "CBAND")]
    return np.stack(parts, axis=-1).astype(np.float32)


def star_shape_table(exposure: Exposure) -> ShapeTable:
    """Return NASA's star shapes for the whole detector of an image.

    The file for a detector has 8 MB. It is downloaded once and kept.
    """
    calibration = STAR_SHAPES[exposure.detector]
    with fits.open(_file("epsf", calibration, exposure.detector)) as file:
        table = file["EPSF"].data
        x, y = (np.array(table[name], float) for name in ("XCENTER", "YCENTER"))
        shapes = np.array(table["EPSF"], float).reshape(len(table), 33, 33)
    shapes /= shapes.sum(axis=(1, 2), keepdims=True)
    columns, rows = np.unique(x), np.unique(y)
    if not (
        np.array_equal(x, np.tile(columns, len(rows)))
        and np.array_equal(y, np.repeat(rows, len(columns)))
        and np.isfinite(shapes).all()
    ):
        raise ArchiveError(f"the star shapes in {calibration} are damaged or in an unknown order")
    # Every image brings one of the shapes, which proves that they match.
    if np.abs(shapes - exposure.star_shape).max(axis=(1, 2)).min() > 1e-6:
        raise ArchiveError(
            f"{exposure.name} was made with other star shapes than those in {calibration}"
        )
    # The table counts from the edge of the first pixel, and we count from its middle.
    return ShapeTable(
        rows - 0.5, columns - 0.5, shapes.reshape(len(rows), len(columns), *shapes.shape[1:])
    )


def _file(kind: str, calibration: str, detector: int) -> Path:
    name = f"{kind}_D{detector}_spx_{calibration}.fits"
    path = data_folder() / "calibration" / name
    if not path.exists():
        place = f"dr1/{kind}/{calibration}/{detector}/{name}"
        download([CLOUD_COPY + place, NASA_SERVER + place], path)
    return path
