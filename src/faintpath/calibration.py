"""The exact wavelength of every pixel, from NASA's calibration of the detectors.

The table inside each image is only an approximation: near some edges of the detectors it is
wrong by a third of a band width.
"""

from pathlib import Path

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray

from faintpath.archive import CLOUD_COPY, NASA_SERVER, ArchiveError, data_folder, download
from faintpath.exposure import Exposure

CALIBRATION = "cal-swcs-v5-2026-191"


def exact_wavelengths(exposure: Exposure) -> NDArray[np.float32]:
    """Return the central wavelength and the band width of every pixel in µm.

    The file for a detector has 33 MB. It is downloaded once and kept.
    """
    height, width = exposure.image.shape
    rows = slice(exposure.row, exposure.row + height)
    columns = slice(exposure.column, exposure.column + width)
    with fits.open(_file(exposure.detector)) as file:
        # NASA puts a copy of the small table into both files, which proves that they match.
        table = file["WCS-WAVE"].data["VALUES"][0]
        if table.shape != exposure.wavelengths.shape or np.any(table != exposure.wavelengths):
            raise ArchiveError(
                f"{exposure.name} was made with another calibration of the wavelengths "
                f"than {CALIBRATION}"
            )
        parts = [file[layer].section[rows, columns] for layer in ("CWAVE", "CBAND")]
    return np.stack(parts, axis=-1).astype(np.float32)


def _file(detector: int) -> Path:
    name = f"spectral_wcs_D{detector}_spx_{CALIBRATION}.fits"
    path = data_folder() / "calibration" / name
    if not path.exists():
        place = f"dr1/spectral_wcs/{CALIBRATION}/{detector}/{name}"
        download([CLOUD_COPY + place, NASA_SERVER + place], path)
    return path
