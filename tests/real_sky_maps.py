"""Where 18 real images are in the sky: the entries of their headers that tell it."""

import json
from pathlib import Path

from astropy.io.fits import Header
from astropy.wcs import WCS

HEADERS = json.loads((Path(__file__).parent / "sky_maps.json").read_text())
SKY_MAPS = sorted({name.split("level2_")[1].split("D")[0] for name in HEADERS})
"""The three exposures. One is near the pole of the sky, and one has an image that is off."""


def name_of(exposure: str, detector: int) -> str:
    """Return the name of an image in the cloud copy."""
    return next(name for name in HEADERS if f"level2_{exposure}D{detector}_" in name)


def sky_map(exposure: str, detector: int) -> WCS:
    """Return NASA's sky map of an image."""
    header = Header(HEADERS[name_of(exposure, detector)])
    del header["MJD-BEG"]  # without its date, the library warns
    return WCS(header).celestial


def beginning(name: str, **changes: object) -> bytes:
    """Return the beginning of an image, as long as the part that is read for the list."""
    header = Header({"XTENSION": "IMAGE", "BITPIX": -32, "NAXIS": 0, **HEADERS[name], **changes})
    primary = Header({"SIMPLE": True, "BITPIX": 8, "NAXIS": 0}).tostring()
    return (primary + header.tostring()).encode().ljust(30000, b"\0")
