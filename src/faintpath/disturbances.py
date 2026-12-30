"""Say in plain words what disturbed an image at the place of an object.

NASA marks pixels with codes, and `faintpath.copies` and `faintpath.overfull` add their own marks.
Here all of them become a few causes. For each cause it is known which share of the light of the
object falls on such pixels. Most of this does no harm, because these pixels are left out and the
others are enough. In 6,565 measurements of steady stars, no cause made the others less exact. At
13,162 empty places only one did: the afterglow of an earlier star, which can add up to 900 µJy. So
`faintpath.spectrum` also measures how much the light differs in the images with each cause.

NASA has a list of images with strange light, from the Moon, from bright stars beside the image, or
from particles in front of the telescope (https://spherex.caltech.edu/page/anomalyimages, 524
exposures from April to June 2025). The light of a point is as exact in them as in others.
"""

import csv
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

import numpy as np
from numpy.typing import NDArray

from faintpath.exposure import Exposure
from faintpath.flags import HARMLESS, Flag
from faintpath.overfull import PARTICLE
from faintpath.shapes import WINDOW, StarShapes

NOTHING = Flag(0)


@dataclass(frozen=True)
class Cause:
    """Something that can disturb the light of an object."""

    name: str
    """In a few words, for a table."""
    code: str
    """One word, for a file."""
    flags: Flag = NOTHING
    """Marks of the pixels."""


TOO_BRIGHT = Cause("it fills its own pixels", "OVERFULL")
NEIGHBOUR = Cause(
    "a star beside it is too bright", "NEIGHBOUR", Flag.SPILLED | Flag.OVERFLOW | Flag.BLOOM
)
HIT = Cause("a particle hit the camera", "HIT", Flag.TRANSIENT | Flag.SUR_ERROR | PARTICLE)
SATELLITE = Cause("a satellite passed", "SATELLITE", Flag.STREAK | Flag.SATELLITE_HALO)
AFTERGLOW = Cause("afterglow of an earlier star", "AFTERGLOW", Flag.PERSIST)
REFLECTION = Cause(
    "reflection inside the telescope", "REFLECTION", Flag.GHOST | Flag.GHOST_FPA | Flag.GHOST_EXT
)
COPY = Cause("electronic copy of a bright star", "COPY", Flag.CROSSTALK)
SPLITTER = Cause("edge of the mirror that splits the light", "SPLITTER", Flag.DICHROIC)
DEFECT = Cause(
    "pixels that do not work",
    "DEFECT",
    Flag.NONFUNC | Flag.HOT | Flag.COLD | Flag.MISSING_DATA | Flag.PHANMISS | Flag.NONLINEAR,
)
EDGE = Cause("the edge of the image", "EDGE")
STRANGE = Cause("strange light, on NASA's list", "STRANGE")
CAUSES = (
    TOO_BRIGHT,
    NEIGHBOUR,
    HIT,
    SATELLITE,
    AFTERGLOW,
    REFLECTION,
    COPY,
    SPLITTER,
    DEFECT,
    EDGE,
    STRANGE,
)
OWN = NEIGHBOUR.flags | HIT.flags
"""Marks that an object causes itself if it is too bright."""
TOUCHED = 0.02
"""Share of the light of an object from which on a cause can matter."""
NAME = re.compile(r"(\d{4}W\d{2}_\w+?_\d{4}_\d)D([1-6])")
"""Name of an exposure in the name of an image, and the detector."""


def disturbances(
    exposures: Sequence[Exposure],
    ra: NDArray[np.float64],
    dec: NDArray[np.float64],
    full: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Return which share of the light of an object each cause touches.

    A row for each image, and a column for each of `CAUSES`.

    Parameters
    ----------
    exposures
        Images with all marks, NASA's and ours.
    ra, dec
        Where the object is in each of them, in degrees.
    full
        How often the object fills its brightest pixel by half, see `faintpath.overfull`.
    """
    full = np.zeros(len(exposures)) if full is None else full
    found = np.zeros((len(exposures), len(CAUSES)))
    shapes = StarShapes.by_detector(exposures)
    for k, exposure in enumerate(exposures):
        place = exposure.pixel(ra[k : k + 1], dec[k : k + 1])[0]
        found[k] = _shares(exposure, place, shapes[exposure.detector], own=bool(full[k] > 0))
        found[k, CAUSES.index(STRANGE)] = strange_light(exposure.name) is not None
    return found


def _shares(
    exposure: Exposure, place: NDArray[np.float64], shapes: StarShapes, *, own: bool
) -> NDArray[np.float64]:
    """Return the share of the light that falls on the pixels of each cause."""
    found = np.zeros(len(CAUSES))
    if not np.all(np.isfinite(place)):
        return found
    share = shapes.shares((place + np.array([exposure.row, exposure.column]))[None])[0]
    share = np.maximum(share, 0) / np.maximum(share, 0).sum()
    rows, columns = (int(np.rint(middle)) + WINDOW for middle in place)
    height, width = exposure.flags.shape
    inside = np.ix_((rows >= 0) & (rows < height), (columns >= 0) & (columns < width))
    near = np.ix_(rows[inside[0].ravel()], columns[inside[1].ravel()])
    flags = exposure.flags[near]
    share = share[inside]
    found[CAUSES.index(EDGE)] = 1 - share.sum()
    named = 0
    for k, cause in enumerate(CAUSES):
        if not cause.flags:
            continue
        named |= int(cause.flags)
        marked = (flags & int(cause.flags)) != 0
        if cause is NEIGHBOUR:  # a particle can fill a pixel too
            marked &= ((flags & int(PARTICLE | Flag.TRANSIENT)) == 0) | (
                (flags & int(Flag.SPILLED)) != 0
            )
        if own and cause.flags & OWN:
            found[CAUSES.index(TOO_BRIGHT)] = share[(flags & int(OWN)) != 0].sum()
            continue
        found[k] = share[marked].sum()
    unknown = (flags & ~(named | int(HARMLESS))) != 0
    empty = ~exposure.usable()[near] & ((flags & ~int(HARMLESS)) == 0)
    found[CAUSES.index(DEFECT)] += share[unknown | empty].sum()
    return found


def main_causes(shares: NDArray[np.float64]) -> list[Cause | None]:
    """Return what touches most of the light in each image, or None if nothing does."""
    most = np.argmax(shares, axis=1).tolist()
    return [CAUSES[k] if row[k] > TOUCHED else None for k, row in zip(most, shares, strict=True)]


@cache
def _listed() -> dict[str, tuple[str, str]]:
    """Return NASA's list: for each exposure, where the light is from, and a digit for each detector.

    0 means that it does not see the light, 1 a little, and 2 much of it.
    """
    with files("faintpath").joinpath("strange_images.csv").open(encoding="utf-8") as table:
        return {row["exposure"]: (row["light"], row["strength"]) for row in csv.DictReader(table)}


def strange_light(name: str) -> str | None:
    """Return where the strange light in an image is from, if NASA's list says so."""
    found = NAME.search(name)
    if found is None or found[1] not in _listed():
        return None
    light, strength = _listed()[found[1]]
    return light if strength[int(found[2]) - 1] != "0" else None
