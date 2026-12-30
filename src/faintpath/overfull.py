"""Measure stars that are too bright for their middle pixels.

The camera reads each pixel many times during an exposure, and measures how fast it fills. When the
pixel is half full, the camera stops (NASA's flag OVERFLOW). The speed until then is right, even if
this takes only some seconds. But the pixel goes on filling. After twice that time it is completely
full, and spills into its neighbours. They become up to 5 times too bright, often without any flag.
A neighbour that gets at least half as much light has stopped before. So:

- As long as the brightest pixel cannot be completely full, all pixels are right, also those with
  the flag.
- After that, only the pixels with at least half of the light of the brightest one are right.
- If the brightest one would be half full more than 12 times, it stopped too early. Nothing is right
  then, but it is known how bright the star is at least.

This was measured with 14 bright stars whose light is known from the Hubble telescope, and checked
with others (`benchmarks/bright_stars.py`).
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from faintpath.field import Piece
from faintpath.flags import HARMLESS, Flag
from faintpath.light import TO_MICROJANSKY
from faintpath.motion import Viewpoints
from faintpath.shapes import WINDOW, StarShapes
from faintpath.stars import Stars
from faintpath.wings import starlight

HALF_FULL = {1: 75.0, 2: 73.0, 3: 70.0, 4: 50.0, 5: 180.0, 6: 250.0}
"""Light in MJy/sr that fills a pixel by half in a whole exposure, for each detector. 95 to 98 % of
the pixels that the camera stopped got more."""
SPILLS = 2.0
"""A pixel is completely full if it would be half full this many times ..."""
MOST = 12.0
"""... and its speed is right up to this many times. From 12 to 20 it is 5 to 15 % too low, and above
that the camera gives no value for most pixels."""
IN_TIME = 0.5
"""A pixel with this share of the light of the brightest one stopped before that one spilled."""
SPOILED = 6.0
"""Pixels around a star that spills which can be wrong."""
SPILLED_SCATTER = {1: 0.08, 2: 0.09, 3: 0.08, 4: 0.07, 5: 0.06, 6: 0.09}
"""Scatter of steady stars that spill, as a share of their light. Only one to four pixels are right,
and the telescope is not perfectly still in the first seconds."""
ALMOST = 0.7
"""A pixel that a star fills less than this many times by half was stopped by something else."""
UNSURE = 3.0
"""A star can be this many times brighter than its light in Gaia tells. A weaker one cannot spill.
Without this, a faint star beside a very bright one would seem to, and hide the bright one."""
AROUND = 0.1
"""Pixels with this share of the light of the brightest one tell whether a star can have filled it."""
STOPPED = Flag.OVERFLOW | Flag.SUR_ERROR | Flag.BLOOM
JUMPED = Flag.TRANSIENT | Flag.SUR_ERROR
PARTICLE = Flag.SNOWBALL | Flag.HALO
"""A particle that hits the camera can also fill a pixel."""


@dataclass(frozen=True)
class Filling:
    """How much an object fills its pixels, with a value for each image."""

    times: NDArray[np.float64]
    """How often its brightest pixel would be half full. 0 if the camera did not stop at all, and
    infinite if no pixel stopped in time."""
    seen: NDArray[np.float64]
    """Share of its light in the pixels that are right, if the brightest one spills."""
    least: NDArray[np.float64]
    """Light in µJy that fills its brightest pixel `MOST` times, where the camera gave no value or
    stopped too early. 0 elsewhere. One of ten images of a weaker star has no value either, so only
    most of the images together show that an object has at least this light."""


def in_time(
    pieces: Sequence[Piece], ra: NDArray[np.float64], dec: NDArray[np.float64]
) -> tuple[list[Piece], Filling]:
    """Return the pieces with only those pixels of an object that stopped in time.

    Parameters
    ----------
    pieces
        Images of one field. Use `without_spilled` for the neighbours before.
    ra, dec
        Where the object is in each of them, in degrees.
    """
    shapes = StarShapes.by_detector(piece.exposure for piece in pieces)
    places = zip(pieces, ra.tolist(), dec.tolist(), strict=True)
    others = PARTICLE | Flag.SPILLED  # what a neighbour has filled says nothing about the object
    found = [_look(piece, a, d, shapes[piece.exposure.detector], others) for piece, a, d in places]
    columns = np.array([one[1:] for one in found], float).reshape(-1, 3).T
    return [one[0] for one in found], Filling(*columns)


def without_spilled(pieces: Sequence[Piece], stars: Stars) -> list[Piece]:
    """Return the pieces without the pixels that these stars have spilled into."""
    if not pieces or not len(stars):
        return list(pieces)
    ra, dec = stars.seen_from(Viewpoints.of([piece.exposure for piece in pieces]))
    shapes = StarShapes.by_detector(piece.exposure for piece in pieces)
    usual = {detector: starlight(stars, detector) for detector in shapes}
    cleaned = list(pieces)
    for k in range(len(pieces)):
        exposure = pieces[k].exposure
        near, places = exposure.on_detector(ra[:, k], dec[:, k])
        places -= [exposure.row, exposure.column]
        reached = np.all(
            (places > -SPOILED) & (places < np.array(exposure.image.shape) + SPOILED), axis=1
        )
        spilling = SPILLS * HALF_FULL[exposure.detector] * exposure.pixel_area * TO_MICROJANSKY
        reached &= np.isnan(stars.g[near]) | (UNSURE * usual[exposure.detector][near] > spilling)
        for star in near[reached].tolist():
            there = float(ra[star, k]), float(dec[star, k])
            cleaned[k] = _look(cleaned[k], *there, shapes[exposure.detector])[0]
    return cleaned


def _look(
    piece: Piece, ra: float, dec: float, shapes: StarShapes, others: Flag = PARTICLE
) -> tuple[Piece, float, float, float]:
    """Return a piece without the spoiled pixels of a star, and the values of `Filling`.

    Pixels with one of the flags in `others` were filled by something else.
    """
    exposure, unchanged = piece.exposure, (piece, 0.0, 0.0, 0.0)
    place = exposure.pixel(np.array([ra]), np.array([dec]))[0]
    height, width = exposure.image.shape
    if not np.all((place > -SPOILED) & (place < np.array([height, width]) + SPOILED)):
        return unchanged
    rows, columns = (int(np.rint(middle)) + WINDOW for middle in place)
    inside = np.ix_((rows >= 0) & (rows < height), (columns >= 0) & (columns < width))
    pixels = np.ix_(rows[inside[0].ravel()], columns[inside[1].ravel()])
    flags, light = exposure.flags[pixels], (exposure.image - piece.glow)[pixels]
    stopped = ((flags & int(STOPPED)) != 0) & ((flags & int(others)) == 0)
    if not stopped.any():
        return unchanged  # nearly always, and the rest is slow

    share = shapes.shares((place + np.array([exposure.row, exposure.column]))[None])[0]
    top, share = float(share.max()), share[inside]
    middle = share >= IN_TIME * top
    if not np.any(middle & stopped):
        return unchanged

    jumped = (flags & int(JUMPED)) != 0
    damaged = (flags & ~int(HARMLESS | STOPPED | JUMPED)) != 0
    right = ~jumped & ~damaged & np.isfinite(light)
    glow, half = float(np.median(piece.glow)), HALF_FULL[exposure.detector]

    def filled(chosen: NDArray[np.bool_]) -> float:
        """Return how often the brightest pixel would be half full, seen from some pixels."""
        return (float(np.median(light[chosen] / share[chosen])) * top + glow) / half

    around = right & (share >= AROUND * top)
    if (right & middle).any():
        times = filled(right & middle)
    elif around.any() and filled(around) < SPILLS:
        times = 0.0  # spilled light would make them brighter, so something else hit the middle
    else:
        times = np.inf
    if times < ALMOST:
        return unchanged
    if times < SPILLS:
        whole = exposure.flags.copy()
        whole[pixels] = np.where(jumped, flags, flags & ~int(Flag.OVERFLOW))
        return replace(piece, exposure=exposure.marked(whole)), times, 0.0, 0.0
    if times > MOST:
        early = middle & stopped & np.isnan(light)
        area = float(np.median(exposure.pixel_areas()[pixels])) * TO_MICROJANSKY
        least = MOST * half * area / top if np.isfinite(times) or early.any() else 0.0
        return _marked(piece, place, pixels, np.zeros_like(middle)), np.inf, 0.0, least
    kept = right & middle
    return _marked(piece, place, pixels, kept), times, float(share[kept].sum()), 0.0


def _marked(
    piece: Piece,
    place: NDArray[np.float64],
    pixels: tuple[NDArray[np.intp], ...],
    kept: NDArray[np.bool_],
) -> Piece:
    """Return a piece in which everything around a star is spoiled but some of its pixels."""
    exposure = piece.exposure
    height, width = exposure.image.shape
    away = np.hypot(np.arange(height)[:, None] - place[0], np.arange(width) - place[1])
    whole = np.where(away < SPOILED, exposure.flags | int(Flag.SPILLED), exposure.flags)
    whole[pixels] = np.where(kept, exposure.flags[pixels] & ~int(STOPPED), whole[pixels])
    return replace(piece, exposure=exposure.marked(whole))
