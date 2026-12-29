"""Leave out the faint electronic copies of bright stars, and the trail beside them.

A detector is read in 32 strips at the same time, and each strip is 64 columns wide. A little of the
signal of a bright star also appears in the other strips, in the same row, and 32 rows away in its
own strip. NASA marks these places only if the copy can be seen in a single image.

A weaker copy adds up over the images of a visit. The telescope turns slowly, so the copy creeps over
the sky like a body at 300 to 430 AU, and it can reach 9 σ. This was measured in 79 visits: how far
away copies are, how large they are, and down to which brightness of the star they matter.

A bright star also leaves a short trail, 3 to 9 columns before it and one or two rows lower. There is
nothing on the other side. In 190 visits it was behind 5 of the 18 false signals above 7 σ.

Detectors 4 to 6 have neither. In 672 images, less than 0.1 thousandths of the light of a star is at
the places of the copies, as much as anywhere else, and both sides of 16,000 bright stars are equal.
"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from faintpath.exposure import Exposure
from faintpath.flags import Flag
from faintpath.motion import Viewpoints
from faintpath.square import SquareField
from faintpath.stars import DEPTHS, DR4, Stars, field_stars

STRIP = 64
"""Columns of a strip."""
COPIES = (
    *((0, STRIP * strips, 9.0, 1.5) for strips in (-2, -1, 1, 2)),
    *((0, STRIP * strips, 8.0, 1.5) for strips in (-4, -3, 3, 4)),
    (-32, 0, 8.0, 1.5),
    (32, 0, 6.0, 1.5),
    (-1.5, -6.5, 10.0, 3.0),
)
"""Where copies are, in rows and columns from the star, the infrared magnitude of the faintest star
that needs it, and the radius in pixels for a star of magnitude 9. The copy in higher rows is
negative. It cannot look like a body, and without these pixels a real one there would be lost, so only
the worst ones are left out. The last one is the trail."""
GROWTH = 0.6
"""How much larger the radius is for each magnitude that a star is brighter. The brightest stars flood
their surroundings, and so do their copies."""
INFRARED = {
    1: (-0.01883, 1.394, -0.07893),
    2: (-0.1621, 1.968, -0.1328),
    3: (-0.1885, 2.092, -0.1345),
}
"""G - J, G - H and G - K of normal stars, as a curve along BP - RP (Gaia's documentation). The error is
0.13 magnitudes for 39 stars that were compared. J, H and K are in the middle of the detectors. The
other three detectors have no copies."""
USUAL_COLOUR = 1.0
"""BP - RP of stars for which Gaia does not know it."""
REDDEST = 5.0
MAGNITUDE_ZERO = {1: 1594e6, 2: 1024e6, 3: 666.8e6}
"""Light of a star of magnitude 0 in J, H and K, in µJy (2MASS)."""
STRENGTH = 5e-5
"""Light of a copy or trail, as a share of the star. It is the largest one that was measured beside
bright stars in 1,014 images. Most are weaker, and places without a copy show nearly as much."""
FAINTEST = DEPTHS[0]
"""G magnitude of the faintest stars that are looked at. Red stars are much brighter in the infrared."""
REACH = 4 * STRIP * 6.2
"""How far outside of a field a star can be, in arcseconds."""


def bright_stars(field: SquareField, release: str = DR4.name) -> tuple[Stars, str]:
    """Return all stars that can have a copy in a field, and their data release of Gaia.

    `release` is the one that is wanted.
    """
    return field_stars(replace(field, size=field.size + 2 * REACH), FAINTEST, release)


def infrared(stars: Stars, detector: int) -> NDArray[np.float64]:
    """Return the magnitudes of stars in the light that one of the first three detectors sees."""
    colour = stars.bp - stars.rp
    colour = np.where(np.isfinite(colour), np.minimum(colour, REDDEST), USUAL_COLOUR)
    return stars.g - np.polynomial.polynomial.polyval(colour, INFRARED[detector])


def without_copies(exposures: Sequence[Exposure], stars: Stars) -> list[Exposure]:
    """Mark the pixels that show a copy of a star, so that they are not used.

    Parameters
    ----------
    exposures
        Images of one field.
    stars
        The bright stars in and around it.
    """
    if not exposures:
        return []
    detectors = {exposure.detector for exposure in exposures} & INFRARED.keys()
    brightness = {detector: infrared(stars, detector) for detector in detectors}
    ra, dec = stars.seen_from(Viewpoints.of(exposures))
    marked = []
    for k, exposure in enumerate(exposures):
        if exposure.detector not in brightness:
            marked.append(exposure)
            continue
        found, places = exposure.on_detector(ra[:, k], dec[:, k])
        shown = _copies(exposure, places, brightness[exposure.detector][found])
        flags = np.where(shown, exposure.flags | int(Flag.CROSSTALK), exposure.flags)
        marked.append(replace(exposure, flags=flags))
    return marked


def copies_on(
    exposures: Sequence[Exposure],
    stars: Stars,
    ra: NDArray[np.float64],
    dec: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the light in µJy that copies of stars can add to an object, for each exposure.

    Parameters
    ----------
    exposures, stars
        As for `without_copies`.
    ra, dec
        Where the object is in each exposure, in degrees.
    """
    light = np.zeros(len(exposures))
    if not len(stars):
        return light
    views = Viewpoints.of(exposures)
    star_ra, star_dec = stars.seen_from(views)
    for k, exposure in enumerate(exposures):
        if exposure.detector not in INFRARED:
            continue
        shown, own = exposure.on_detector(ra[k : k + 1], dec[k : k + 1])
        if not len(shown):  # a moving object can be anywhere in the sky
            continue
        found, places = exposure.on_detector(star_ra[:, k], star_dec[:, k])
        magnitudes = infrared(stars[found], exposure.detector)
        for up, right, faintest, smallest in COPIES:
            away = np.hypot(*(places + np.array([up, right]) - own).T)
            there = (magnitudes < faintest) & (away < smallest + GROWTH * (9 - magnitudes) + 1)
            star_light = MAGNITUDE_ZERO[exposure.detector] * 10 ** (-0.4 * magnitudes[there])
            light[k] += STRENGTH * star_light.sum()
    return light


def _copies(
    exposure: Exposure, places: NDArray[np.float64], magnitudes: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Return which pixels show a copy of stars at these places of the detector."""
    height, width = exposure.image.shape
    rows, columns = np.arange(height)[:, None], np.arange(width)
    shown = np.zeros((height, width), bool)
    for up, right, faintest, smallest in COPIES:
        radii = smallest + GROWTH * (9 - magnitudes)
        middles = places + np.array([up - exposure.row, right - exposure.column])
        beside = np.maximum(-middles, middles - np.array([height, width])).max(axis=-1)
        for k in np.flatnonzero((magnitudes < faintest) & (beside < radii)).tolist():
            row, column = middles[k]
            shown |= (rows - row) ** 2 + (columns - column) ** 2 < radii[k] ** 2
    return shown
