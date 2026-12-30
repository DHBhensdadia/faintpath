"""The light of bright stars outside of their shape: beside them, and what they lose by it.

The light that a star spreads over its surroundings is known within some percent, and only while its
middle pixels are not full. Beside a star of 1 Jy this small rest is more than the noise. So a faint
object there needs a larger uncertainty. Half of the rest is the same in all images, and half changes
from image to image, because the telescope turns.

Measured at empty places around 14 bright standard stars.

A bright star itself looks 4 to 8 % too faint. All its light is there, but more of it lies 2 to 5
pixels from the middle than its shape says, and a fit takes this part for light of the sky. Faint
stars set the scale, so they are right. `whole` gives a bright star its light back.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from faintpath.copies import MAGNITUDE_ZERO, infrared
from faintpath.exposure import Exposure
from faintpath.motion import Viewpoints
from faintpath.stars import Stars

AWAY = np.array([9, 12, 15, 18, 22, 27, 36, 48, 62, 80, 110, 150.0])
"""Distance from the star in arcseconds ..."""
LEFT = 1e-6 * np.array([2100, 1500, 950, 950, 650, 300, 40, 20, 14, 10, 3, 1.0])
"""... and what is left there of its light in the measured light of a point (68 % are below), as a
share. It is the same for stars of 0.1 and of 100 Jy. Closer to the star it does not grow, because
`faintpath.apart` measures both together."""
LEFT_LAST = 1e-6 * np.array([3700, 2300, 1900, 1900, 1400, 680, 50, 40, 24, 13, 8, 1.0])
"""The same in detector 6."""
BRIGHT = 1e6 * np.array([0.03, 0.1, 0.6, 2.0])
"""Light of a star in µJy ..."""
FOUND = np.array([1.0, 0.967, 0.960, 0.922])
"""... and the share of it that is found. From 149 values of 38 standard stars in all detectors. With
the numbers from half of the stars, the light of the others is right within 2.9 % (68 % of them), and
within 5.8 % without them."""
BEYOND = {4: 0.55, 5: 0.33, 6: 0.27}
"""Light of a normal star in the last three detectors, compared with its light in K."""


def starlight(stars: Stars, detector: int) -> NDArray[np.float64]:
    """Return the usual light of stars in a detector in µJy, from their brightness in Gaia."""
    seen = min(detector, 3)
    light = MAGNITUDE_ZERO[seen] * 10 ** (-0.4 * infrared(stars, seen))
    return np.nan_to_num(light) * BEYOND.get(detector, 1.0)


def left_beside(
    exposures: Sequence[Exposure],
    stars: Stars,
    ra: NDArray[np.float64],
    dec: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the light in µJy that bright stars can leave at an object, for each exposure.

    Parameters
    ----------
    exposures
        Images of the object.
    stars
        The bright stars around, without the object itself.
    ra, dec
        Where the object is in each exposure, in degrees.
    """
    if not len(stars) or not exposures:
        return np.zeros(len(exposures))
    star_ra, star_dec = stars.seen_from(Viewpoints.of(exposures))
    east = ((star_ra - ra + 180) % 360 - 180) * np.cos(np.radians(dec))
    away = np.hypot(east, star_dec - dec) * 3600
    last = np.array([exposure.detector == 6 for exposure in exposures])
    share = np.where(
        last,
        *(
            np.exp(np.interp(np.log(away), np.log(AWAY), np.log(left)))
            for left in (LEFT_LAST, LEFT)
        ),
    )
    share[away > AWAY[-1]] = 0
    light = {d: starlight(stars, d) for d in {exposure.detector for exposure in exposures}}
    every = np.stack([light[exposure.detector] for exposure in exposures], axis=1)
    return np.sqrt(np.sum((every * share) ** 2, axis=0))


def whole(light: float) -> float:
    """Return by how much the measured light of a star, in µJy, has to be multiplied."""
    if not light > BRIGHT[0]:
        return 1.0
    return float(1 / np.interp(np.log(light), np.log(BRIGHT), FOUND))
