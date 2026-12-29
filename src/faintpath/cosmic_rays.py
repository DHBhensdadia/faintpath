"""Find pixels that were hit by a cosmic ray, without mistaking a star or an asteroid for one.

NASA marks most hits, but not all. A hit is in one image only, but so is an asteroid that flies
through the field. What tells them apart is the shape: even a star in the middle of a pixel gives a
known part of its light to the neighbours, and a hit gives nothing. So for every bright pixel that
nothing explains, two explanations are compared: only this pixel, or a point of light at the best
place.

In detectors 1 to 6, none of 2,900 artificial points and of 1,100 real stars was taken for a hit. Of
artificial hits above 20 σ, nine of ten or more are found.
"""

import numpy as np
from numpy.typing import NDArray

from faintpath.fixedsky import DetectorSky
from faintpath.shapes import REACH

BRIGHT = 6.0
"""Signal in σ from which on a pixel is looked at."""
BETTER = 4.0
"""How much smaller χ² must be if only this pixel is brighter, compared with a point of light."""
NEAR = 2
"""Pixels on each side that are compared."""
SHAPE_ERROR = 0.03
"""Error of the star shape, as a share of the brightest pixel."""
STAR_ERROR, UNKNOWN_ERROR = 0.05, 0.1
"""Error of the light that the fixed sky expects in a pixel, from stars and from unknown sources."""
STEPS = np.linspace(-0.75, 0.75, 13)
"""Places of the point that are tried, in pixels from the middle of the brightest pixel."""


def cosmic_rays(sky: DetectorSky) -> NDArray[np.bool_]:
    """Return which pixels of all images of a detector were hit by a cosmic ray."""
    stack = sky.stack
    stars, unknown = (sky.expected(block) for block in (0, -1))
    error = sky.variance + (STAR_ERROR * stars) ** 2 + (UNKNOWN_ERROR * unknown) ** 2
    sure = np.where(stack.good, 1 / error, 0)
    bright = sky.rest * np.sqrt(sure) > BRIGHT
    hit = np.zeros(len(bright), bool)
    down, right = (part.ravel() for part in np.meshgrid(STEPS, STEPS, indexing="ij"))
    for frame in stack.frames:
        shape = frame.wavelength.shape
        rest, weight = (
            np.pad(part[frame.pixels].reshape(shape), NEAR) for part in (sky.rest, sure)
        )
        for row, column in np.argwhere(bright[frame.pixels].reshape(shape)).tolist():
            around = np.s_[row : row + 2 * NEAR + 1, column : column + 2 * NEAR + 1]
            if rest[around].max() > rest[row + NEAR, column + NEAR]:
                continue
            places = np.stack([row + down, column + right], axis=-1)
            points = _points(stack.shapes.shares(places + frame.corner), places, (row, column))
            hit[frame.pixels.start + row * shape[1] + column] = _is_hit(
                rest[around], weight[around], points
            )
    return hit


def _points(
    shares: NDArray[np.float64], places: NDArray[np.float64], pixel: tuple[int, int]
) -> NDArray[np.float64]:
    """Return the light of points in the pixels around one pixel, instead of around their own."""
    # The shapes are given around the pixel in which the point is, which may be a neighbour.
    first = REACH - NEAR + 1 - (np.rint(places).astype(int) - pixel)
    wide = np.pad(shares, ((0, 0), (1, 1), (1, 1)))
    window = np.arange(2 * NEAR + 1)
    rows, columns = first[:, 0, None] + window, first[:, 1, None] + window
    return wide[np.arange(len(places))[:, None, None], rows[:, :, None], columns[:, None, :]]


def _is_hit(
    light: NDArray[np.float64], weight: NDArray[np.float64], points: NDArray[np.float64]
) -> bool:
    """Tell whether one pixel alone explains the light around it better than any of the points."""
    own = light[NEAR, NEAR]
    seen = weight > 0
    sure = np.where(seen, 1 / (1 / np.where(seen, weight, 1) + (SHAPE_ERROR * own) ** 2), 0)
    explained_by_pixel = sure[NEAR, NEAR] * own**2
    signal = np.maximum(np.sum(sure * points * light, axis=(1, 2)), 0)
    explained_by_point = signal**2 / np.maximum(np.sum(sure * points**2, axis=(1, 2)), 1e-12)
    return bool(explained_by_pixel - explained_by_point.max() > BETTER)
