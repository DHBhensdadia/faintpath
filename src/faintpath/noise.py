"""Learn how much more than noise remains at each place, from what remains in other images.

The noise that NASA states for every pixel is not everything. Close to stars, in bright nebulae and
in bad images more remains. This is learned from the images of *other* visits, when a planet was
somewhere else, so that a planet can never hide itself.

All arrays have the axes image, row and column. `light` is what remains times its weight, and
`weight` is 1 / variance, or 0 where an image shows nothing.
"""

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

type Maps = NDArray[np.float64]

AROUND = 1.6
"""Width in places of the raster over which places learn from their neighbours."""
FEW = 10.0
"""The learned noise begins with this many images that only show noise."""
USUAL_REST = 1.15
"""Learned noise below this level is not significant."""
MOST_REST = 30.0
"""A place in one image counts at most like one with this signal in σ ..."""
MOST_TIMES = 10.0
"""... or this many times more than the usual image of the same place, if that is more."""
FEW_VISITS = 2.0
"""The learned noise of whole visits begins with this many visits that only show noise."""
USUAL_VISIT = 1.4
"""Learned noise of whole visits below this level is not significant."""
MIDDLE = 0.455
"""Half of all squares of pure noise are below this value, in σ²."""
MIDDLE_AROUND = 0.6
"""The same for averages of a place and its neighbours in a few visits."""
WHOLE = 0.2
"""A place needs this share of the usual weight of a visit to say something about it."""


def around(values: NDArray[np.number]) -> Maps:
    """Average the values of neighbouring places."""
    return gaussian_filter(values.astype(float), AROUND)


def middle_of_images(values: Maps, seen: NDArray[np.bool_]) -> Maps:
    """Return the median of all images that show a place, or 0 if there is none."""
    count = seen.sum(axis=0)
    order = np.sort(np.where(seen, values, np.inf), axis=0)
    low, high = (
        np.take_along_axis(order, np.maximum(place, 0)[None], axis=0)[0]
        for place in ((count - 1) // 2, count // 2)
    )
    return np.where(count > 0, (low + high) / 2, 0)


def noise_of_images(light: Maps, weight: Maps, others: NDArray[np.bool_]) -> Maps:
    """Return how much larger the variance of single images is, for each of them and each place.

    Parameters
    ----------
    light, weight
        All images.
    others
        Which images belong to other visits.
    """
    seen = weight > 0
    square = light**2 / np.where(seen, weight, 1)
    # Some images are worse than others, for example because of their glow.
    width = np.array([np.median(s[k]) if k.any() else 0 for s, k in zip(square, seen, strict=True)])
    worse = np.maximum(1, width / np.median(width[width > 0]))[:, None, None]
    found, seen = (square / worse)[others], seen[others]
    most = np.maximum(MOST_REST**2, MOST_TIMES / MIDDLE * middle_of_images(found, seen))
    rest, count = around(np.minimum(found, most).sum(0)), around(seen.sum(0))
    more = np.maximum(1, (rest + FEW) / (count + FEW) / USUAL_REST)
    usual = np.median((found / more)[seen])
    return worse * more * max(1, usual / MIDDLE)


def noise_of_visits(light: Maps, weight: Maps, visits: Iterable[NDArray[np.intp]]) -> Maps:
    """Return how much larger the variance of a whole visit is than its images say.

    An error beside a star is often the same in all images of a visit. Then it does not get smaller
    if they are added up. The other visits are only compared with each other: if the model explains a
    part of a planet as fixed light, all of them become darker together, and the planet would hide
    itself.

    Parameters
    ----------
    light, weight
        All images. No image should add more than its share.
    visits
        The numbers of the images of every other visit.
    """
    sums = []
    for images in visits:
        own = light[images].sum(0), weight[images].sum(0)
        shown = own[1] > WHOLE * np.median(own[1][own[1] > 0]) if own[1].any() else False
        sums.append(np.where(shown, own, 0))
    light, weight = np.stack(sums, axis=1)
    middle = light.sum(0) / np.maximum(weight.sum(0), 1e-9)
    rest = (light - middle * weight) ** 2 / np.where(weight > 0, weight, 1)
    rest, count = around(rest.sum(0)), around((weight > 0).sum(0) - 1.0)
    known = count > 0.5
    if not known.any():
        return np.ones_like(rest)
    usual = np.median(rest[known] / count[known]) / MIDDLE_AROUND
    count = np.maximum(count, 0)
    return np.maximum(1, (rest / max(1, usual) + FEW_VISITS) / (count + FEW_VISITS) / USUAL_VISIT)
