"""The deep image: all images of a place together, and how faint a thing can be seen in it.

With four times as many images, the noise is half as large. But this does not go on for ever. There
are faint stars and galaxies everywhere that nobody has listed, and from some depth on they are
brighter than the noise. More images do not help then: they only show the same crowd more clearly.
So a deep image has two numbers, its noise and the light of this crowd.
"""

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray

from faintpath.light import AB_ZERO
from faintpath.painting import Painter, Painting

EMPTY = 0.3
"""Known stars add less than this many σ to the places where the crowd is measured."""
DARKEST = 0.1
"""If there are fewer such places, this share of the field with the least star light is used."""
ONE_SIGMA = 0.1587, 0.8413
"""Shares of all values below −1 σ and below +1 σ."""
CERTAIN = 5.0
"""A point is seen if it has this many σ."""


@dataclass(frozen=True)
class DeepImage:
    """All images of one detector together."""

    painting: Painting
    light: NDArray[np.float64]
    """Light in µJy of a point at each place, without the known stars."""
    noise: NDArray[np.float64]
    """Its uncertainty from the pixels, in µJy: the map of the depth."""
    crowd: float
    """Typical light in µJy of unknown faint stars and galaxies at a place without a known star."""

    @classmethod
    def of(cls, painter: Painter, images: NDArray[np.intp] | None = None) -> Self:
        """Put all images of a detector together, or only those with some numbers."""
        images = np.arange(len(painter.sky.stack)) if images is None else images
        painting, points = painter.paint(images), painter.points(images, unknown=True)
        seen = np.isfinite(points.light) & painting.measured
        if not seen.any():
            return cls(painting, points.light, points.noise, np.nan)
        # In the Milky Way there is a known star everywhere. The darkest places have to do there.
        stars = np.where(seen, painting.stars / painting.noise, np.inf)
        empty = stars <= max(EMPTY, float(np.quantile(stars[seen], DARKEST)))
        low, high = np.quantile(points.light[empty], ONE_SIGMA)
        noise = float(np.median(points.noise[empty]))
        crowd = float(np.sqrt(max(((high - low) / 2) ** 2 - noise**2, 0)))
        return cls(painting, points.light, points.noise, crowd)

    @property
    def depth(self) -> float:
        """Light in µJy of the faintest point that can be seen at a usual place."""
        noise = float(np.nanmedian(self.noise)) if np.isfinite(self.noise).any() else np.nan
        return CERTAIN * float(np.hypot(noise, np.nan_to_num(self.crowd)))

    @property
    def useful(self) -> float:
        """Number of images from which on the crowd is brighter than the noise."""
        if not self.crowd > 0:  # also if nothing is known
            return np.inf
        single = float(np.nanmedian(self.noise)) * np.sqrt(len(self.painting.images))
        return float((single / self.crowd) ** 2)


def magnitude(light: float) -> float:
    """Return the AB magnitude for a light in µJy."""
    return AB_ZERO - 2.5 * float(np.log10(light)) if light > 0 else np.inf
