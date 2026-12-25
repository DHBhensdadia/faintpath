"""The engine that knows the fixed sky.

1. All images are explained together by a sky in which nothing moves (`faintpath.fixedsky`).
2. What remains in the images of the searched visit is added along trial orbits.

Its trial orbits are those of the baseline.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from faintpath.engine import Candidate
from faintpath.exposure import Exposure
from faintpath.field import Piece
from faintpath.fixedsky import FixedSky
from faintpath.glow import sky_glow
from faintpath.orbits import PIXEL, TrialOrbits, find_candidates, signal_map
from faintpath.square import SquareField
from faintpath.stars import field_stars

FAINTEST = 20.0
"""Stars that are fainter in Gaia's G band are left to the unknown light."""


class SubtractionSearch:
    """The engine, prepared for one field."""

    def __init__(
        self, field: SquareField, searched: Sequence[Exposure], others: Sequence[Exposure]
    ) -> None:
        """Explain the fixed sky."""
        self.field = field
        self.places = field.raster(PIXEL, round(field.size / PIXEL))
        pieces = [Piece(e, sky_glow(e), np.nan) for e in (*searched, *others)]
        stars, _ = field_stars(field, FAINTEST)
        self.sky = FixedSky.fit(field, pieces, {e.name for e in searched}, stars)

    def __call__(self, searched: Sequence[Exposure]) -> list[Candidate]:
        """Search the images."""
        # The trial orbits need only whole pixels, which are every second place.
        light, weight = (one[:, ::2, ::2] for one in self.sky.remaining(searched))
        mjd = np.array([e.mjd for e in searched])
        distances, paths = TrialOrbits(self.field).paths(mjd)
        maps = np.array([signal_map(light, weight, path) for path in paths])
        return find_candidates(maps, distances, self.places, float(mjd.mean()))


@dataclass(frozen=True)
class Subtraction:
    """The engine that subtracts a complete model of the fixed sky."""

    name: str = "fixed-sky"

    def prepare(
        self, field: SquareField, searched: Sequence[Exposure], others: Sequence[Exposure]
    ) -> SubtractionSearch:
        """Study a field."""
        return SubtractionSearch(field, searched, others)
