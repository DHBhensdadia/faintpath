"""The engine that knows the fixed sky.

1. All images are explained together by a sky in which nothing moves (`faintpath.fixedsky`).
2. What remains in the images of the searched visit is added along all orbits that a distant body can
   have (`faintpath.orbit_search`).
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from faintpath.copies import bright_stars, without_copies
from faintpath.engine import Candidate
from faintpath.exposure import Exposure
from faintpath.field import Piece
from faintpath.fixedsky import FixedSky
from faintpath.glow import sky_glow
from faintpath.light import TO_MICROJANSKY
from faintpath.motion import Viewpoints, civil_time
from faintpath.orbit_search import Found, OrbitSearch
from faintpath.square import SquareField
from faintpath.stack import STEP
from faintpath.stars import field_stars

FAINTEST = 20.0
"""Stars that are fainter in Gaia's G band are left to the unknown light."""


def candidates(found: Found, searched: Sequence[Exposure]) -> list[Candidate]:
    """Return what was found in some images, as seen from Earth in the middle of the visit."""
    area = float(np.mean([exposure.pixel_area for exposure in searched]))
    visit = found.visit
    ra, dec = visit.field.places(*visit.from_earth(found.bodies).T)
    near, far = found.distances()
    mjd = float(civil_time(visit.mjd))
    return [
        Candidate(
            signal,
            mjd,
            ra,
            dec,
            distance,
            distances=(near, far),
            motion=(-west, north),
            light=light,
        )
        for signal, ra, dec, distance, near, far, west, north, light in np.column_stack(
            [
                found.signal,
                ra,
                dec,
                1 / found.bodies[:, 4],
                near,
                far,
                found.bodies[:, [3, 2]],
                area * TO_MICROJANSKY * found.light,
            ]
        ).tolist()
    ]


def with_known_glow(exposures: Iterable[Exposure]) -> list[Piece]:
    """Return the images with their glow, without those that have too few usable pixels for it.

    `faintpath.field.load_field` leaves out the same images when a user searches. The search gives
    an image that the model does not know the weight 0.
    """
    pieces = []
    for exposure in exposures:
        try:
            pieces.append(Piece(exposure, sky_glow(exposure), np.nan))
        except ValueError:
            continue
    return pieces


class SubtractionSearch:
    """The engine, prepared for one field."""

    def __init__(
        self,
        field: SquareField,
        searched: Sequence[Exposure],
        others: Sequence[Exposure],
        distances: tuple[float, float],
    ) -> None:
        """Explain the fixed sky."""
        exposures = without_copies([*searched, *others], bright_stars(field)[0])
        pieces = with_known_glow(exposures)
        stars, _ = field_stars(field, FAINTEST)
        self.sky = FixedSky.fit(field, pieces, {e.name for e in searched}, stars)
        self.search = OrbitSearch(field, STEP, *distances)

    def __call__(self, searched: Sequence[Exposure]) -> list[Candidate]:
        """Search the images."""
        light, weight = self.sky.for_search(searched)
        detectors = np.array([exposure.detector for exposure in searched])
        found = self.search(light, weight, Viewpoints.of(searched), detectors)
        return candidates(found, searched)


@dataclass(frozen=True)
class Subtraction:
    """The engine that subtracts a complete model of the fixed sky."""

    name: str = "fixed-sky"
    distances: tuple[float, float] = (80.0, 500.0)
    """Nearest and farthest orbits in AU."""

    def prepare(
        self, field: SquareField, searched: Sequence[Exposure], others: Sequence[Exposure]
    ) -> SubtractionSearch:
        """Study a field."""
        return SubtractionSearch(field, searched, others, self.distances)
