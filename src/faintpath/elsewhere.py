"""Where a candidate has to be in the other visits of SPHEREx, and the images that can show it.

The orbits that fit a candidate spread over a strip of the sky, which gets longer with every month and
is longest for near bodies. It is covered with square fields, those with the most probable places
first. Each of them is studied like a field of the search: everything that does not move is removed.
"""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from faintpath.again import Area
from faintpath.archive import ArchiveError, ImageEntry
from faintpath.exposure import Exposure
from faintpath.image_index import ImageList
from faintpath.motion import Viewpoints, civil_time, dynamical_time, earth
from faintpath.orbit_search import EDGE, Maps, by_moment, middle_of
from faintpath.possible import SEED, Possible
from faintpath.square import SquareField
from faintpath.stack import STEP
from faintpath.study import Order, StarLists, Used, spread, studies
from faintpath.visits import days, visits

type Table = NDArray[np.float64]
type Change = Callable[[list[Exposure]], list[Exposure]]

FEWEST = 8
"""Images that a visit needs."""
LARGEST, SMALLEST = 900.0, 480.0
"""Side of a field in arcseconds."""
AROUND = EDGE - 10
"""Places closer to the border of a field do not count, in arcseconds."""
ENOUGH = 0.95
"""When the fields of a visit hold this share of the places, no more are added."""
TRIED = 300
"""Places that are tried as the middle of a field."""
LOST = 0.1
"""If more than this share of the images cannot be loaded, the visit has to be asked again."""
ORBITS = 4000
"""Orbits that tell where the places are."""


@dataclass(frozen=True)
class Part:
    """A field in another visit that holds some of the places."""

    field: SquareField
    share: float
    """How probable it is that the body is in it."""


@dataclass(frozen=True)
class OtherVisit:
    """Another visit in which the candidate can be looked for."""

    after: float
    """Days after the visit of the candidate."""
    when: str
    """First and last day."""
    long: float
    """How far the places are spread, in arcseconds."""
    parts: tuple[Part, ...]
    """Fields that hold the places, the best one first."""


@dataclass(frozen=True)
class Remains:
    """What is left of the images of a visit without everything that does not move."""

    exposures: list[Exposure]
    light: Maps
    """Light of a point times its weight, without a limit for single images: image, north, west."""
    weight: Maps

    @property
    def detectors(self) -> NDArray[np.intp]:
        """The detector of each image."""
        return np.array([exposure.detector for exposure in self.exposures])

    def area(self, name: str, field: SquareField) -> tuple[Area, NDArray[np.intp]]:
        """Return the maps for a search, and the detector of each moment."""
        views = Viewpoints.of(self.exposures)
        order, first = by_moment(views, self.detectors)
        light, weight = self.light[order], self.weight[order]
        moments = middle_of(views, order, first)
        area = Area(name, field, moments, light, weight, STEP, first=first)
        return area, self.detectors[order][first]


def other_visits(
    possible: Possible,
    listed: ImageList,
    detectors: Collection[int],
    used: Collection[str],
) -> list[OtherVisit]:
    """Return the other visits that can show a candidate, those with the shortest strip first.

    Parameters
    ----------
    possible
        The orbits that fit it.
    listed
        All images of SPHEREx.
    detectors
        Those of the search.
    used
        Names of the images in which it was found.
    """
    random = np.random.default_rng(SEED)
    some = random.choice(len(possible), ORBITS, p=possible.share)
    bodies, leaving = possible.bodies[some], possible.leaving[some]

    def places(mjd: NDArray[np.float64], first: int, last: int) -> tuple[Table, Table]:
        moments = dynamical_time(np.atleast_1d(mjd))
        views = Viewpoints(moments, earth(moments))
        orbits = possible.visit.real(bodies[first:last], leaving[first:last])
        return orbits.seen_from(views)

    def middle(mjd: NDArray[np.float64]) -> tuple[Table, Table]:
        ra, dec = places(mjd, 0, 1)
        return ra[0], dec[0]

    entries = listed.entries(listed.follow(middle, detectors=detectors))
    found = []
    for visit in visits([entry.mjd for entry in entries]):
        own = [entries[k] for k in visit.tolist()]
        if len(own) < FEWEST or any(entry.name in used for entry in own):
            continue
        when = float(np.mean([entry.mjd for entry in own]))
        ra, dec = places(np.array([when]), 0, ORBITS)
        around = SquareField(float(ra[0, 0]), float(dec[0, 0]), 0)
        north, west = around.offsets(ra[:, 0], dec[:, 0])
        found.append(
            OtherVisit(
                after=when - float(civil_time(possible.visit.mjd)),
                when=days(own[0].mjd, own[-1].mjd),
                long=float(np.hypot(np.ptp(north), np.ptp(west))),
                parts=tuple(_parts(around, np.column_stack([north, west]), random)),
            )
        )
    return sorted(found, key=lambda visit: visit.long)


def _parts(around: SquareField, places: Table, random: np.random.Generator) -> list[Part]:
    """Cover places with fields, each time the one that holds most of those that are left."""
    left, found = np.ones(len(places), bool), []
    while left.mean() > 1 - ENOUGH:
        tried = places[random.choice(np.flatnonzero(left), min(TRIED, np.count_nonzero(left)))]
        near = np.abs(places[:, None] - tried).max(axis=-1) < LARGEST / 2 - AROUND
        own = places[left & near[:, np.argmax((near & left[:, None]).sum(axis=0))]]
        # The fields of a strip have to touch each other, so each one has its full size then.
        low, high = own.min(axis=0), own.max(axis=0)
        size = float(np.clip((high - low).max() + 2 * AROUND, SMALLEST, LARGEST))
        middle = (low + high) / 2
        inside = np.abs(places - middle).max(axis=1) < size / 2 - AROUND + 1
        ra, dec = around.places(*middle[:, None])
        field = SquareField(round(float(ra[0]), 5), round(float(dec[0]), 5), float(np.ceil(size)))
        found.append(Part(field, float((inside & left).mean())))
        left &= ~inside
    return found


def order(
    part: Part, visit: OtherVisit, mjd: float, listed: ImageList, detectors: Collection[int]
) -> Order | None:
    """Return the images and stars that the study of a field needs, or nothing if there are too few.

    Parameters
    ----------
    part, visit
        The field and the visit.
    mjd
        Middle of the visit of the candidate, UTC.
    listed, detectors
        As for `other_visits`.
    """
    entries: Sequence[ImageEntry] = listed.entries(listed.find(part.field, detectors=detectors))
    around = visits([entry.mjd for entry in entries])
    if len(around) < 2:
        return None
    wanted = mjd + visit.after
    chosen = min(around, key=lambda own: abs(np.mean([entries[k].mjd for k in own]) - wanted))
    if len(chosen) < FEWEST:
        return None
    return Order(
        field=part.field,
        when=visit.when,
        images=tuple(
            Used(entries[k].name, int(k in chosen), entries[k].code)
            for k in spread(entries, chosen)
        ),
        stars=StarLists.around(part.field),
    )


def maps(order: Order, change: Change | None = None) -> Remains:
    """Load the images of an order, and remove everything that does not move.

    `change` returns other images with the same names. Tests put a body into them.
    """
    exposures, light, weight = [], [], []
    for study in studies(order):
        lost = len(study.loaded.failed)
        if lost > LOST * len(order.images):
            raise ArchiveError(f"{lost} of {len(order.images)} images could not be loaded")
        own = study.sky.for_search(change(study.searched) if change else study.searched)
        light.append(own[0].astype(np.float32))
        weight.append(own[1].astype(np.float32))
        exposures += study.searched
    return Remains(exposures, np.concatenate(light), np.concatenate(weight))
