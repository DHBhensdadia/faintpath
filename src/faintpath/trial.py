"""Find out how much light a planet needs, so that a search finds it.

Synthetic planets on random orbits are planted into copies of the real images, and the fixed sky is
explained again. What a copy shows more than the real images is the answer of the whole software to
these planets. Their light can then be made stronger or weaker, until the search just finds them.

So a planet does not only say "found" or "missed". It tells how much light is needed on its path. A
hundred planets fix a limit as well as a thousand that are only counted, and the same planets serve
for every size, distance and colour.

Some of the planets are planted a second time, with other light, and the complete search runs. This
shows in every place whether the short way is right.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from faintpath.exposure import Exposure
from faintpath.fixedsky import FixedSky
from faintpath.light import TO_MICROJANSKY
from faintpath.limits import COLOURS, Limits, light_of_a_unit
from faintpath.motion import Orbits, Viewpoints
from faintpath.orbit_search import EDGE, SAME, Maps, OrbitSearch
from faintpath.planting import Places, in_copies, plant, random_orbits
from faintpath.square import SquareField
from faintpath.stack import STEP
from faintpath.tracks import Visit

type Table = NDArray[np.float64]

PLANETS = 120
"""Usual number of synthetic planets."""
MOST_COPIES = 12
"""Copies of the images. In a small field fewer planets have room in them."""
BRIGHTER = 100.0
"""No planet gets more light than this many times the usual one, also where hardly anything is seen."""
CHECKED = 2
"""Copies of the images in which the complete search runs as well."""
USUAL_LEVEL = 7.5
"""Signal in σ that planted planets have on average. It must be close to the level of a place, because
the model of the sky leaves out single bright pixels, and so treats bright planets differently."""
AROUND_LIMIT = 0.6
"""Planets for the complete search are up to this much brighter or fainter than expected limits."""
EXACT = 0.02
"""Error of the needed light of a planet in magnitudes."""
FIRST_STEP, NEXT_STEP = 0.16, 0.04
"""Magnitudes from the first guess to the next light that is tried, for grey planets and for the other
colours. Their first guess is much better."""
BRIGHTEST = 8.0
"""Magnitudes above the expected limit where we stop looking. There a planet is never found."""


class Trial:
    """Synthetic planets in copies of the images of one visit."""

    def __init__(
        self,
        field: SquareField,
        views: Viewpoints,
        weights: Table,
        distances: tuple[float, float],
        count: int = PLANETS,
        parts: int = 1,
        seed: int = 0,
    ) -> None:
        """Draw the planets.

        Parameters
        ----------
        field
            The field of the search. The planets are where the search reports candidates.
        views
            Moments and places of the images.
        weights
            How much each image counts in the search.
        distances
            Nearest and farthest orbits of the search in AU.
        count
            Number of planets. Small fields get fewer.
        parts
            The images are added in so many parts of equal size.
        seed
            Start of the random numbers.
        """
        self.field, rng = field, np.random.default_rng(seed)
        inner = SquareField(field.ra, field.dec, max(field.size - 2 * EDGE, 0))
        orbits = random_orbits(inner, views, weights, count, distances, rng)
        self.copies = in_copies(*field.offsets(*orbits.seen_from(views)), MOST_COPIES)
        count = sum(len(copy) for copy in self.copies)
        self.orbits = Orbits(orbits.mjd, orbits.place[:count], orbits.speed[:count])
        _, middle = views.middle(weights)
        self.distance = np.sqrt(
            np.linalg.norm(self.orbits.place, axis=1)
            * np.linalg.norm(self.orbits.place - middle, axis=1)
        )
        """Of each planet in AU. Its light falls with the fourth power."""
        self._parts = parts
        self._colour = rng.integers(1, len(COLOURS), count)
        self._offset = rng.uniform(-AROUND_LIMIT, AROUND_LIMIT, count)
        self._amounts: tuple[Table, Table] | None = None
        """Units of light of each planet, when it is planted to be measured and to be checked."""
        self._unit: list[Table] = []
        self._more: list[list[Maps]] = []
        self._more_checked: list[list[Maps]] = []

    def add(self, sky: FixedSky, exposures: Sequence[Exposure], light: Maps, weight: Maps) -> None:
        """Plant the planets into some images of the visit.

        Parameters
        ----------
        sky
            The fixed sky in these images.
        exposures
            The images.
        light, weight
            What remains without any planet, from `FixedSky.for_search`.
        """
        views = Viewpoints.of(exposures)
        ra, dec = self.orbits.seen_from(views)
        places = [Places.of(e, ra[:, k], dec[:, k]) for k, e in enumerate(exposures)]
        unit = light_of_a_unit(places, self.distance)
        numbers = np.arange(len(self.distance))
        if self._amounts is None:
            # Later parts of the images must show the same planets.
            one = self._signal(exposures, weight, *self.field.offsets(ra, dec), unit)
            needed = USUAL_LEVEL / np.maximum(one * np.sqrt(self._parts), 1e-30)
            needed = np.minimum(needed, BRIGHTER * np.median(needed, axis=1, keepdims=True))
            own = needed[self._colour, numbers] * 10 ** (0.4 * self._offset)
            self._amounts = needed[0], own
        planted = unit[0] * self._amounts[0]
        checked = unit[self._colour, :, numbers].T * self._amounts[1]

        def remains(amounts: Table, copy: NDArray[np.intp]) -> Maps:
            alone = np.zeros_like(amounts)
            alone[:, copy] = amounts[:, copy]
            more, _ = sky.for_search(plant(exposures, places, list(alone)))
            return (more - light).astype(np.float32)

        self._unit.append(unit)
        self._more.append([remains(planted, copy) for copy in self.copies])
        self._more_checked.append([remains(checked, copy) for copy in self.copies[:CHECKED]])

    def _signal(
        self, exposures: Sequence[Exposure], weight: Maps, north: Table, west: Table, unit: Table
    ) -> Table:
        """Return the signal of each planet with a unit of light, as the noise alone tells it."""
        side = weight.shape[1]
        row, column = (np.rint(away / STEP).astype(int) + side // 2 for away in (north.T, west.T))
        inside = (row >= 0) & (row < side) & (column >= 0) & (column < side)
        image = np.arange(len(weight))[:, None]
        sure = np.where(inside, weight[image, row.clip(0, side - 1), column.clip(0, side - 1)], 0)
        # The maps show the light of a point in MJy/sr, as if all of it were in one pixel.
        areas = np.array([exposure.pixel_area for exposure in exposures]) * TO_MICROJANSKY
        total = np.einsum("ij,sij,i->sj", sure, unit, 1 / areas)
        return total / np.sqrt(np.maximum(sure.sum(axis=0), 1e-30))

    def measure(
        self,
        search: OrbitSearch,
        light: Maps,
        weight: Maps,
        views: Viewpoints,
        detectors: NDArray[np.intp],
        noise: float,
        level: float,
    ) -> Limits:
        """Return the light that the planets need to be found.

        Parameters
        ----------
        search, light, weight, views, detectors
            The search, and what it was used for. The images are in the order in which they were
            added here.
        noise
            As measured by the search.
        level
            The signal in σ from which something is a candidate.
        """
        if self._amounts is None:
            raise ValueError("the planets were not planted into any image")
        begin, amount = self._amounts
        unit = np.concatenate(self._unit, axis=1)
        more, again = (
            [np.concatenate(parts) for parts in zip(*copies, strict=True)]
            for copies in (self._more, self._more_checked)
        )
        visit = Visit(search.field, views, weight.sum(axis=(1, 2)))
        bodies = visit.of(self.orbits)
        paths = np.stack(search.field.offsets(*self.orbits.seen_from(views)), axis=-1)
        place = _Place(search, light, weight, views, detectors, noise, level)
        jobs = [
            (place, one, bodies[copy], paths[copy], unit[..., copy], begin[copy])
            for one, copy in zip(more, self.copies, strict=True)
        ]
        if search.processes == 1:
            found = list(map(_needed, jobs))
        else:
            with ProcessPoolExecutor(search.processes) as pool:
                found = list(pool.map(_needed, jobs))
        needed = np.empty((len(COLOURS), len(bodies)))
        for copy, own in zip(self.copies, found, strict=True):
            needed[:, copy] = own
        # If the images came in parts, the middle of the whole visit is not exactly the one for which
        # the planets were drawn. Then some are just outside of the searched area.
        needed[:, np.abs(bodies[:, :2]).max(axis=1) > search.field.size / 2 - EDGE] = np.nan

        hits = []
        for one, copy in zip(again, self.copies, strict=False):
            result = search(light + one, weight, views, detectors)
            strong = visit.paths(result.bodies[result.signal > level])
            hits.append(shows(light + one, strong, paths[copy]).any(axis=0))
        numbers = np.concatenate(self.copies[: len(again)])
        least = needed[self._colour[numbers], numbers]
        clear = ~np.isnan(least)
        return Limits(
            self.distance,
            bodies[:, :2],
            needed,
            (search.nearest, search.farthest),
            (amount[numbers] >= least)[clear],
            np.concatenate(hits)[clear],
        )


@dataclass(frozen=True)
class _Place:
    """The search of one visit, with everything that it needs."""

    search: OrbitSearch
    light: Maps
    weight: Maps
    views: Viewpoints
    detectors: NDArray[np.intp]
    noise: float
    level: float

    def finds(self, more: Maps | float, bodies: Table) -> NDArray[np.bool_]:
        """Return which bodies the search finds if the images show this light in addition."""
        light = self.light + more
        maps = light, self.weight, self.views, self.detectors
        return self.search.around(*maps, bodies, self.noise) > self.level


def _needed(job: tuple[_Place, Maps, Table, Table, Table, Table]) -> Table:
    """Return how many units of light each planet of one copy needs, for each colour.

    It is infinite where a planet is never found, and NaN beside a real candidate.
    """
    place, more, bodies, paths, unit, begin = job
    owner = _nearest(paths, more.shape[1])
    images = np.arange(len(more))[:, None, None]
    planted = unit[0] * begin
    share = np.divide(unit, planted, out=np.zeros_like(unit), where=planted > 0)

    def found_with(colour: int) -> Callable[[Table], NDArray[np.bool_]]:
        def finds(amount: Table) -> NDArray[np.bool_]:
            scale = (amount * share[colour]).astype(np.float32)
            return place.finds(more * scale[images, owner], bodies)

        return finds

    needed = np.empty((len(unit), len(bodies)))
    given = np.einsum("cip,ip->cp", unit, planted)
    first = begin
    for colour in range(len(unit)):
        begin_with = first * given[0] / np.maximum(given[colour], 1e-300)
        step = NEXT_STEP if colour else FIRST_STEP
        needed[colour] = _just_found(found_with(colour), begin_with, step)
        if not colour:
            first = np.where(np.isfinite(needed[0]), needed[0], begin)
    needed[:, place.finds(0.0, bodies)] = np.nan
    return needed


def shows(images: Maps, candidates: Table, planets: Table) -> NDArray[np.bool_]:
    """Return which candidate (row) is which planet (column): most of its light is from there.

    The place in the middle of the visit is not enough. Some images hardly show a planet with a
    strong colour, and then an orbit can win that is close to the planet only in the others.

    Parameters
    ----------
    images
        Light times weight, as for the search.
    candidates, planets
        Their paths in arcseconds, with the axes body, image and direction.
    """
    side = images.shape[1]
    at = np.rint(candidates / STEP).astype(int) + side // 2
    inside = ((at >= 0) & (at < side)).all(axis=-1)
    row, column = np.moveaxis(at.clip(0, side - 1), -1, 0)
    light = np.where(inside, images[np.arange(len(images)), row, column], 0)
    near = np.linalg.norm(candidates[:, None] - planets, axis=-1) < SAME
    return np.einsum("ci,cpi->cp", light, near) > light.sum(axis=1).clip(0)[:, None] / 2


def _nearest(paths: Table, side: int) -> NDArray[np.intp]:
    """Return which planet is closest to each place of the raster, for each image.

    Parameters
    ----------
    paths
        North and west in arcseconds, with the axes planet, image and direction.
    side
        Places in a row.
    """
    steps = STEP * (np.arange(side) - side // 2)
    owner = np.empty((paths.shape[1], side, side), np.intp)
    for image in range(paths.shape[1]):
        north, west = ((paths[:, image, k, None] - steps) ** 2 for k in (0, 1))
        owner[image] = np.argmin(north[:, :, None] + west[:, None, :], axis=0)
    return owner


def _just_found(finds: Callable[[Table], NDArray[np.bool_]], first: Table, start: float) -> Table:
    """Return the smallest light with which each planet is found, all at the same time.

    Parameters
    ----------
    finds
        Tells for some light of each planet whether it is found.
    first
        Light to begin with.
    start
        Magnitudes to the next light. This step doubles until a planet is found and missed.
    """
    begin = np.where(np.isfinite(first) & (first > 0), first, 1.0)
    missed, found = np.full(len(first), -np.inf), np.full(len(first), np.inf)
    now, step = np.zeros(len(first)), np.full(len(first), start)
    while True:
        hit = finds(begin * 10 ** (0.4 * now))
        found, missed = np.where(hit, now, found), np.where(hit, missed, now)
        between = np.isfinite(found) & np.isfinite(missed)
        done = np.where(between, found - missed < EXACT, np.abs(now) > BRIGHTEST)
        if done.all():
            break
        beyond = np.where(hit, now - step, now + step)
        step = np.where(between, step, 2 * step)
        now = np.where(done, now, np.where(between, (found + missed) / 2, beyond))
    return np.where(np.isfinite(found), begin * 10 ** (0.4 * found), np.inf)
