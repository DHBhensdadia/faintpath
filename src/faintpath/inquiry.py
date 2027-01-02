"""Collect everything that can be known about one candidate, and stop when the answer is clear.

What costs least comes first: the list of known bodies, then the images that have found the candidate,
then another telescope, then the other visits of SPHEREx, which take some minutes each.
"""

import os
import time
from collections.abc import Callable, Collection
from dataclasses import replace
from functools import cached_property, partial

import numpy as np
from numpy.typing import NDArray

from faintpath import ztf
from faintpath.again import Again, Area, added, dimming, look, signal_of, steady
from faintpath.archive import ArchiveError
from faintpath.disturbances import CAUSES, STRANGE, TOUCHED, disturbances
from faintpath.elsewhere import Change, OtherVisit, Remains, maps, order, other_visits
from faintpath.engine import Candidate
from faintpath.environment import software_versions
from faintpath.evidence import (
    Answer,
    Evidence,
    Look,
    Reason,
    Row,
    Shown,
    divisions,
    reasons,
)
from faintpath.image_index import ImageList
from faintpath.light import AB_ZERO
from faintpath.motion import Viewpoints, civil_time, dynamical_time, earth
from faintpath.orbit_search import Found, OrbitSearch
from faintpath.possible import Possible, followed, numbers
from faintpath.results import Result, now
from faintpath.search import PROCESSES, SAME, order_of
from faintpath.square import SquareField
from faintpath.stack import STEP
from faintpath.study import NoStudyError
from faintpath.target import today
from faintpath.worlds import bodies_near

type Table = NDArray[np.float64]
type Say = Callable[[str], None]

FIELDS = 4
"""Fields of other visits that are loaded at most. Each one takes two to three minutes."""
PAUSES = 30.0, 120.0
"""If an archive does not answer, it is asked again after so many seconds. Together for all."""
NAMES, NIGHTS = "names", "nights"
"""The list of known bodies, and the images of ZTF. Tests can hide each of them."""
WIDE, CLOSE = 30.0, 12.0
"""From the middle to the border of a picture, for SPHEREx and for ZTF, in arcseconds."""
PASSING = 12.0
"""A known asteroid this close to the path can add light, in arcseconds."""
LEAST_PASSING = 0.5
"""if it has this share of the light of the candidate. Asteroids are up to twice as bright in the
infrared as in visible light."""
MOMENTS = 3
"""The strongest moments of a candidate, for which passing asteroids are looked up."""
BESIDE = 10.0
"""A star this close to the path can leave light there, in arcseconds,"""
BRIGHTER = 10.0
"""if it is this many times brighter than the candidate."""
WAIT = 200.0
"""After so many days, images of ZTF are public for sure."""


class GoneError(ValueError):
    """The images do not show the candidate any more, if they are searched again."""


def searched_again(remains: Remains, field: SquareField, distances: tuple[float, float]) -> Found:
    """Search the images once more. Everything is prepared, so it takes only some seconds.

    A stored search knows the orbit of a candidate only after it was fitted once more. The orbit that
    has the signal can be another one, and the noise along all orbits is not stored.
    """
    processes = min(PROCESSES, os.process_cpu_count() or 1)
    views = Viewpoints.of(remains.exposures)
    search = OrbitSearch(field, STEP, *distances, processes)
    return search(remains.light, remains.weight, views, remains.detectors)


def number_of(candidate: Candidate, found: Found) -> int:
    """Return which signal of a search is a candidate of an earlier one."""
    visit = found.visit
    path = visit.paths(numbers(visit, candidate))
    away = [
        np.linalg.norm(visit.paths(bodies) - path, axis=-1).mean(axis=1)
        for bodies in (found.first, found.bodies)
    ]
    nearest = np.min(away, axis=0)
    if nearest.min(initial=np.inf) > SAME:
        raise GoneError
    return int(np.argmin(nearest))


class Inquiry:
    """One candidate of a stored search, with the images that have found it."""

    def __init__(
        self,
        result: Result,
        number: int,
        remains: Remains | None = None,
        change: Change | None = None,
    ) -> None:
        """Load the images that have found a candidate.

        Parameters
        ----------
        result
            The search.
        number
            Of the candidate, counted from 1.
        remains
            What is left of its images, if this is already known.
        change
            Changes the images of other visits, for tests.
        """
        self.result, self.number, self.change = result, number, change
        outcome = result.outcome
        self.candidate = outcome.signals[number - 1]
        self.field, self.distances = outcome.field, outcome.distances
        self.order = order_of(result)
        self.remains = remains or maps(self.order)
        found = searched_again(self.remains, self.field, self.distances)
        own = number_of(self.candidate, found)
        self.signal, self.noise = float(found.signal[own]), found.noise
        """Of the candidate if its images are searched again in σ, and the noise along all orbits."""
        area = replace(self.remains.area("search", self.field)[0], noise=self.noise)
        self.dimmed = dimming(area, found.visit.paths(found.first[[own]])[0])
        """How many times more noise all images of SPHEREx get, because it is so bright."""
        self.ground = replace(area, dimmed=self.dimmed).ground()
        self.possible = Possible.of(self.ground, found.first[own], self.distances)
        self.light = self.candidate.light or 0.0
        """In µJy."""

    def path(self, views: Viewpoints) -> Table:
        """Return the place of the best orbit in the field, in arcseconds north and west."""
        best = self.possible.bodies[[self.possible.best]]
        return followed(self.possible.visit, best, np.zeros(1), self.field, views)[0]

    def place(self, mjd: float) -> tuple[float, float]:
        """Return the place of the best orbit in degrees, seen from the Earth (MJD, UTC)."""
        moment = np.atleast_1d(dynamical_time(mjd))
        ra, dec = self.field.places(*self.path(Viewpoints(moment, earth(moment))).T)
        return float(ra[0]), float(dec[0])

    @cached_property
    def times(self) -> Table:
        """When each image was taken, MJD in UTC."""
        return np.array([exposure.mjd for exposure in self.remains.exposures])

    @cached_property
    def single(self) -> Area:
        """All images apart, also those of the same moment."""
        remains = self.remains
        views = Viewpoints.of(remains.exposures)
        return Area(
            "search",
            self.field,
            views,
            remains.light,
            remains.weight,
            STEP,
            noise=self.noise,
            dimmed=self.dimmed,
        )

    @cached_property
    def shown(self) -> Shown:
        """The light along the path in each image."""
        _, light, weight, _ = self.single.ground().along(self.path(self.single.views)[None])
        days = self.times - float(civil_time(self.possible.visit.mjd))
        return Shown(light[0], weight[0], days, self.remains.detectors)

    def known(self) -> str:
        """Return the name of a known body that follows the same path, or nothing."""
        names = self.result.outcome.names.known
        if self.number - 1 in names:
            return names[self.number - 1]
        found: set[str] | None = None
        for mjd in np.quantile(self.times, [0.5, 0, 1]).tolist():
            there = {world.name for world in bodies_near(*self.place(mjd), mjd, SAME)}
            found = there if found is None else found & there
            if not found:
                return ""
        return min(found or {""})

    def parts(self) -> tuple[Row, ...]:
        """Return the images that have found the candidate, divided in different ways."""
        path, rows = self.path(self.single.views), []
        for name, own in divisions(self.shown):
            found, expected = self.shown.part(own)
            if expected > 1:
                rows.append(
                    Row(name, found, expected, added(self.single, path, WIDE, own), 2 * WIDE)
                )
        return tuple(rows)

    def reasons(self, passing: list[tuple[str, NDArray[np.bool_]]]) -> tuple[Reason, ...]:
        """Return how much of the light each ordinary reason explains.

        `passing` are the known asteroids close to the path, and the images in which they are there.
        """
        views = self.single.views
        ra, dec = self.field.places(*self.path(views).T)
        touched = [("a known asteroid that passes", name, own) for name, own in passing]
        touched += self._stars(views, ra, dec)
        shares = disturbances(self.remains.exposures, ra, dec)
        for cause, share in zip(CAUSES, shares.T, strict=True):
            own: NDArray[np.bool_] = np.asarray(share > TOUCHED)
            if own.any() and cause is not STRANGE:
                number = int(np.count_nonzero(own))
                about = f"{number} image{'s' if number > 1 else ''}"
                touched.append((cause.name, about, own))
        return tuple(reasons(self.shown, touched))

    def _stars(
        self, views: Viewpoints, ra: Table, dec: Table
    ) -> list[tuple[str, str, NDArray[np.bool_]]]:
        """Return the star beside the path that can have left most light there."""
        stars = self.order.stars.field
        light = 10 ** (-0.4 * (stars.g - AB_ZERO))
        bright = stars[light > BRIGHTER * self.light]
        if not len(bright):
            return []
        north, west = self.field.offsets(*bright.seen_from(views))
        path = np.stack(self.field.offsets(ra, dec))
        away = np.hypot(north - path[0], west - path[1])
        near = away < BESIDE
        star = int(np.argmax((near * self.shown.weight).sum(axis=1)))
        if not near[star].any():
            return []
        about = f"magnitude {bright.g[star]:.1f}, {away[star].min():.0f}″ from the path"
        return [("the rest of a star beside the path", about, near[star])]

    def passing(self) -> list[tuple[str, NDArray[np.bool_]]]:
        """Return known asteroids that are on the path in its strongest moments."""
        found: dict[str, NDArray[np.bool_]] = {}
        for moment in self.shown.strongest(MOMENTS):
            mjd = float(self.times[moment].mean())
            for world in bodies_near(*self.place(mjd), mjd, PASSING):
                if world.magnitude is not None and self._too_faint(world.magnitude):
                    continue
                own = found.setdefault(world.name, np.zeros(len(self.times), bool))
                own |= moment
        return list(found.items())

    def _too_faint(self, magnitude: float) -> bool:
        """Whether an asteroid has much less light than the candidate."""
        return 10 ** (-0.4 * (magnitude - AB_ZERO)) < LEAST_PASSING * self.light

    def same_nights(self) -> Look | str:
        """Look for the candidate in ZTF's images of the same nights. Or return why not."""
        if self.candidate.dec < ztf.SOUTHEST:
            return "ZTF does not see this part of the sky"
        first, last = float(self.times.min()), float(self.times.max())
        listed = ztf.shots(self.place, first, last)
        unit = self.light / self.possible.light
        found = ztf.area(listed, self.place, unit)
        if found is None:
            late = last > today() - WAIT
            return "ZTF has no image of these nights" + (" that is public yet" if late else "")
        area, shown = found
        factors = ztf.factors(self.light, unit, self.possible.light)
        again = look(self.ground, self.possible, self.distances, [area], factors)
        if again is None:
            return "ZTF has no good image of this path"
        bands = ", ".join(
            f"{name} {sum(shot.band == band for shot in shown)}"
            for band, name in ztf.NAMES.items()
            if any(shot.band == band for shot in shown)
        )
        name = f"ZTF: {len(shown)} images ({bands})"
        picture = added(again.areas[0], again.paths[0], CLOSE)
        row = Row(name, again.found, again.usual, picture, 2 * CLOSE, again.chance[0])
        return Look(
            "ZTF, another telescope, in the same nights", again.times, again.covered, (row,)
        )

    def other_visits(self, listed: ImageList) -> list[OtherVisit]:
        """Return the other visits of SPHEREx that can show the candidate."""
        detectors = self.result.limits.get("detectors", (1, 2, 3))
        used = {exposure.name for exposure in self.remains.exposures}
        return other_visits(self.possible, listed, detectors, used)

    def load(self, visit: OtherVisit, number: int, listed: ImageList) -> Area | None:
        """Load a field of another visit. Nothing is returned if too few images show it."""
        detectors = self.result.limits.get("detectors", (1, 2, 3))
        part = visit.parts[number]
        middle = float(civil_time(self.possible.visit.mjd))
        try:
            wanted = order(part, visit, middle, listed, detectors)
            return maps(wanted, self.change).area(visit.when, part.field)[0] if wanted else None
        except NoStudyError as reason:
            if isinstance(reason.__cause__, ArchiveError):
                raise reason.__cause__ from reason
            return None

    def look_again(self, areas: list[Area]) -> Look | None:
        """Look for the candidate in all fields of other visits together."""
        factors = steady(self.signal)
        areas = [replace(area, dimmed=self.dimmed) for area in areas]
        again = look(self.ground, self.possible, self.distances, areas, factors)
        if again is None:
            return None
        names = list(dict.fromkeys(area.name for area in areas))
        rows = tuple(row for name in names if (row := self._visit_row(name, again)) is not None)
        return Look("SPHEREx, in other visits", again.times, again.covered, rows)

    def _visit_row(self, name: str, again: Again) -> Row | None:
        """Return the light in one visit, along the orbit that fits all of them best."""
        light = weight = 0.0
        sure, most, picture = [], [], None
        for area, path in zip(again.areas, again.paths, strict=True):
            if area.name != name:
                continue
            _, own, seen, _ = area.ground().along(np.nan_to_num(path, nan=1e6)[None])
            light, weight = light + float(own.sum()), weight + float(seen.sum())
            sure.append(seen)
            most.append(area.most)
            if picture is None or seen.sum() >= weight / 2:
                picture = added(area, path, WIDE)
        if weight <= 0 or picture is None:
            return None
        light_of_body = self.possible.light
        expected = float(signal_of(light_of_body, np.hstack(sure), np.concatenate(most))[0])
        found = light / np.sqrt(weight)
        return Row(f"SPHEREx, {name}", found, expected, picture, 2 * WIDE, again.chance[0])


class Patience:
    """Asks an archive again after a pause. A short fault must not end an hour of work."""

    def __init__(self, say: Say) -> None:
        """Begin with all pauses. `say` tells the user that one begins."""
        self._say, self._pauses = say, iter(PAUSES)

    def __call__[Result_](self, ask: Callable[[], Result_]) -> Result_:
        """Return the answer, or raise the last ArchiveError if no pause is left."""
        while True:
            try:
                return ask()
            except ArchiveError:
                pause = next(self._pauses, None)
                if pause is None:
                    raise
                self._say(f"No answer. The same question again in {pause:.0f} s")
                time.sleep(pause)


def inquire(
    result: Result,
    number: int,
    listed: ImageList | None,
    say: Say,
    *,
    fields: int = FIELDS,
    every: bool = False,
    hidden: Collection[str] = (),
    remains: Remains | None = None,
    change: Change | None = None,
) -> Evidence:
    """Collect the evidence for a candidate.

    Parameters
    ----------
    result
        A stored search.
    number
        Of its candidate, counted from 1.
    listed
        All images of SPHEREx, or nothing if the list is not there.
    say
        Tells the user what happens.
    fields
        How many fields of other visits are loaded at most.
    every
        Whether to look everywhere, also if the answer is already clear.
    hidden
        What is not asked, for tests: `NAMES` or `NIGHTS`.
    remains, change
        As for `Inquiry`.
    """
    inquiry = Inquiry(result, number, remains, change)
    outcome, signal = result.outcome, inquiry.candidate.signal
    skipped, known, passing = [], "", []
    patient, complete = Patience(say), True
    if NAMES not in hidden:
        try:
            known = patient(inquiry.known)
            passing = [] if known else patient(inquiry.passing)
        except ArchiveError as problem:
            complete = False
            skipped.append(f"{problem}, so passing asteroids are not known")
    parts, why = inquiry.parts(), inquiry.reasons(passing)

    def so_far(looks: list[Look]) -> Evidence:
        return Evidence(
            code=result.code,
            number=number,
            candidate=inquiry.candidate,
            when=outcome.when,
            size=outcome.field.size,
            false=max(outcome.chance.expected(signal), outcome.chance(signal)),
            known=known,
            looks=tuple(looks),
            skipped=tuple(skipped),
            complete=complete,
            again=inquiry.signal,
            dimmed=inquiry.dimmed,
            parts=parts,
            reasons=why,
            fields=fields,
            every=every,
            made=now(),
            software=software_versions(),
        )

    def clear(looks: list[Look]) -> bool:
        return not every and so_far(looks).answer is not Answer.UNDECIDED

    looks: list[Look] = []
    if clear(looks):
        return so_far(looks)
    if NIGHTS in hidden:
        nights: Look | str = "ZTF"
    else:
        say("Looking at images of ZTF from the same nights. Its archive can need some minutes")
        try:
            nights = patient(inquiry.same_nights)
        except ArchiveError as problem:
            complete, nights = False, f"ZTF could not be asked: {problem}"
    if isinstance(nights, Look):
        looks.append(nights)
    else:
        skipped.append(nights)
    if clear(looks):
        return so_far(looks)
    if listed is None:
        complete = False
        skipped.append("the other visits of SPHEREx are not known without the list of all images")
        return so_far(looks)

    visits = inquiry.other_visits(listed)
    if not visits:
        skipped.append("SPHEREx has not seen this place in another visit yet")
    areas: list[Area] = []
    left, before = fields, list(looks)
    for visit in visits:
        for k in range(min(len(visit.parts), left)):
            say(f"Looking at the visit of {visit.when}, field {k + 1} of {len(visit.parts)}")
            try:
                area = patient(partial(inquiry.load, visit, k, listed))
            except ArchiveError:
                missed = f"no connection, so the visit of {visit.when} is not complete"
                skipped += [missed] if complete or missed not in skipped else []
                complete = False
                continue
            except MemoryError:  # Millions of stars. Another question would not change it.
                crowded = (
                    f"a field of the visit of {visit.when} has too many stars for this computer's "
                    "memory"
                )
                skipped += [crowded] if crowded not in skipped else []
                area = None
            left -= 1
            if area is not None:
                areas.append(area)
        again = inquiry.look_again(areas) if areas else None
        looks = [*before, again] if again else before
        if clear(looks) or left <= 0:
            break
    needed = sum(len(visit.parts) for visit in visits)
    if needed > fields and not clear(looks):
        skipped.append(
            f"the places in all other visits need {needed} fields, and {fields - left} were loaded"
        )
    return so_far(looks)
