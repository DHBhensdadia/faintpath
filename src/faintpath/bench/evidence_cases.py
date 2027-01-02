"""Test the evidence for candidates with cases whose truth is known.

There are three kinds. Known bodies: the page is not told their names. Chance signals: the strongest
signals of a search that are no known body, and so weak that chance explains them well. Planted bodies:
they move on exact orbits, and are put into the pixels of the visit in which they are searched and of
all other visits. They stand for worlds that no other telescope can see, so ZTF is not asked.
"""

import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from faintpath.archive import ArchiveError
from faintpath.bench.planets import draw
from faintpath.elsewhere import Remains
from faintpath.evidence import Evidence
from faintpath.exposure import Exposure
from faintpath.image_index import ImageList
from faintpath.inquiry import NAMES, NIGHTS, GoneError, inquire, searched_again
from faintpath.limits import light_of_a_unit
from faintpath.motion import Orbits, Viewpoints, dynamical_time, earth
from faintpath.orbit_search import EDGE, SAME, OrbitSearch
from faintpath.outcome import Names, Outcome
from faintpath.planting import Places, plant
from faintpath.results import Result, read
from faintpath.search import order_of, recognise
from faintpath.square import SquareField
from faintpath.stack import STEP
from faintpath.study import NoStudyError, Study, studies
from faintpath.subtraction import candidates

type Table = NDArray[np.float64]
type Say = Callable[[str], None]

KNOWN, CHANCE, PLANTED = "known", "chance", "planted"
WEAK = 0.5
"""A signal that fewer than this share of all empty searches show is tested."""
EACH = 2
"""In each of so many searches, a body is planted."""
STRENGTH = 6.5, 11.0
"""Signals of the planted bodies, in σ."""
AWAY = 80.0, 500.0
"""Their distances in AU."""
CHANGES = 0.14
"""How much brighter or fainter they are in each other visit (1 σ). This was measured for known worlds."""
TRIES = 8
"""Bodies that are planted until the search finds one."""
LIGHT = 27.0
"""Light in µJy of a body that is planted first, to see how much of it is left."""
HALF_A_VISIT = 40.0
"""Days. Images that are closer belong to the same visit."""
FIELDS = 4


@dataclass(frozen=True)
class Case:
    """A signal whose truth is known, and what the page says about it."""

    kind: str
    search: str
    """Name of the file with the search."""
    name: str
    """Of the body, or nothing."""
    evidence: Evidence
    planted: dict[str, float] | None = None
    """What was planted."""

    @property
    def key(self) -> str:
        """Name of the file for this case."""
        return f"{self.search}-{self.kind}-{self.evidence.number}"

    def numbers(self) -> dict[str, Any]:
        """Return everything for a JSON file, without the pictures."""
        numbers = self.evidence.numbers()
        for row in [*numbers["parts"], *(row for one in numbers["looks"] for row in one["rows"])]:
            row["picture"] = []
        values = {key: value for key, value in asdict(self).items() if key != "evidence"}
        return {**values, "evidence": numbers}

    @classmethod
    def of(cls, numbers: dict[str, Any]) -> "Case":
        """Return the case from what `numbers` has returned."""
        values: dict[str, Any] = {**numbers, "evidence": Evidence.of(numbers["evidence"])}
        return cls(**values)


@dataclass(frozen=True)
class Body:
    """A planted body."""

    orbit: Orbits
    light: float
    """In µJy, as the brightness V of a body that reflects all colours equally."""
    mjd: float
    """Middle of the visit in which it is searched, UTC."""
    seed: int

    def places(self, images: Sequence[Exposure]) -> list[Places]:
        """Return where it is in some images."""
        ra, dec = self.orbit.seen_from(Viewpoints.of(images))
        return [Places.of(e, ra[:, k], dec[:, k]) for k, e in enumerate(images)]

    def path(self, field: SquareField, views: Viewpoints) -> Table:
        """Return where it is in a field, in arcseconds north and west."""
        return np.stack(field.offsets(*self.orbit.seen_from(views)), axis=-1)

    def put_into(self, images: list[Exposure]) -> list[Exposure]:
        """Return the images with the body. In other visits it is a little brighter or fainter."""
        places = self.places(images)
        when = float(np.mean([image.mjd for image in images]))
        light = self.light
        if abs(when - self.mjd) > HALF_A_VISIT:
            random = np.random.default_rng([self.seed, round(when / HALF_A_VISIT)])
            light *= float(np.exp(random.normal(0, CHANGES)))
        distance = np.linalg.norm(self.orbit.place, axis=1)
        return plant(images, places, list(light * light_of_a_unit(places, distance)[0]))


def cases(path: Path, number: int, listed: ImageList, say: Say) -> Iterator[Case]:
    """Ask for the evidence of all signals of a search whose truth is known, and of a planted body.

    Parameters
    ----------
    path
        File with a stored search.
    number
        Of this search among all of them. It decides whether a body is planted.
    listed
        All images of SPHEREx.
    say
        Tells what happens.
    """
    result = read(path)
    outcome = result.outcome
    tested = [one for one in outcome.signals if outcome.chance(one.signal) < WEAK]
    # A known body can also be among the weak signals, for which nobody has asked yet.
    names = recognise(tested, outcome.field)
    if tested and not names.asked:
        raise ArchiveError("without JPL's list, known bodies would count as chance")
    wanted = number % EACH == 0
    if not tested and not wanted:
        return
    here = list(studies(order_of(result)))
    remains = _joined(here, [study.sky.for_search(study.searched) for study in here])
    found = _planted(result, number, here, remains) if wanted else None
    del here  # The models of the fixed sky need gigabytes, and the other visits need them, too.
    secret = replace(result, outcome=replace(outcome, names=Names({})))
    for k in range(len(tested)):
        kind = KNOWN if k in names.known else CHANCE
        say(f"{path.stem}: {kind} signal {k + 1}")
        try:
            evidence = inquire(
                secret,
                k + 1,
                listed,
                say,
                fields=FIELDS,
                every=True,
                hidden={NAMES},
                remains=remains,
            )
        except GoneError:
            say(f"{path.stem}: this version does not find signal {k + 1} any more")
            continue
        if not evidence.complete:
            raise ArchiveError(
                "an archive did not answer, so the page would look weaker than it is"
            )
        yield Case(kind, path.stem, names.known.get(k, ""), evidence)
    if found is None:
        return
    body, planted, left, k = found
    say(f"{path.stem}: planted body, found as signal {k + 1}")
    evidence = inquire(
        planted,
        k + 1,
        listed,
        say,
        fields=FIELDS,
        every=True,
        hidden={NAMES, NIGHTS},
        remains=left,
        change=body.put_into,
    )
    about = {
        "distance": float(np.linalg.norm(body.orbit.place - earth(body.orbit.mjd))),
        "light": body.light,
        "seed": float(body.seed),
    }
    yield Case(PLANTED, path.stem, "", evidence, about)


def _joined(here: Sequence[Study], maps: Sequence[tuple[Table, Table]]) -> Remains:
    light, weight = (np.concatenate(part).astype(np.float32) for part in zip(*maps, strict=True))
    return Remains([image for study in here for image in study.searched], light, weight)


def _planted(
    result: Result, number: int, here: Sequence[Study], remains: Remains
) -> tuple[Body, Result, Remains, int] | None:
    """Plant bodies until the search finds one.

    Return the body, the result of the search with it, what is left of the images, and the number of
    its signal.
    """
    outcome, images = result.outcome, remains.exposures
    field, views = outcome.field, Viewpoints.of(images)
    middle = float(np.mean([image.mjd for image in images]))
    drawn = draw(
        "any-orbit",
        TRIES,
        number,
        ra=field.ra,
        dec=field.dec,
        size=field.size - 2 * EDGE - 20,
        mjd=middle,
        distances=AWAY,
        together=1,
    )
    noise = searched_again(remains, field, outcome.distances).noise
    strength = noise * np.random.default_rng(number).uniform(*STRENGTH, TRIES)
    search = OrbitSearch(field, STEP, *outcome.distances, os.process_cpu_count() or 1)
    moment = float(dynamical_time(middle))
    for k in range(TRIES):
        orbit = Orbits(moment, drawn.position[k : k + 1], drawn.velocity[k : k + 1])
        first = Body(orbit, LIGHT, middle, number)
        more = _joined(here, [s.sky.for_search(first.put_into(s.searched)) for s in here]).light
        more -= remains.light
        path = first.path(field, views)
        single = replace(remains, light=more).area("planted", field)[0]
        _, left, weight, _ = single.ground().along(_moments(path, views, single.views))
        if left.sum() <= 0:
            continue
        factor = float(strength[k] * np.sqrt(weight.sum()) / left.sum())
        light = remains.light + np.float32(factor) * more
        found = search(light, remains.weight, views, remains.detectors)
        signals = tuple(candidates(found, images))
        body = replace(first, light=LIGHT * factor)
        planted = replace(outcome, signals=signals, names=Names({}))
        own = _own(planted, body)
        if own is not None:
            return body, replace(result, outcome=planted), replace(remains, light=light), own
    return None


def _moments(path: Table, every: Viewpoints, moments: Viewpoints) -> Table:
    """Return the places at the moments of the joined images."""
    nearest = np.abs(every.mjd[:, None] - moments.mjd).argmin(axis=0)
    return path[:, nearest]


def _own(outcome: Outcome, body: Body) -> int | None:
    """Return the number of the candidate that is the body, or nothing if it was not found."""
    for k, candidate in enumerate(outcome.candidates):
        moment = np.atleast_1d(dynamical_time(candidate.mjd))
        away = body.path(
            SquareField(candidate.ra, candidate.dec, 0), Viewpoints(moment, earth(moment))
        )
        if np.hypot(*away[0, 0]) < SAME:
            return k
    return None


def failures() -> tuple[type[Exception], ...]:
    """Return what can go wrong in one search without stopping the others."""
    return ArchiveError, MemoryError, NoStudyError, ValueError
