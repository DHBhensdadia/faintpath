"""Test a search engine in one field."""

from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from faintpath.bench import sharing
from faintpath.bench.fields import FIELD_SIZE, FieldPlan, KnownObject, load_field
from faintpath.bench.planets import PIXEL, POPULATIONS, Planets, draw, earth, observer, plant
from faintpath.bench.scores import Answers, FieldResult
from faintpath.engine import Candidate, Engine, Search
from faintpath.exposure import Exposure
from faintpath.measurement import Recipe
from faintpath.motion import Viewpoints
from faintpath.reorder import in_other_order
from faintpath.square import SquareField

TOGETHER = 5
"""Planets in one trial."""
NEAR = 2.5 * PIXEL
"""A candidate this close to the true place counts as the planet, in arcseconds."""
MASK = 3
"""Pixels hidden on each side of a known object."""
BORDER = 24 * PIXEL
"""Planets keep half of this distance from the border of the field."""


@dataclass(frozen=True)
class Size:
    """How much is tested. The numbers of planets are for each population."""

    empty: int = 200
    planets: int = 2000


FULL = Size()
QUICK = Size(empty=40, planets=200)
"""For a first look. The uncertainties are about three times larger."""


def separation(candidate: Candidate, ra: float, dec: float) -> float:
    """Return the distance of a candidate from a place in arcseconds."""
    across = (candidate.ra - ra + 180) % 360 - 180
    return 3600 * float(np.hypot(across * np.cos(np.radians(dec)), candidate.dec - dec))


def place_of(known: KnownObject, mjd: float) -> tuple[float, float]:
    """Return where a known object was."""
    times, ras, decs = np.array(known.path).T
    return float(np.interp(mjd, times, ras)), float(np.interp(mjd, times, decs))


def hide(known: Sequence[KnownObject], exposure: Exposure) -> Exposure:
    """Return an image without the pixels that show a known object."""
    image = exposure.image.copy()
    for body in known:
        ra, dec = place_of(body, exposure.mjd)
        row, column = np.rint(exposure.pixel(np.array([ra]), np.array([dec]))[0]).astype(int)
        rows = slice(max(0, row - MASK), max(0, row + MASK + 1))
        image[rows, max(0, column - MASK) : max(0, column + MASK + 1)] = np.nan
    return replace(exposure, image=image)


@dataclass(frozen=True)
class Trials:
    """A prepared engine and all planets of one field, for one process."""

    search: Search
    searched: list[Exposure]
    observers: list[NDArray[np.float64]]
    planets: dict[str, Planets]

    def empty(self, seed: int) -> float:
        """Search with the visit in another order, so that everything that is found is false."""
        views = Viewpoints(np.array([e.mjd for e in self.searched]), np.array(self.observers))
        mjds = in_other_order(views, seed).mjd.tolist()
        other = [replace(e, mjd=mjd) for e, mjd in zip(self.searched, mjds, strict=True)]
        return max((c.signal for c in self.search(other)), default=0.0)

    def planted(self, population: str, trial: int) -> list[float]:
        """Plant a few planets, search, and return the signal at the place of each."""
        planets = self.planets[population][trial * TOGETHER : (trial + 1) * TOGETHER]
        candidates = self.search(plant(planets, self.searched, self.observers))
        signals = [0.0] * TOGETHER
        for candidate in candidates:
            ras, decs = planets.seen_from(earth(candidate.mjd), candidate.mjd)
            for k, (ra, dec) in enumerate(zip(ras.tolist(), decs.tolist(), strict=True)):
                if separation(candidate, ra, dec) < NEAR:
                    signals[k] = max(signals[k], candidate.signal)
        return signals


_trials: Trials


def _start(trials: Trials | Path) -> None:
    global _trials
    _trials = trials if isinstance(trials, Trials) else sharing.load(trials)


def _empty(seed: int) -> float:
    return _trials.empty(seed)


def _planted(job: tuple[str, int]) -> list[float]:
    return _trials.planted(*job)


@contextmanager
def _workers(trials: Trials, processes: int) -> Generator[Callable[..., list[Any]]]:
    """Provide a function that applies another one to many jobs, here or in other processes."""
    if processes == 1:
        _start(trials)
        yield lambda work, jobs: [work(job) for job in jobs]
        return
    with (
        sharing.shared(trials) as folder,
        ProcessPoolExecutor(processes, initializer=_start, initargs=(folder,)) as pool,
    ):
        yield lambda work, jobs: list(pool.map(work, jobs, chunksize=5))


def examine(
    engine: Engine,
    plan: FieldPlan,
    size: Size = FULL,
    *,
    processes: int = 8,
    report: Callable[[str], None] = lambda _: None,
) -> FieldResult:
    """Measure how faint a planet an engine finds in one field.

    1. The engine studies the images. Known objects are hidden.
    2. It searches many times with the visit in another order. The level that only 5 % of these empty
       searches reach decides from now on what counts as found.
    3. It searches the real images. What is above the level is a false candidate, because nothing
       is known there.
    4. It searches images with planted planets. It is not told that they are planted.
    5. It searches once more for the known objects, which are now visible.
    """
    exposures = load_field(plan)
    field = SquareField(plan.ra, plan.dec, FIELD_SIZE)
    visible = [e for e in exposures if plan.searched(e)]
    others = [e for e in exposures if not plan.searched(e)]
    searched = [hide(plan.known, e) for e in visible]
    middle = float(np.mean([e.mjd for e in searched]))
    planets = {
        population: draw(
            population,
            size.planets,
            seed=0,
            ra=plan.ra,
            dec=plan.dec,
            size=FIELD_SIZE - BORDER,
            mjd=middle,
            together=TOGETHER,
        )
        for population in POPULATIONS
    }
    report("preparing")
    search = engine.prepare(field, searched, others)
    trials = Trials(search, searched, [observer(e) for e in searched], planets)
    jobs = [(p, k) for p in POPULATIONS for k in range(size.planets // TOGETHER)]
    with _workers(trials, processes) as each:
        report("empty searches")
        empty = np.round(each(_empty, range(size.empty)), 3)
        report("planted planets")
        signals = np.round(each(_planted, jobs), 3)

    answers = {}
    for p, part in zip(POPULATIONS, np.split(signals, len(POPULATIONS)), strict=True):
        answers[p] = Answers(np.round(planets[p].magnitude, 3).reshape(-1, TOGETHER), part)
    level = np.quantile(empty, 0.95)
    known = {}
    if plan.known:
        found = engine.prepare(field, visible, others)(visible)
        for body in plan.known:
            away = [(separation(c, *place_of(body, c.mjd)), c.signal) for c in found]
            near = [(signal, a) for a, signal in away if a < NEAR and signal > level]
            signal, distance = max(near, default=(0.0, 0.0))
            known[body.name] = round(signal, 3), round(distance, 2)
    settings = {
        "engine": repr(engine),
        "empty": size.empty,
        "planets": size.planets,
        "near": NEAR,
        "populations": POPULATIONS,
    }
    return FieldResult(
        engine=engine.name,
        field=plan.name,
        empty=empty,
        answers=answers,
        false_candidates=tuple(round(c.signal, 3) for c in search(searched) if c.signal > level),
        known=known,
        recipe=Recipe.now("bench", settings, plan.images),
    )
