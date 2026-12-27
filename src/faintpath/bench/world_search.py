"""Search one visit that shows a known body, and measure what the body itself looks like there.

The search is the one that everybody uses, for a position, and does not know about the body. Only
its result is compared with the path from JPL. The light along that path is measured with the same
images. In the other visits of the body it tells how likely the body is found.
"""

import argparse
import json
import zipfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates

from faintpath import results, search
from faintpath.bench.worlds import Appearance
from faintpath.engine import Candidate
from faintpath.limits import light_of_a_unit
from faintpath.motion import Viewpoints, directions, dynamical_time, earth, sky
from faintpath.options import with_minus
from faintpath.orbit_search import MOST, SAME, Maps, limit
from faintpath.outcome import Outcome, plain
from faintpath.planting import Places, plant
from faintpath.results import Result
from faintpath.square import SquareField
from faintpath.stack import STEP
from faintpath.study import Study, plan
from faintpath.trial import shows
from faintpath.worlds import World

type Table = NDArray[np.float64]

BODY = "known-body.json"
"""File inside a stored result."""
PLANTED = 27.0
"""Light in µJy of a body that is planted to see how much of it the model of the sky takes away. This
is V 20.3, close to what can just be found."""
BESIDE, FAR, EVERY = 25.0, 120.0, 10.0
"""The noise is measured on paths that lie from 25″ to 120″ beside the body, one for each 10″."""
LEAST = 0.5
"""Such a path counts if it has this share of the usual weight."""


@dataclass(frozen=True)
class Truth:
    """What a known body looks like in one search."""

    appearance: Appearance
    command: str
    """What a user types for the same search."""
    shown: int
    """How many of the searched images show the body."""
    light: float
    """In µJy, as the brightness V of a body that reflects all colours equally."""
    error: float
    signal: float
    """In σ, along the known path."""
    hidden: float
    """Share of the usual weight that is missing along the path, most often because of a star."""
    away: tuple[float, ...]
    """How far each candidate is from the body in the middle of the visit, in arcseconds."""
    same: tuple[bool, ...]
    """Whether most of the light of each candidate comes from the body. With a wrong orbit it can still
    be far away in the middle of the visit."""

    @property
    def found(self) -> int | None:
        """The number of the candidate that is the body, or None."""
        near = [k for k, away in enumerate(self.away) if away < SAME]
        return near[0] if near else None


class AlongPath:
    """Measures the light along a known path while a search runs, and knows it again afterwards."""

    def __init__(self, world: World) -> None:
        """Remember whose path it is."""
        self.world = world
        self.shown = 0
        self.light = self.error = self.signal = np.nan
        self.hidden = 1.0
        self._study: tuple[SquareField, Viewpoints, Maps, Table] | None = None

    def __call__(self, study: Study, light: Maps, weight: Maps) -> None:
        """Measure the body in what remains without the fixed sky."""
        images = study.searched
        views = Viewpoints.of(images)
        ra, dec, distance = self.world.seen_from(views)
        places = [Places.of(e, ra[k : k + 1], dec[k : k + 1]) for k, e in enumerate(images)]
        self.shown = sum(bool(place.shown[0]) for place in places)
        planted = PLANTED * light_of_a_unit(places, distance[:1])[0]
        more = study.sky.for_search(plant(images, places, list(planted)))[0] - light

        path = np.stack(study.field.offsets(ra, dec), axis=-1)[None]
        self._study = study.field, views, light, path
        beside = path + _beside()[:, None]
        # As in the search, a single image cannot make a signal alone.
        calm = limit(light, weight, MOST)
        own, sure = _along(calm, path, 3)[0], _along(weight, path, 1)[0]
        others, usual = _along(calm, beside, 3), _along(weight, beside, 1)
        total = usual.sum(axis=1)
        middle = float(np.median(total))
        if sure.sum() <= 0 or middle <= 0:
            return
        clear = total > LEAST * middle
        signals = others[clear].sum(axis=1) / np.sqrt(total[clear])
        noise = 1.4826 * float(np.median(np.abs(signals)))
        self.signal = float(own.sum() / np.sqrt(sure.sum())) / noise
        self.hidden = max(0.0, 1 - float(sure.sum()) / middle)
        # Each image counts by how much light of the body is left in it.
        left = np.divide(_along(more, path, 3)[0], sure, out=np.zeros(len(sure)), where=sure > 0)
        strength = float(np.sum(left**2 * sure))
        if strength > 0:
            own = _along(light, path, 3)[0]
            self.light = PLANTED * float(np.sum(left * own)) / strength
            self.error = PLANTED * noise / float(np.sqrt(strength))

    def same(self, found: Sequence[Candidate]) -> tuple[bool, ...]:
        """Return for each candidate whether most of its light comes from the body."""
        if self._study is None or not found:
            return (False,) * len(found)
        field, views, light, path = self._study
        ways = np.array([np.stack(_seen(one, field, views), axis=-1) for one in found])
        return tuple(shows(light, ways, path)[:, 0].tolist())


def _seen(one: Candidate, field: SquareField, views: Viewpoints) -> tuple[Table, Table]:
    """Return how far north and west of the middle of the field a candidate is in each image.

    During one visit it moves in a straight line.
    """
    moment = dynamical_time(np.array([one.mjd]))
    here, there = directions([one.ra, one.ra + 90], [one.dec, 0.0])
    ways = np.array([there, np.cross(here, there)])
    speed = np.radians(np.array(one.motion or (0, 0)) / 3600) @ ways
    place = earth(moment) + one.distance * (here + speed * (views.mjd - moment)[:, None])
    return field.offsets(*sky(place - views.place))


def _beside() -> Table:
    """Return the steps to the paths that show the noise, north and west in arcseconds."""
    steps = np.arange(-FAR, FAR + 1, EVERY)
    every = np.array([(north, west) for north in steps for west in steps])
    return every[np.hypot(*every.T) > BESIDE]


def _along(maps: Maps, paths: Table, order: int) -> Table:
    """Return the values of the maps along some paths, a row for each path. Outside it is 0.

    `order` is the degree of the curves between the points of the raster.
    """
    at = paths / STEP + maps.shape[1] // 2
    return np.stack(
        [map_coordinates(one.astype(float), at[:, k].T, order=order) for k, one in enumerate(maps)],
        axis=1,
    )


def examine(one: Appearance, world: World, question: list[str]) -> tuple[Result, Truth]:
    """Search one visit.

    Parameters
    ----------
    one
        The visit and the body.
    world
        The path of the body.
    question
        What a user types behind ``faintpath search``.
    """
    parser = argparse.ArgumentParser()
    search.add_to(parser.add_subparsers())
    options = parser.parse_args(with_minus(["search", *question]))
    along = AlongPath(world)
    wish = search.Wish(options.distances, options.planets)
    result = search.calculate(plan(options), wish, along)
    truth = Truth(
        appearance=one,
        command=" ".join(["faintpath search", *question]),
        shown=along.shown,
        light=along.light,
        error=along.error,
        signal=along.signal,
        hidden=along.hidden,
        away=distances(result.outcome, world),
        same=along.same(result.outcome.candidates),
    )
    return result, truth


def distances(outcome: Outcome, world: World) -> tuple[float, ...]:
    """Return how far the candidates are from a body, in arcseconds."""
    found = []
    for candidate in outcome.candidates:
        moment = dynamical_time(np.array([candidate.mjd]))
        ra, dec, _ = world.seen_from(Viewpoints(moment, earth(moment)))
        away = SquareField(candidate.ra, candidate.dec, 0).offsets(ra, dec)
        found.append(float(np.hypot(*away)[0]))
    return tuple(found)


def store(path: Path, result: Result, truth: Truth) -> None:
    """Write a search with everything about the body into one file."""
    text = json.dumps(plain(asdict(truth)), indent=1, ensure_ascii=False)
    results.write(path, {**result.files(), BODY: text.encode()})


def read(path: Path) -> tuple[Result, Truth]:
    """Read a stored search of a known body."""
    try:
        numbers = json.loads(results.content(path, BODY))
        values = {
            k: np.nan if numbers[k] is None else numbers[k] for k in ("light", "error", "signal")
        }
        truth = Truth(
            **numbers
            | values
            | {
                "appearance": Appearance(**numbers["appearance"]),
                "away": tuple(numbers["away"]),
                "same": tuple(numbers["same"]),
            }
        )
    except (KeyError, TypeError, ValueError, zipfile.BadZipFile) as problem:
        raise results.ResultError(f"{path} is no search of a known body: {problem!r}") from problem
    return results.read(path), truth
