"""Which known bodies test the complete search, and in which visits.

Nobody chooses them. Every body that JPL knows is searched in every visit that fulfils one rule, and
whatever is left out has a reason that everybody can read. A list made by hand would hold the famous
ones, and they are so bright that they are always found.
"""

import json
import re
import zlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from faintpath.archive import ArchiveError, ask
from faintpath.image_index import ImageList
from faintpath.motion import Viewpoints, dynamical_time, earth
from faintpath.options import DIGITS
from faintpath.results import Say
from faintpath.square import SquareField
from faintpath.visits import days, visits
from faintpath.worlds import FAR_CLASSES, World, known_world

LISTED = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"

FAINTEST = 21.0
"""V magnitude that JPL expects. Fainter bodies are hardly ever found in one visit."""
NEAREST = 30.5
"""Distance from the Sun and from us in AU. The search begins at 30 AU."""
FEWEST = 10
"""Images of a visit that show the body."""
DETECTORS = 1, 2, 3
"""That a search uses."""
FINISHED = 14.0
"""Days without a new image after which a visit is over."""
UNSURE = 5.0
"""Uncertainty of the place of a body in arcseconds (1 σ). With more, nobody could tell whether a
candidate is the body."""
MARGIN = 0.2
"""Magnitudes by which the brightness from the orbit alone can be wrong."""
SIZE = 8.0
"""Side length of the searched fields in arcminutes."""
MOVED = 90.0
"""The body is up to this many arcseconds away from the middle of the field, in each direction."""
TURN = 0.9856076686
"""Degrees per day of a body at 1 AU."""


@dataclass(frozen=True)
class Body:
    """A body in JPL's list."""

    number: str
    """Its number, or its designation if it has none."""
    brightness: float
    """The absolute magnitude H."""


@dataclass(frozen=True)
class Appearance:
    """One visit that shows a known body."""

    number: str
    name: str
    first: float
    """When the first image was taken, MJD."""
    last: float
    middle: float
    """Average time of the images. Brightness, distances and the searched field are for this moment."""
    images: int
    magnitude: float
    """V from H and both distances. The angle to the Sun is left out: it
    makes bodies at this distance up to 0.2 mag fainter."""
    sun: float
    """Distance from the Sun in AU."""
    distance: float
    """Distance from us."""
    unsure: float | None
    """How far the body can be from its path in arcseconds (1 σ), if JPL knows it."""
    left_out: str = ""
    """Why this visit is not searched."""
    wanted: bool = False
    """Whether it still has to be searched."""

    @property
    def day(self) -> str:
        """The first day of the visit."""
        return days(self.first, self.last)[:10]

    @property
    def key(self) -> str:
        """A name for files."""
        return f"{re.sub(r'[^a-z0-9]+', '-', self.number.lower())}-{self.day}"


def bodies(mjd: float) -> tuple[list[Body], int]:
    """Return the bodies beyond 30 AU that can be bright enough at some moment.

    The second number is how many cannot be judged, because JPL knows no brightness.
    """
    question = {
        "fields": "pdes,H,a,e,ma,epoch",
        "sb-class": FAR_CLASSES,
        "sb-cdata": '{"AND":["ad|GT|30"]}',
    }
    status, _, data = ask(LISTED, fields=question, patience=90)
    try:
        lines = json.loads(data)["data"] if status == 200 else []
    except (ValueError, KeyError):
        lines = []
    if not lines:
        raise ArchiveError(f"JPL's list of bodies failed with status {status}")
    known = [line for line in lines if line[1] is not None]
    bright, size, shape, angle, moment = np.array([line[1:] for line in known], float).T
    turned = np.radians(angle + (mjd + 2400000.5 - moment) * TURN / size**1.5) % (2 * np.pi)
    sun = size * (1 - shape * np.cos(_around(turned, shape)))
    near = (sun > NEAREST - 1) & (bright + 10 * np.log10(sun) < FAINTEST + MARGIN)
    found = [
        Body(line[0], h) for line, h, use in zip(known, bright.tolist(), near, strict=True) if use
    ]
    return found, len(lines) - len(known)


def _around(turned: NDArray[np.float64], shape: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solve Kepler's equation. From half a turn on, Newton's steps cannot go wrong."""
    angle = np.full(len(turned), np.pi)
    for _ in range(60):
        angle -= (angle - shape * np.sin(angle) - turned) / (1 - shape * np.cos(angle))
    return angle


def path_of(number: str, images: ImageList) -> World:
    """Return the path of a body during all images."""
    times = images.exposures["mjd"]
    return known_world(number, dynamical_time(np.array([times.min(), times.max() + 1])))


def appearances(body: Body, images: ImageList) -> list[Appearance]:
    """Return all visits that show a body, or nothing if it is always too faint or too near."""
    world = path_of(body.number, images)

    def places(mjd: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        moments = dynamical_time(mjd)
        ra, dec, _ = world.seen_from(Viewpoints(moments, earth(moments)))
        return ra, dec

    shown = images.entries(images.follow(places, detectors=DETECTORS))
    times = np.array([entry.mjd for entry in shown])
    newest = float(images.exposures["mjd"].max())
    found = []
    for part in visits(times):
        first, last = times[part[[0, -1]]].tolist()
        middle = float(times[part].mean())
        moment = dynamical_time(np.array([middle]))
        view = Viewpoints(moment, earth(moment))
        sun = float(np.interp(moment, world.mjd, np.linalg.norm(world.place, axis=1))[0])
        distance = float(world.seen_from(view)[2][0])
        unsure = float(world.uncertainty(view)[0])
        one = Appearance(
            number=body.number,
            name=world.name,
            first=first,
            last=last,
            middle=middle,
            images=len(part),
            magnitude=float(body.brightness + 5 * np.log10(sun * distance)),
            sun=sun,
            distance=distance,
            unsure=None if np.isnan(unsure) else unsure,
        )
        found.append(replace(one, left_out=_reason(one, newest)))
    if all(one.magnitude > FAINTEST or min(one.sun, one.distance) < NEAREST for one in found):
        return []
    return found


def _reason(one: Appearance, newest: float) -> str:
    """Return why a visit is not searched, or nothing."""
    if min(one.sun, one.distance) < NEAREST:
        return f"nearer than {NEAREST:g} AU"
    if one.magnitude > FAINTEST:
        return f"fainter than V {FAINTEST:g}"
    if one.images < FEWEST:
        return f"only {one.images} image{'s' * (one.images > 1)}"
    if one.last > newest - FINISHED:
        return "this visit is not finished"
    if one.unsure is not None and one.unsure > UNSURE:
        return f"its place is uncertain by {one.unsure:.0f}″"
    return ""


@dataclass(frozen=True)
class Plan:
    """All visits that show the known bodies, those that are searched and those that are not."""

    images: str
    """Date of the list of images."""
    dark: int
    """Bodies without any known brightness."""
    visits: tuple[Appearance, ...]

    @classmethod
    def made(cls, images: ImageList, say: Say) -> Self:
        """Ask JPL for all bodies and find their visits."""
        listed, dark = bodies(float(np.median(images.exposures["mjd"])))
        found = []
        for body in listed:  # JPL wants one question at a time
            found += appearances(body, images)
        count = len({one.number for one in found})
        say(f"{len(listed)} bodies can be bright enough, and {count} are")
        return cls(images.date, dark, tuple(sorted(found, key=lambda one: (one.number, one.first))))

    @property
    def searched(self) -> list[Appearance]:
        """The visits that fulfil the rule."""
        return [one for one in self.visits if not one.left_out]

    def write(self, path: Path) -> None:
        """Write the plan into a file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1, ensure_ascii=False) + "\n", "utf-8")

    @classmethod
    def read(cls, path: Path) -> Self:
        """Read a plan from its file."""
        numbers: dict[str, Any] = json.loads(path.read_text("utf-8"))
        found = tuple(Appearance(**one) for one in numbers.pop("visits"))
        return cls(**numbers, visits=found)

    def text(self) -> str:
        """Return how many visits are searched, and which ones are not."""
        searched = self.searched
        count = len({one.number for one in searched})
        lines = [f"{len(searched)} visits of {count} known bodies fulfil the rule."]
        left = [one for one in self.visits if one.left_out]
        lines += [f"  not {one.name}, {one.day}: {one.left_out}" for one in left]
        if self.dark:
            lines.append(f"JPL knows no brightness of {self.dark} other bodies.")
        return "\n".join(lines)


def question(one: Appearance, world: World, images: ImageList) -> list[str]:
    """Return what a user would type to search one visit without knowing the body.

    The middle of the field is beside the body, in a direction and distance that come from chance,
    but are always the same for this visit.
    """
    chance = np.random.default_rng(zlib.crc32(f"{one.number} {one.day}".encode()))
    north, west = chance.uniform(-MOVED, MOVED, (2, 1))
    moment = dynamical_time(np.array([one.middle]))
    ra, dec, _ = world.seen_from(Viewpoints(moment, earth(moment)))
    (ra,), (dec,) = SquareField(ra[0], dec[0], 0).places(north, west)
    ra, dec = round(float(ra), DIGITS), round(float(dec), DIGITS)
    field = SquareField(ra, dec, SIZE * 60)
    entries = images.entries(images.find(field, detectors=DETECTORS))
    number = _same_visit([entry.mjd for entry in entries], one)
    return [f"{ra:.{DIGITS}f}", f"{dec:+.{DIGITS}f}", "--size", f"{SIZE:g}", "--visit", f"{number}"]


def _same_visit(times: Sequence[float], one: Appearance) -> int:
    """Return the number that the visit of a body has among all visits of the field around it."""
    ends = [np.array(times)[part[[0, -1]]] for part in visits(times)]
    apart = [abs(end - np.array([one.first, one.last])).max() for end in ends]
    return int(np.argmin(apart)) + 1
