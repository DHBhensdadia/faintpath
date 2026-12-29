"""Find what a text means: a place in the sky, a star in motion, or a world on its orbit.

A text is first read as a position. Then the book of names is asked, which needs no internet, and
then the services of JPL, Wikidata and others. Nothing is guessed: if a name has several meanings, or
only similar names exist, they are listed.
"""

import re
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from faintpath.archive import ArchiveError
from faintpath.motion import Viewpoints, directions, dynamical_time, earth
from faintpath.names import Entry, Known, SmallBody, book, key
from faintpath.positions import Position, read_position
from faintpath.services import FAST, PLANET, from_gaia, look_up
from faintpath.square import SquareField
from faintpath.stars import Stars, star
from faintpath.worlds import UnknownWorldError, World, identify, known_world

START = 60796.0
"""The first images are from May 2025 (MJD)."""
AHEAD = 60.0
"""Days after today for which paths are stored."""
SURE = 3.0
"""Uncertainties are given for this many σ. The target is inside in more than 98 % of all cases."""
SAME = 10.0
"""Objects with the same name that are closer together than this many arcseconds are one object."""
NEAR = 10.0
"""Arcseconds between a typed place and the path of a star that is recognised there."""
YEARS = 1950.0, 2030.0
"""Years for which old and new places of fast stars are recognised."""
SHIFTED = 1.0
"""Arcseconds. A star that was this far away from its place today gets a hint."""

PLANETS = "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"
NEVER = "sun", "mercury", "venus", "earth", "moon"
"""SPHEREx looks away from the Sun and from the Earth."""
SEARCHED = "planet x", "planet nine", "planet 9", "planet ten", "planet y"
CATEGORIES = {
    "asteroid": "minor planet",
    "minor planet": "minor planet",
    "dwarf planet": "minor planet",
    "comet": "comet",
    "star": "star",
    "brown dwarf": "cold dwarf",
    "galaxy": "galaxy",
    "nebula": "nebula",
}
"""Words in front of a name that tell which object is meant, and the kind in the book."""
QUALITY = "Gaia DR3", "Hipparcos", "UltracoolSheet", "the Exoplanet Archive", "Wikidata"
"""Sources of the book, the most exact one first."""
MANY = "can be several objects"
SYSTEM = "{name} has no entry of its own. This is the whole system {system}."
SMALL = re.compile(r"\d*[CPDXAI](?:/.*)?")
"""Designations of comets and of visitors from other stars."""


class TargetError(ValueError):
    """The text does not lead to one target. The message says why, and what to type instead."""


@dataclass(frozen=True)
class Target:
    """Something in the sky that images can show."""

    name: str
    """What to type to get it again."""
    kind: str
    source: str
    """Where its place comes from, or how a typed position was understood."""
    body: Stars | World
    """One star or one world. A place that never moves is a star without motion."""
    exactness: float = 0.0
    """Uncertainty of a fixed place in arcseconds."""
    drift: float = 0.0
    """Uncertainty of the motion of a star in milliarcseconds per year (1 σ)."""
    hints: tuple[str, ...] = ()
    also: str = ""
    """Its most usual name, if this is another one."""
    """What the user should know, one sentence each."""

    @property
    def moves(self) -> bool:
        """Whether it changes its place at all."""
        return isinstance(self.body, World) or self.speed > 0

    @property
    def speed(self) -> float:
        """Motion of a star in milliarcseconds per year, or 0 for a world."""
        if isinstance(self.body, World):
            return 0.0
        return float(np.hypot(self.body.motion_east[0], self.body.motion_north[0]))

    def places(self, mjd: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return right ascension and declination in degrees, seen from the centre of the Earth.

        SPHEREx is 7,000 km away from there. At a distance of 1 AU this is 10 arcseconds, and at
        100 AU only 0.1. `off_centre` gives this difference.

        Parameters
        ----------
        mjd
            Moments in UTC.
        """
        if isinstance(self.body, Stars) and not self.moves:
            count = np.size(mjd)
            return np.repeat(self.body.ra, count), np.repeat(self.body.dec, count)
        views = from_earth(mjd)
        if isinstance(self.body, World):
            return self.body.seen_from(views)[:2]
        ra, dec = self.body.seen_from(views)
        return ra[0], dec[0]

    def distances(self, mjd: ArrayLike) -> NDArray[np.float64] | None:
        """Return the distances of a world from the Earth in AU."""
        return self.body.seen_from(from_earth(mjd))[2] if isinstance(self.body, World) else None

    def uncertainty(self, mjd: ArrayLike) -> NDArray[np.float64]:
        """Return how far the target can be from its place, in arcseconds, or NaN if unknown.

        It grows with time, because no motion is known exactly.
        """
        views = from_earth(mjd)
        if isinstance(self.body, World):
            return SURE * self.body.uncertainty(views)
        years = np.abs((views.mjd - 51544.5) / 365.25 + 2000 - 2016)
        return np.hypot(self.exactness, SURE * self.drift / 1000 * years)


def from_earth(mjd: ArrayLike) -> Viewpoints:
    """Return the place of the Earth at some moments (MJD, UTC)."""
    moments = dynamical_time(np.atleast_1d(np.asarray(mjd, float)))
    return Viewpoints(moments, earth(moments))


def off_centre(distance: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the largest angle in arcseconds between the views from SPHEREx and from the Earth."""
    return np.degrees(7000 / (distance * 149_597_870.7)) * 3600


def today() -> float:
    """Return this moment (MJD, UTC)."""
    return time.time() / 86400 + 40587


def find_target(text: str) -> Target:
    """Return the only target that a text can mean.

    Raises
    ------
    TargetError
        If there is none, or more than one. A `PositionError` is raised for a position with a
        mistake, and an `ArchiveError` if a service that is needed does not answer.
    """
    text = " ".join(text.split())
    position = read_position(text)
    if position:
        return _place(position)
    if number := re.fullmatch(r"gaia ?(?:e?(dr[234]))? ?(\d{8,19})", text.casefold()):
        return _of_gaia(int(number[2]), (number[1] or "dr3").upper())
    if text.casefold() in NEVER:
        raise TargetError(f"SPHEREx never looks at the {text.capitalize()}.")
    if text.casefold() in SEARCHED:
        raise TargetError(
            f"Nobody knows where {text.title()} is, or whether it exists. To search a place for it, "
            f"type a position, for example 27.35 -0.157."
        )
    for planet in PLANETS:
        if text.casefold() == planet.casefold():
            return _world(planet, planet, "planet")

    word, name = _category(text)
    if body := _numbered(name):
        return body
    found = _in_the_book(name, word) or _with_another_ending(name)
    if found:
        return _one(name, found)
    system = _system(name)
    known = [entry for entry in _in_the_book(system, word) if isinstance(entry, Known)]
    if system and known:
        return _with(_one(system, known), SYSTEM.format(name=name, system=system))
    try:
        return _from_services(name)
    except TargetError as problem:
        if not system or MANY in str(problem):
            raise
        try:
            return _with(_from_services(system), SYSTEM.format(name=name, system=system))
        except TargetError:
            raise problem from None


def _system(name: str) -> str:
    """Return the name without the letter of a component or a planet, or nothing."""
    parts = re.fullmatch(r"(.*\d) ?[A-C][a-h]|(.*[\w)]) ?[A-D]|(.*\d[A-C]?) ?[b-h]", name)
    return next(filter(None, parts.groups()), "") if parts else ""


def _numbered(text: str) -> Target | None:
    """Return a world that is written with its number, like (136199) Eris or 81P/Wild 2.

    The number decides. The name has to fit, because one of them can have a typing error.
    """
    parts = re.fullmatch(r"\((\d+)\) ?(.*)|(\d{1,4}[PDI])/ ?(.+)", text)
    if not parts:
        return None
    number, rest = (parts[1], parts[2]) if parts[1] else (parts[3], parts[4])
    world = _of_jpl(number)
    known, words = (
        {key(word) for word in re.split(r"[ /()]+", text) if word} for text in (world.name, rest)
    )
    # Comets have the names of their discoverers, and "Wild 2" is the second one of Wild.
    if words <= known or any(re.search(r"[a-z]{3}", word) for word in words & known):
        return world
    try:
        same = _of_jpl(rest).name == world.name  # an older name, like 2002 MS4 for 307261 Mani
    except TargetError:
        same = False
    if not same:
        raise TargetError(f"The number says {world.name}, and the name {rest}. Type one of them.")
    return world


def _of_jpl(name: str) -> Target:
    official, kind, _, problems = _jpl(name)
    if official:
        return _world(name, official, kind)
    if problems:
        raise ArchiveError(problems[0])
    raise TargetError(f"JPL knows no body with the number {name}.")


def _with_another_ending(name: str) -> list[Entry]:
    """Return objects whose name is written a bit differently in another list.

    The infrared surveys have measured many stars more than once, so WISEP J173835.52+273258.9 is
    also WISEPA J173835.53+273258.9. And a comet that is lost gets a D instead of a C.
    """
    if comet := re.fullmatch(r"([CPDXAI])/(\d{4} [A-Z]{1,2}\d+)\b.*", name):
        return [body for letter in "CPDXAI" for body in book().find(f"{letter}/{comet[2]}")]
    place = _place_in_name(name)
    parts = re.match(r"[a-z]*(wise|2mass)[a-z]* ?j?(\d{4})\d\d[\d.]*([+-]\d{4})", _simple(name))
    if not place or not parts:
        return []
    here = SquareField(place.ra, place.dec, 0)
    found = []
    for entry in book().abbreviated(f"{parts[1]} {parts[2]}{parts[3]}"):
        for other in entry.names if isinstance(entry, Known) else ():
            there = _place_in_name(other)
            if there and np.hypot(*here.offsets(np.array(there.ra), np.array(there.dec))) < SAME:
                found.append(entry)
                break
    return found


def _simple(name: str) -> str:
    return name.casefold().replace("−", "-").replace("–", "-")


def _category(text: str) -> tuple[str, str]:
    """Return the kind that a text begins with, and the name without it."""
    for word, kind in CATEGORIES.items():
        if text.casefold().startswith(f"{word} "):
            name = text[len(word) + 1 :]
            if any(_is(entry, kind) for entry in book().find(name)):
                return kind, name
    return "", text


def _is(entry: Entry, kind: str) -> bool:
    if isinstance(entry, SmallBody):
        return kind == ("comet" if SMALL.fullmatch(entry.designation) else "minor planet")
    return entry.kind == kind or (kind == "star" and entry.kind == "cold dwarf")


def _in_the_book(name: str, kind: str) -> list[Entry]:
    found = book().find(name)
    if re.search(r"[A-D]$", name):  # Ross 458 B is a star, and Ross 458 b would be a planet
        found = [entry for entry in found if isinstance(entry, SmallBody) or entry.kind != PLANET]
    if not found:
        found = book().abbreviated(name)
        # Only cold dwarfs are called by such short forms. Stars have better names.
        dwarfs = [
            entry for entry in found if isinstance(entry, Known) and entry.kind == "cold dwarf"
        ]
        found = dwarfs or found
    return [entry for entry in found if not kind or _is(entry, kind)]


def _one(name: str, found: Sequence[Entry]) -> Target:
    """Return the only object, or raise an error that lists all of them."""
    worlds = [entry for entry in found if isinstance(entry, SmallBody)]
    objects = _without_doubles([entry for entry in found if isinstance(entry, Known)])
    if len(worlds) + len(objects) == 1:
        if objects:
            return of(objects[0], name)
        kind = "comet" if _is(worlds[0], "comet") else "minor planet"
        return _world(worlds[0].designation, worlds[0].name, kind)
    lines = [f"  {_command(entry):28s} {describe(entry)}" for entry in [*worlds, *objects][:12]]
    more = len(worlds) + len(objects) - len(lines)
    if more:
        lines.append(f"  and {more} more")
    raise TargetError("\n".join([f"{name} {MANY}. Type one of these:", *lines]))


def _without_doubles(objects: list[Known]) -> list[Known]:
    """Leave out objects that are at the same place as a better known one."""
    order = sorted(objects, key=lambda o: QUALITY.index(o.source) if o.source in QUALITY else 9)
    kept: list[Known] = []
    for one in order:
        near = SquareField(one.ra, one.dec, 0)
        away = [np.hypot(*near.offsets(np.array(o.ra), np.array(o.dec))) for o in kept]
        if not any(distance < SAME for distance in away):
            kept.append(one)
    return kept


def _command(entry: Entry) -> str:
    """Return a text that means only this object."""
    if isinstance(entry, SmallBody):
        return entry.designation
    for name in entry.names:
        same = book().find(name)
        objects = [e for e in same if isinstance(e, Known)]
        if len(objects) == len(same) and len(_without_doubles(objects)) == 1:
            return name
    return f"{entry.ra:.5f} {entry.dec:+.5f}"


def describe(entry: Entry) -> str:
    """Return what an object is, in a few words."""
    if isinstance(entry, SmallBody):
        return f"{'comet' if _is(entry, 'comet') else 'minor planet'} {entry.name}".strip()
    others = ", ".join(entry.names[:3])
    return f"{entry.kind} at {entry.ra:.3f} {entry.dec:+.3f} ({others})"


def of(entry: Known, typed: str = "") -> Target:
    """Return an object of the sky as a target, with the name that was typed if it has several."""
    values = (entry.motion_east, entry.motion_north, entry.parallax, np.nan, np.nan, np.nan, np.nan)
    body = Stars(
        np.array([0]),
        *(np.array([value]) for value in (entry.ra, entry.dec, *values)),
        np.array([2000.0]),
    )
    hints = []
    fast = np.hypot(entry.motion_east, entry.motion_north) > FAST
    if fast and entry.source in {"Wikidata", "the Exoplanet Archive"}:
        hints.append(
            f"{entry.source[0].upper()}{entry.source[1:]} does not tell the year of this place, so it can be a few arcseconds wrong."
        )
    drift = entry.error or (np.nan if entry.motion_east or entry.motion_north else 0.0)
    usual = entry.names[0]
    name = next((name for name in entry.names if key(name) == key(typed)), usual)
    also = usual if name != usual else ""
    return Target(name, entry.kind, entry.source, body, 0.0, drift, tuple(hints), also)


def _with(target: Target, hint: str) -> Target:
    return replace(target, hints=(*target.hints, hint))


def _world(designation: str, name: str, kind: str) -> Target:
    """Return a planet, a minor planet or a comet with its path from JPL."""
    if parts := re.fullmatch(r"(\d+) (\(.*\)|(?![A-Z]{2}\d*$).*)", name):  # like 136199 Eris
        designation, name = parts[1], parts[2].strip("()")
    world = known_world(designation, dynamical_time([START, today()]), AHEAD)
    official = designation if designation == name or not name else f"{designation} {name}"
    return Target(official, kind, "JPL", world)


def _of_gaia(number: int, release: str) -> Target:
    found = star(number, release)
    if found is None:
        raise TargetError(f"Gaia {release} has no star with the number {number}.")
    return of(from_gaia(found, (f"Gaia {release} {number}",), source=f"Gaia {release}"))


def _place(position: Position) -> Target:
    """Return a typed position, with a hint if a fast star was, is or will be there."""
    body = Stars(
        np.array([0]),
        np.array([position.ra]),
        np.array([position.dec]),
        *(np.zeros(1) for _ in range(3)),
        *(np.full(1, np.nan) for _ in range(4)),
        np.array([2000.0]),
    )
    name = f"{position.ra:.5f} {position.dec:+.5f}"
    hints = tuple(_stars_passing(position))
    return Target(name, "position", position.meaning, body, position.step / 2, 0.0, hints)


def _stars_passing(position: Position) -> list[str]:
    """Return a hint for every fast star of the book that passes a place."""
    names = book()
    motion = names.values[:, :2].astype(float) / 1000
    speed = np.hypot(*motion.T)
    reach = np.radians((NEAR + speed * (2000 - YEARS[0])) / 3600)
    close = directions(*names.place.T) @ directions(position.ra, position.dec) > np.cos(reach)
    here = SquareField(position.ra, position.dec, 0)
    hints = []
    for k in np.flatnonzero(close & (speed > FAST / 1000)):
        entry = names.entry(int(k))
        if not isinstance(entry, Known) or entry.kind == PLANET:  # its star is in the book too
            continue
        north, west = here.offsets(*names.place[k])
        way = np.array([-west, north]).ravel()  # from the typed place to that of the year 2000
        years = np.clip(-(way @ motion[k]) / speed[k] ** 2, YEARS[0] - 2000, YEARS[1] - 2000)
        now = (today() - 51544.5) / 365.25
        away = np.linalg.norm(way + motion[k] * now)
        if np.linalg.norm(way + motion[k] * years) > NEAR:
            continue
        name = _command(entry)
        if away <= SHIFTED:
            hints.append(
                f"{name} is here. It moves {speed[k]:.1f}″ a year. To follow it, type its name."
            )
        else:
            verb = "was" if years < now else "will be"
            hints.append(
                f"{name} {verb} here in {2000 + years:.0f}. Today it is {away:.0f}″ away. "
                f"To follow it, type its name."
            )
    return hints


def _from_services(name: str) -> Target:
    """Ask JPL, Wikidata and other services for a name that is not in the book."""
    with ThreadPoolExecutor() as pool:
        world, others = pool.submit(_jpl, name), pool.submit(look_up, name)
        official, kind, designations, silent = world.result()
        objects, problems = others.result()
    problems = [*silent, *problems]
    objects = _without_doubles(list(objects))
    if len(designations) > 1:
        raise TargetError(f"{name} {MANY}. Type one of these: {', '.join(designations)}")
    if official and objects:
        lines = [
            f"  {kind} {name}",
            *(f"  {o.ra:.5f} {o.dec:+.5f}  {describe(o)}" for o in objects),
        ]
        raise TargetError("\n".join([f"{name} {MANY}:", *lines]))
    if official:
        return _world(name, official, kind)
    if objects:
        return _one(name, objects)
    missing = f" These services did not answer: {'; '.join(problems)}." if problems else ""
    if inside := _place_in_name(name):
        hint = (
            f"No list knows {name}, but its name says where it is. If it moves, it can be somewhere "
            f"else today.{missing}"
        )
        return _with(_place(inside), hint)
    similar = book().similar(name)
    if similar:
        raise TargetError(f"No list knows {name}. Did you mean {', '.join(similar)}?{missing}")
    near = ""
    if rough := re.search(r"j ?(\d\d)(\d\d)([+-]\d\d)(\d\d)?(?!\d)", _simple(name)):
        near = (
            f" Its name says only that it is near {rough[1]}h {rough[2]}m "
            f"{rough[3]}°{f' {rough[4]}′' if rough[4] else ''}."
        )
    raise TargetError(
        f"No list knows {name}.{near} A position always works, like 27.35 -0.157.{missing}"
    )


def _jpl(name: str) -> tuple[str, str, tuple[str, ...], list[str]]:
    """Return the official name and the kind of a world, or designations of several, and problems."""
    if "+" in name:  # no world has such a name, and JPL refuses it
        return "", "", (), []
    try:
        official, command = identify(name)
    except UnknownWorldError as problem:
        return "", "", problem.designations, []
    except ArchiveError as problem:
        return "", "", (), [f"JPL: {problem}"]
    kind = "comet" if "CAP" in command else "minor planet" if "DES" in command else "planet"
    return official, kind, (), []


def _place_in_name(name: str) -> Position | None:
    """Return the position that is part of a name like WISEA J085510.74-071442.5."""
    found = re.search(r"J ?(\d{4,6}(?:\.\d+)?[+-]\d{4,6}(?:\.\d+)?)", _simple(name), re.IGNORECASE)
    try:
        return read_position(found[1]) if found else None
    except ValueError:
        return None
