"""Known worlds: planets, dwarf planets, asteroids and comets, and where they are in the images.

The path of a world comes from JPL's Horizons system, once, and is kept on this computer.
"""

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from astropy.time import Time
from numpy.typing import NDArray
from scipy.interpolate import CubicHermiteSpline

from faintpath.archive import ArchiveError, ask, data_folder
from faintpath.motion import LIGHT, Viewpoints, dynamical_time, earth, sky, sun
from faintpath.square import SquareField

HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
NAMES = "https://ssd.jpl.nasa.gov/api/horizons_lookup.api"
SMALL_BODIES = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
SKYBOT = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
"""Every known body close to a place. JPL needs minutes for this, because it asks all of them."""
TURNS = 3
"""Questions to SkyBoT until it has answered. Single ones fail."""

BEFORE, AFTER = 10, 2
"""Days that a path reaches beyond the images. Light from 1000 AU travels for six days."""
FRESH = 30.0
"""Days after which we ask JPL again, because orbits become better known."""


KINDS = "planet", "asteroid (", "comet"
"""What we can place, in the words of JPL."""
FAR_PLANETS = "Neptune", "Pluto"
"""Far worlds that are missing in JPL's list of small bodies."""
FAR_CLASSES = "TNO,CEN"
"""Bodies beyond Neptune, and those between the giant planets."""


class UnknownWorldError(ValueError):
    """JPL knows no world, or more than one, with this name."""

    def __init__(self, message: str, designations: Sequence[str] = ()) -> None:
        """Remember the designations of the worlds that have this name."""
        super().__init__(message)
        self.designations = tuple(designations)


@dataclass(frozen=True)
class World:
    """A known world and its path."""

    name: str
    mjd: NDArray[np.float64]
    """One moment for each day, MJD in TDB."""
    place: NDArray[np.float64]
    """From the centre of the Sun in AU, along the ICRS axes."""
    speed: NDArray[np.float64]
    """AU per day."""
    error: NDArray[np.float64]
    """Uncertainty of each place in AU (1 σ), seen from the Sun: across and along the direction.
    NaN if JPL does not tell it, as for the large planets."""

    def seen_from(
        self, views: Viewpoints
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return right ascension and declination in degrees, and the distance in AU."""
        path = CubicHermiteSpline(self.mjd, self.place, self.speed)
        away, distance = np.zeros_like(views.place), np.zeros(len(views.mjd))
        for _ in range(4):  # each round makes the travel time of light 10,000 times more exact
            left = views.mjd - distance / LIGHT
            if np.any((left < self.mjd[0]) | (left > self.mjd[-1])):
                raise ValueError(f"the path of {self.name} does not cover all images")
            away = path(left) + sun(left) - views.place
            distance = np.linalg.norm(away, axis=1)
        return *sky(away), distance

    def from_sun(self, views: Viewpoints) -> NDArray[np.float64]:
        """Return the distances from the Sun in AU."""
        return np.linalg.norm(
            CubicHermiteSpline(self.mjd, self.place, self.speed)(views.mjd), axis=1
        )

    def uncertainty(self, views: Viewpoints) -> NDArray[np.float64]:
        """Return how far the world can be from its path on the sky, in arcseconds (1 σ).

        The distance of a body is known much less well than its direction. From the Earth, a small
        part of this can be seen too.
        """
        place = CubicHermiteSpline(self.mjd, self.place, self.speed)(views.mjd)
        away = place + sun(views.mjd) - views.place
        distance = np.linalg.norm(away, axis=1)
        turn = np.linalg.norm(np.cross(place, away), axis=1)
        turn /= np.linalg.norm(place, axis=1) * distance
        across, along = (np.interp(views.mjd, self.mjd, error) for error in self.error.T)
        return np.degrees(np.hypot(across, along * turn) / distance) * 3600


def known_world(name: str, mjd: NDArray[np.float64], ahead: float = 0) -> World:
    """Return a world with its path during these images.

    Parameters
    ----------
    name
        Name, number or provisional designation, like Eris, 136199 or 2003 UB313.
    mjd
        Moments of the images, in TDB.
    ahead
        Days after these moments that a new path covers too, so that it is still enough tomorrow.
    """
    first = float(np.floor(mjd.min() - BEFORE))
    last = float(np.ceil(mjd.max() + AFTER))
    path = data_folder() / "worlds" / f"{_simple(name).replace(' ', '-')}.npz"
    stored = _load(path)
    if stored and stored.mjd[0] <= first and last <= stored.mjd[-1]:
        if time.time() - path.stat().st_mtime < FRESH * 86400:
            return stored
        try:
            return _fetch(name, first, last + ahead, path)
        except ArchiveError:
            return stored
    if stored:  # one path for all images so far
        first, last = min(first, stored.mjd[0]), max(last, stored.mjd[-1])
    return _fetch(name, first, last + ahead, path)


@dataclass(frozen=True)
class Seen:
    """Where a known world is on the sky at one moment, seen from the centre of the Earth."""

    name: str
    ra: float
    """In degrees."""
    dec: float
    magnitude: float | None
    """Visual magnitude, if JPL knows it."""


def far_worlds(field: SquareField, mjd: float) -> list[Seen]:
    """Return the known worlds beyond about 25 AU that are in a field.

    Parameters
    ----------
    field
        The area of the sky.
    mjd
        The moment, in UTC.
    """
    hour, degree = _sexagesimal(field.ra / 15), _sexagesimal(abs(field.dec))
    half = field.size / 2 / 3600
    question = {
        "sb-class": FAR_CLASSES,
        "obs-time": Time(mjd, format="mjd").strftime("%Y-%m-%d_%H:%M:%S"),
        "mpc-code": "500",  # the centre of the Earth
        "fov-ra-center": hour,
        "fov-dec-center": f"{'M' if field.dec < 0 else ''}{degree}",
        "fov-ra-hwidth": f"{min(half / np.cos(np.radians(field.dec)), 90):.4f}",
        "fov-dec-hwidth": f"{half:.4f}",
        "two-pass": "true",  # with the exact path
        "suppress-first-pass": "true",
        "mag-required": "false",
    }
    status, _, data = ask(SMALL_BODIES, fields=question, patience=90)
    try:
        answer = json.loads(data) if status == 200 else {}
    except ValueError:
        answer = {}
    if "observer" not in answer:
        raise ArchiveError(f"JPL's list of small bodies failed with status {status}")
    found = []
    for name, ra, dec, *_, magnitude, _, _ in answer.get("data_second_pass", []):
        known = re.fullmatch(r"\d+\.?\d*", magnitude)
        place = 15 * _degrees(ra), _degrees(dec)
        found.append(Seen(name, *place, float(magnitude) if known else None))

    time_there = dynamical_time(np.array([mjd]))
    for name in FAR_PLANETS:
        world = known_world(name, time_there)
        ra, dec, _ = world.seen_from(Viewpoints(time_there, earth(time_there)))
        if max(map(abs, field.offsets(ra, dec)))[0] <= field.size / 2:
            found.append(Seen(world.name, float(ra[0]), float(dec[0]), None))
    return found


def bodies_near(ra: float, dec: float, mjd: float, radius: float) -> list[Seen]:
    """Return all known bodies near a place, also asteroids that are only passing, nearest first.

    Parameters
    ----------
    ra, dec
        The place in degrees.
    mjd
        The moment, UTC.
    radius
        In arcseconds.
    """
    question = {
        "-ep": f"{mjd + 2400000.5:.6f}",
        "-ra": f"{ra:.6f}",
        "-dec": f"{dec:.6f}",
        "-rd": f"{radius / 3600:.6f}",
        "-loc": "500",  # the centre of the Earth
        "-mime": "text",
        "-output": "basic",
        "-objFilter": "111",  # asteroids, planets and comets
        "-filter": "0",  # also those with an uncertain orbit
    }
    for _ in range(TURNS):
        status, _, data = ask(SKYBOT, fields=question, patience=40)
        text = data.decode(errors="replace")
        if status == 204 or "# Flag: 0" in text:
            return []
        if status == 200 and "# Num" in text:
            break
    else:
        raise ArchiveError("SkyBoT, the list of all known asteroids, does not answer")
    found = []
    for line in text.splitlines():
        if line.startswith("#") or line.count("|") < 7:
            continue
        number, name, hours, degrees, _, bright, _, away, *_ = (
            part.strip() for part in line.split("|")
        )
        whole = name if number == "-" else f"{number} {name}"
        place = 15 * _degrees(hours), _degrees(degrees)
        found.append((float(away), Seen(whole, *place, float(bright) or None)))
    return [world for _, world in sorted(found, key=lambda one: one[0])]


def _sexagesimal(value: float) -> str:
    """Return hours or degrees with minutes and seconds, as JPL wants them."""
    tenths = round(value * 36000)
    return f"{tenths // 36000:02d}-{tenths // 600 % 60:02d}-{tenths % 600 / 10:04.1f}"


def _degrees(text: str) -> float:
    """Return the value of 13:22:51.51 or -00 09'27.9"."""
    whole, minutes, seconds = map(float, re.findall(r"\d+\.?\d*", text))
    value = whole + minutes / 60 + seconds / 3600
    return -value if text.startswith("-") else value


def _load(path: Path) -> World | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as file:
        mjd = file["mjd"]
        error = file["error"] if "error" in file else np.full((len(mjd), 2), np.nan)
        return World(str(file["name"]), mjd, file["place"], file["speed"], error)


def _fetch(name: str, first: float, last: float, path: Path) -> World:
    official, command = identify(name)
    question = {
        "COMMAND": command,
        "OBJ_DATA": "NO",
        "EPHEM_TYPE": "VECTORS",
        "CENTER": "500@10",  # the centre of the Sun
        "START_TIME": f"JD{first + 2400000.5:.1f}",
        "STOP_TIME": f"JD{last + 2400000.5:.1f}",
        "STEP_SIZE": "1d",
        "REF_PLANE": "FRAME",
        "REF_SYSTEM": "ICRF",
        "OUT_UNITS": "AU-D",
        "VEC_TABLE": "2p",  # with the uncertainty of right ascension, declination and distance
        "TIME_TYPE": "TDB",
        "CSV_FORMAT": "YES",
    }
    fields = {"format": "text", **{key: f"'{value}'" for key, value in question.items()}}
    status, _, data = ask(HORIZONS, fields=fields)
    text = data.decode(errors="replace")
    table = re.search(r"\$\$SOE\n(.*)\$\$EOE", text, re.DOTALL)
    if status != 200 or not table:
        raise ArchiveError(f"JPL has no path for {official}: {text.strip()[-300:]}")
    lines = [line.split(",") for line in table[1].splitlines()]
    values = np.array([[float(line[k]) for k in (0, 2, 3, 4, 5, 6, 7)] for line in lines])
    mjd = values[:, 0] - 2400000.5
    if not np.array_equal(mjd, np.arange(first, last + 1)):
        raise ArchiveError(f"the path of {official} from JPL is not complete")
    errors = np.array(
        [[_number(value) for value in (*line[8:11], *3 * [""])][:3] for line in lines]
    )
    error = np.column_stack([errors[:, :2].max(axis=1), errors[:, 2]])
    world = World(official, mjd, values[:, 1:4], values[:, 4:], error)

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as unfinished:
        np.savez_compressed(
            unfinished,
            name=official,
            mjd=mjd,
            place=world.place,
            speed=world.speed,
            error=error,
        )
    Path(unfinished.name).replace(path)
    return world


def _number(text: str) -> float:
    """Return a value of a table, or NaN if there is none."""
    try:
        return float(text)
    except ValueError:
        return np.nan


def identify(name: str) -> tuple[str, str]:
    """Return the official name of a world and how JPL wants it to be asked for."""
    wanted = _simple(name)
    # JPL finds "136199" and "Eris", but not "136199 Eris".
    status, _, data = ask(NAMES, fields={"sstr": _split(wanted)[1] or name.strip()})
    try:
        found = json.loads(data).get("result", []) if status == 200 else None
    except ValueError:
        found = None
    if found is None:
        raise ArchiveError(f"JPL's list of names failed with status {status}")

    # Moons and spacecraft circle too fast for a path with one place a day.
    same = [e for e in found if e["type"].startswith(KINDS) and wanted in _names(e)]
    same = list({entry["spkid"]: entry for entry in same}.values())  # some comets are there twice
    planets = [e for e in same if e["type"] == "planet"]
    match planets or same:
        case [world] if world["type"] == "planet":
            return world["name"], world["spkid"]
        case [world]:
            latest = "CAP;NOFRAG" if world["type"].startswith("comet") else ""
            return re.sub(r"^\((.*)\)$", r"\1", world["name"]), f"DES={world['spkid']};{latest}"
        case []:
            similar = ", ".join(entry["name"] for entry in found[:8]) or "nothing similar"
            raise UnknownWorldError(
                f"JPL has no planet, asteroid or comet called {name!r}. It has: {similar}"
            )
    several = ", ".join(f"{entry['name']} ({entry['pdes']})" for entry in same)
    raise UnknownWorldError(
        f"{name!r} can be {several}. Use the designation", [entry["pdes"] for entry in same]
    )


def _names(entry: dict) -> set[str]:
    """Return everything a world is called: "136199 Eris" also has a number and a short name."""
    whole = _simple(entry["name"])
    others = [entry["pdes"] or "", entry["spkid"], *entry["alias"]]
    return {whole, *_split(whole), *map(_simple, others)} - {""}


def _split(name: str) -> tuple[str, str]:
    """Return number and name of "136199 eris", but nothing for a designation like 2018 vg18.

    Many worlds have a number and no name, like "55636 2002 tx300".
    """
    parts = re.fullmatch(r"(\d+) (\d{4} [a-z]{2}\d*|(?![a-z]{2}\d*$)\D.*)", name)
    return (parts[1], parts[2]) if parts else ("", "")


def _simple(name: str) -> str:
    return " ".join(re.sub(r"[^\w/-]", " ", name.casefold()).split())
