"""Stars of the Gaia mission: which are in a field, and where they are on the day of an image.

The stars are stored on this computer by cells of the sky, so that a second look at a place needs
no internet. They come from ESA's archive with the data release 4, or, if that does not answer,
from NASA's archive with the release before it.
"""

import csv
import io
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Self

import erfa
import numpy as np
from astropy import units
from astropy_healpix import HEALPix
from numpy.typing import NDArray

from faintpath.archive import ArchiveError, ask, data_folder
from faintpath.motion import Viewpoints, directions, sky
from faintpath.square import SquareField
from faintpath.storage import used

LEVEL = 8
"""Size of the cells: 786,432 of them, each about 14 arcminutes wide, cover the sky."""
IDS = 2**35 * 4 ** (12 - LEVEL)
"""Numbers of stars in a cell. The first digits of Gaia's numbers tell the place in the sky."""
DEPTHS = (14.0, 18.0, 20.0)
"""Limits in G magnitude for the stored lists. In the Milky Way, the faintest one takes minutes."""
USUAL = 18.0
"""The usual limit."""
MARGIN = 150.0
"""Arcseconds around a field in which stars are kept. The fastest star moves 10 in a year."""
MANY = 40_000
"""Stars for which we ask at once. ESA cuts every answer at 50,000 without telling."""
TOGETHER = 6
"""Cells in one question. ESA needs about 10 seconds for a question, however small it is."""
QUESTIONS = 4
"""Questions to an archive at the same time."""
REFUSED = 8
"""How often a question is repeated that an archive refuses, because it is busy. In December 2026 ESA
refused two of three, most of them within two seconds."""
MAS = np.pi / 180 / 3.6e6

COLUMNS = (
    "source_id",
    "ra",
    "dec",
    "pmra",
    "pmdec",
    "parallax",
    "radial_velocity",
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
)
"""Gaia's names for the values of a star, in the order of `Stars`."""


type Ranges = Sequence[tuple[int, int]]
"""First number of a star, and the number after the last one."""


@dataclass(frozen=True)
class Release:
    """One data release of Gaia in an archive."""

    name: str
    address: str
    table: str
    epoch: float
    """Year for which the places are given."""


MAST = "https://mast.stsci.edu/vo-tap/api/v0.1/"
"""Archive of the Hubble telescope, with a copy of Gaia DR3. It needs one second for one star."""
DR4 = Release("DR4", "https://gea.esac.esa.int/tap-server/tap/sync", "gaiadr4.gaia_source", 2017.5)
DR3 = Release("DR3", "https://irsa.ipac.caltech.edu/TAP/sync", "gaia_dr3_source", 2016.0)
RELEASES = (DR4, DR3)
SINGLE = {
    "DR2": [Release("DR2", DR4.address, "gaiadr2.gaia_source", 2015.5)],
    "DR3": [
        Release("DR3", MAST + "gaiadr3/sync", "dbo.gaia_source", 2016.0),
        Release("DR3", DR4.address, "gaiadr3.gaia_source", 2016.0),
        DR3,
    ],
    "DR4": [DR4],
}
"""Archives for a single star, the fastest one first. NASA's needs 40 seconds for it."""


@dataclass(frozen=True)
class Stars:
    """A list of stars. What Gaia does not know is NaN."""

    number: NDArray[np.int64]
    """Gaia's name for the star."""
    ra: NDArray[np.float64]
    """Degrees, in the year `epoch`."""
    dec: NDArray[np.float64]
    motion_east: NDArray[np.float64]
    """Milliarcseconds a year."""
    motion_north: NDArray[np.float64]
    parallax: NDArray[np.float64]
    """Milliarcseconds."""
    speed_away: NDArray[np.float64]
    """Speed along the line of sight in km/s."""
    g: NDArray[np.float64]
    """Brightness in magnitudes: G is nearly all visible light, BP its blue and RP its red half."""
    bp: NDArray[np.float64]
    rp: NDArray[np.float64]
    epoch: NDArray[np.float64]

    def __len__(self) -> int:
        """Return the number of stars."""
        return len(self.number)

    def __getitem__(self, chosen: NDArray | slice) -> Self:
        """Return some of the stars."""
        return type(self)(*(getattr(self, f.name)[chosen] for f in fields(self)))

    @classmethod
    def joined(cls, parts: Sequence[Self]) -> Self:
        """Put lists together."""
        return cls(*(np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(cls)))

    def seen_from(self, views: Viewpoints) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return right ascensions and declinations: a row for each star, a column for each image.

        Stars whose motion is unknown stay where Gaia saw them.
        """
        known = {
            f.name: np.nan_to_num(getattr(self, f.name))[:, None]
            for f in fields(self)
            if f.name != "number"
        }
        ra, dec = np.radians(known["ra"]), np.radians(known["dec"])
        years = (views.mjd - 51544.5) / 365.25 + 2000 - known["epoch"]
        towards = erfa.pmpx(
            ra,
            dec,
            known["motion_east"] * MAS / np.cos(dec),
            known["motion_north"] * MAS,
            np.maximum(known["parallax"], 0) / 1000,
            known["speed_away"],
            years,
            views.place,
        )
        return sky(towards)

    def in_year(self, year: float) -> Self:
        """Return the same stars, with their places and motions in another year, seen from the Sun."""
        ra, dec, *motion = (
            np.nan_to_num(np.asarray(value, float))
            for value in (self.ra, self.dec, self.motion_east, self.motion_north)
        )
        ra, dec = np.radians(ra), np.radians(dec)
        times = 2451545.0, (self.epoch - 2000) * 365.25, 2451545.0, (year - 2000) * 365.25
        distance = (
            np.maximum(np.nan_to_num(self.parallax), 0) / 1000,
            np.nan_to_num(self.speed_away),
        )
        # On a great circle, the direction to the north turns a little along the way.
        with warnings.catch_warnings():  # it tells that it invents distances where there are none
            warnings.simplefilter("ignore", erfa.ErfaWarning)
            ra, dec, east, north, *_ = erfa.pmsafe(
                ra, dec, motion[0] * MAS / np.cos(dec), motion[1] * MAS, *distance, *times
            )
        return replace(
            self,
            ra=np.degrees(ra) % 360,
            dec=np.degrees(dec),
            motion_east=east * np.cos(dec) / MAS,
            motion_north=north / MAS,
            epoch=np.full(len(self), year),
        )


def star(number: int, release: str = "DR3") -> Stars | None:
    """Return the star with this number in a data release, as a list of one, or None.

    Many stars have different numbers in different releases. Papers of the last years use DR3.
    """
    problems = []
    for archive in SINGLE[release]:
        try:
            found = _ask(archive, 30.0, [(number, number + 1)])
        except ArchiveError as problem:
            problems.append(str(problem))
        else:
            return found if len(found) else None
    raise ArchiveError("; ".join(problems))


def field_stars(
    field: SquareField, faintest: float = USUAL, release: str = DR4.name
) -> tuple[Stars, str]:
    """Return the stars in and around a field, and the data release they come from.

    They are sorted by their numbers, so the same question always has the same answer.

    Parameters
    ----------
    field
        The area of the sky.
    faintest
        G magnitude of the faintest stars, at most 20.
    release
        The release that is wanted. If its archive does not answer, it is another one.
    """
    if faintest > DEPTHS[-1]:
        raise ValueError(f"stars fainter than magnitude {DEPTHS[-1]:g} are not available")
    radius = (field.size / np.sqrt(2) + MARGIN) / 3600
    cells = HEALPix(2**LEVEL, order="nested").cone_search_lonlat(
        field.ra * units.deg, field.dec * units.deg, radius * units.deg
    )
    wanted = sorted(RELEASES, key=lambda one: one.name != release)
    stars, release = _load(sorted(cells.tolist()), faintest, wanted)
    middle = directions(field.ra, field.dec)
    near = directions(stars.ra, stars.dec) @ middle > np.cos(np.radians(radius))
    return stars[near & (stars.g <= faintest)], release


def isolated(stars: Stars, brightest: float, faintest: float) -> Stars:
    """Return the stars between two G magnitudes whose light is not mixed with that of others.

    All neighbours within 25" together may add 2 % of the light of a star. A neighbour counts less
    the further away it is, like the light of a star falls off in the images.
    """
    chosen = []
    for k in np.flatnonzero((stars.g > brightest) & (stars.g < faintest)):
        east = (stars.ra - stars.ra[k] + 180) % 360 - 180  # also across 0 degrees
        east *= np.cos(np.radians(stars.dec[k]))
        away = np.hypot(east, stars.dec - stars.dec[k]) * 3600
        near = (away < 25) & (away > 0)
        light = 10 ** (-0.4 * (stars.g[near] - stars.g[k])) / (1 + (away[near] / 9) ** 4)
        if light.sum() < 0.02:
            chosen.append(k)
    return stars[np.array(chosen, int)]


def _load(cells: Sequence[int], faintest: float, releases: Sequence[Release]) -> tuple[Stars, str]:
    """Return the stars of some cells from the first release that has all of them.

    What is not on this computer is fetched first. Two releases are never mixed: a star can have
    another number and another place in each of them, and nobody could say what was used.
    """
    depths = [depth for depth in DEPTHS if depth >= faintest]
    problems = []
    for release in releases:
        found = _stored(release, depths, cells)
        try:
            _fetch(release, depths[0], [cell for cell in cells if cell not in found])
        except ArchiveError as problem:
            problems.append(str(problem))
            continue
        parts = []
        for path in _stored(release, depths, cells).values():
            used(path)
            with np.load(path, allow_pickle=False) as file:
                parts.append(Stars(**file))
        stars = Stars.joined(parts)
        return stars[np.argsort(stars.number)], release.name  # archives have no fixed order
    raise ArchiveError(f"no archive has sent the stars: {'; '.join(problems)}")


def _stored(release: Release, depths: Sequence[float], cells: Sequence[int]) -> dict[int, Path]:
    """Return the file of each cell that is on this computer, the one with the fewest stars."""
    found = {}
    for cell in cells:
        paths = (_file(release, depth, cell) for depth in depths)
        path = next((path for path in paths if path.exists()), None)
        if path:
            found[cell] = path
    return found


def _file(release: Release, depth: float, cell: int) -> Path:
    return data_folder() / "gaia" / release.name / f"{depth:g}" / f"{LEVEL}-{cell}.npz"


def _fetch(release: Release, depth: float, cells: Sequence[int]) -> None:
    """Store the stars of some cells, all of them or none."""
    if not cells:
        return
    ranges = [(cell * IDS, (cell + 1) * IDS) for cell in cells]
    questions = [ranges[k : k + TOGETHER] for k in range(0, len(ranges), TOGETHER)]
    parts = []
    while questions:
        smaller = []
        for question, stars in zip(questions, _ask_all(release, depth, questions), strict=True):
            # A round number of stars can be the limit of a server, which it does not mention.
            if len(stars) and (len(stars) >= MANY or len(stars) % 1000 == 0):
                smaller += _split(question)
            else:
                parts.append(stars)
        questions = smaller
    stars = Stars.joined(parts)
    places = stars.number // IDS
    for cell in cells:
        _store(_file(release, depth, cell), stars[places == cell])


def _split(question: Ranges) -> list[Ranges]:
    if len(question) > 1:
        half = len(question) // 2
        return [question[:half], question[half:]]
    first, end = question[0]
    quarter = (end - first) // 4
    return [[(first + k * quarter, first + (k + 1) * quarter)] for k in range(4)]


def _store(path: Path, stars: Stars) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as unfinished:
        np.savez_compressed(unfinished, **{f.name: getattr(stars, f.name) for f in fields(stars)})
    Path(unfinished.name).replace(path)


def _ask_all(release: Release, depth: float, questions: Sequence[Ranges]) -> list[Stars]:
    """Ask several questions at the same time.

    A busy archive answers some of them and refuses the others. Those are asked again, alone.
    """

    def attempt(question: Ranges) -> Stars | ArchiveError:
        try:
            return _ask(release, depth, question)
        except ArchiveError as problem:
            return problem

    with ThreadPoolExecutor(QUESTIONS) as pool:
        answers = list(pool.map(attempt, questions))
    refused = [answer for answer in answers if isinstance(answer, ArchiveError)]
    if len(refused) == len(answers):
        raise refused[0]
    return [
        _ask(release, depth, question) if isinstance(answer, ArchiveError) else answer
        for question, answer in zip(questions, answers, strict=True)
    ]


def _ask(release: Release, depth: float, ranges: Ranges) -> Stars:
    """Ask an archive for the stars whose numbers are in one of the ranges."""
    places = " OR ".join(f"source_id BETWEEN {first} AND {end - 1}" for first, end in ranges)
    query = (  # it contains only our own numbers and names
        f"SELECT TOP {MANY} {','.join(COLUMNS)} FROM {release.table} "  # noqa: S608
        f"WHERE ({places}) AND phot_g_mean_mag <= {depth}"
    )
    question = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
    status, _, data = ask(release.address, fields=question, patience=90, repeat=2, refused=REFUSED)
    text = data.decode(errors="replace")
    head, *lines = [*csv.reader(io.StringIO(text))] or [[]]
    if status != 200 or head != list(COLUMNS) or not text.endswith("\n"):
        raise ArchiveError(f"Gaia {release.name} failed with status {status}: {text[:200]!r}")
    try:
        number = np.array([int(line[0]) for line in lines], np.int64)
        values = np.array([[float(value or "nan") for value in line[1:]] for line in lines])
        values = values.reshape(len(lines), len(COLUMNS) - 1)
    except ValueError as problem:
        raise ArchiveError(f"Gaia {release.name} sent a damaged list: {problem}") from problem
    asked = sum(((number >= first) & (number < end)).sum() for first, end in ranges)
    if asked < len(number) or len(np.unique(number)) < len(number):
        raise ArchiveError(f"Gaia {release.name} sent stars that we did not ask for")
    return Stars(number, *values.T, epoch=np.full(len(lines), release.epoch))
