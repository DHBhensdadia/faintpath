"""The book of names that comes with the software: known objects of the sky, and small bodies.

It has the stars, cold dwarfs, galaxies and nebulae that people call by a name, all stars that move
more than half an arcsecond in a year, and the names of all asteroids and comets. So a name is found
without internet, and a wrong letter leads to the right suggestion.

Sources: Gaia DR3 (ESA), the UltracoolSheet (CC BY 4.0, doi 10.5281/zenodo.15802304), Wikidata, and
the Small-Body Database of JPL.
"""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache, cached_property
from importlib.resources import files
from typing import Self

import numpy as np
from numpy.typing import NDArray

GREEK = {
    "alpha": ("α", "alf"),
    "beta": ("β", "bet"),
    "gamma": ("γ", "gam"),
    "delta": ("δ", "del"),
    "epsilon": ("ε", "eps"),
    "zeta": ("ζ", "zet"),
    "eta": ("η",),
    "theta": ("θ", "tet"),
    "iota": ("ι", "iot"),
    "kappa": ("κ", "kap"),
    "lambda": ("λ", "lam"),
    "mu": ("μ",),
    "nu": ("ν",),
    "xi": ("ξ", "ksi"),
    "omicron": ("ο", "omi"),
    "pi": ("π",),
    "rho": ("ρ",),
    "sigma": ("σ", "ς", "sig"),
    "tau": ("τ",),
    "upsilon": ("υ", "ups"),
    "phi": ("φ",),
    "chi": ("χ", "khi"),
    "psi": ("ψ",),
    "omega": ("ω", "ome"),
}
CONSTELLATIONS = """and andromedae, ant antliae, aps apodis, aqr aquarii, aql aquilae, ara arae, ari
arietis, aur aurigae, boo bootis, cae caeli, cam camelopardalis, cnc cancri, cvn canum venaticorum,
cma canis majoris, cmi canis minoris, cap capricorni, car carinae, cas cassiopeiae, cen centauri,
cep cephei, cet ceti, cha chamaeleontis, cir circini, col columbae, com comae berenices, cra coronae
australis, crb coronae borealis, crv corvi, crt crateris, cru crucis, cyg cygni, del delphini, dor
doradus, dra draconis, equ equulei, eri eridani, for fornacis, gem geminorum, gru gruis, her
herculis, hor horologii, hya hydrae, hyi hydri, ind indi, lac lacertae, leo leonis, lmi leonis
minoris, lep leporis, lib librae, lup lupi, lyn lyncis, lyr lyrae, men mensae, mic microscopii, mon
monocerotis, mus muscae, nor normae, oct octantis, oph ophiuchi, ori orionis, pav pavonis, peg
pegasi, per persei, phe phoenicis, pic pictoris, psc piscium, psa piscis austrini, pup puppis, pyx
pyxidis, ret reticuli, sge sagittae, sgr sagittarii, sco scorpii, scl sculptoris, sct scuti, ser
serpentis, sex sextantis, tau tauri, tel telescopii, tra trianguli australis, tri trianguli, tuc
tucanae, uma ursae majoris, umi ursae minoris, vel velorum, vir virginis, vol volantis, vul
vulpeculae"""
CATALOGUES = {"gl": "gj", "gliese": "gj", "messier": "m", "hipparcos": "hip", "wisea": "wise"}
"""Long and old names of catalogues."""
VARIABLE = "MU", "NU"
"""Names of variable stars that look like Greek letters: MU Centauri is not μ Centauri."""
MOST = 2
"""Letters that can be wrong in a suggestion."""


@cache
def _phrases() -> tuple[tuple[re.Pattern[str], str], ...]:
    """Return what to replace: long names first, so that "leonis minoris" is not "leonis"."""
    pairs = [entry.strip().split(" ", 1) for entry in " ".join(CONSTELLATIONS.split()).split(",")]
    pairs.sort(key=lambda pair: -len(pair[1]))
    return tuple((re.compile(rf"\b{long}\b", re.IGNORECASE), short) for short, long in pairs)


@cache
def _words() -> dict[str, str]:
    letters = {other: name for name, others in GREEK.items() for other in others}
    return letters | CATALOGUES


def spelling(name: str) -> str:
    """Return a name without what people write in different ways, but with capital single letters.

    "T Tauri" and "t Tauri" are two stars, and so are "MU Cen" and "mu Cen". "Epsilon Indi B" is no
    planet.
    """
    capital = () if name.isupper() else VARIABLE
    text = unicodedata.normalize("NFKD", re.sub(r"['’ʻ`]", "", name))
    text = "".join(sign for sign in text if not unicodedata.combining(sign))
    for long, short in _phrases():
        text, found = long.subn(short, text)
        if found:
            break
    words = re.findall(r"[^\W\d_]+|\d+(?:\.\d+)?|\+", text)
    return "".join(
        word
        if (len(word) == 1 and word.isascii()) or word in capital
        else _words().get(word.lower(), word.lower())
        for word in words
    )


def key(name: str) -> str:
    """Return the spelling in small letters.

    "α Centauri", "Alpha Cen" and "alf Cen" have the same key, and "WISE J0855-0714" has the one of
    "wise j0855-0714". It has only small letters, digits, points and plus signs.
    """
    return spelling(name).lower()


@dataclass(frozen=True)
class Known:
    """An object of the sky in the book."""

    names: tuple[str, ...]
    """All names. The first one is the most usual."""
    kind: str
    ra: float
    """In degrees, for J2000 and the year 2000."""
    dec: float
    motion_east: float
    """In milliarcseconds per year."""
    motion_north: float
    parallax: float
    """In milliarcseconds, 0 if it is not known."""
    error: float
    """Uncertainty of the motion in milliarcseconds per year, 0 if it is not known."""
    source: str


@dataclass(frozen=True)
class SmallBody:
    """An asteroid or a comet in the book."""

    designation: str
    """Its number, like 136199 or 1P, or its provisional designation."""
    name: str


type Entry = Known | SmallBody


@dataclass(frozen=True)
class Book:
    """All names, and what they belong to."""

    text: str
    """One line for each object and then for each small body. Between its names stands a |."""
    keys: str
    """One line for each key, in alphabetical order."""
    owners: NDArray[np.int32]
    """The number of the line of `text` for each key."""
    kinds: list[str]
    sources: list[str]
    place: NDArray[np.float64]
    """Right ascension and declination in degrees for the year 2000."""
    values: NDArray[np.float32]
    """Motion to the east and north, parallax and uncertainty of the motion, as in `Known`."""
    kind: NDArray[np.uint8]
    source: NDArray[np.uint8]

    @classmethod
    def read(cls) -> Self:
        """Read the book of this package."""
        with (files("faintpath") / "names.npz").open("rb") as file, np.load(file) as stored:
            return cls(
                stored["text"].tobytes().decode(),
                stored["keys"].tobytes().decode(),
                stored["owners"],
                stored["kinds"].tolist(),
                stored["sources"].tolist(),
                stored["place"],
                stored["values"],
                stored["kind"],
                stored["source"],
            )

    @cached_property
    def lines(self) -> list[str]:
        """The names of each entry."""
        return self.text.split("\n")

    @cached_property
    def _numbers(self) -> dict[str, list[int]]:
        found: dict[str, list[int]] = {}
        for one, owner in zip(self.keys.split("\n"), self.owners.tolist(), strict=True):
            found.setdefault(one, []).append(owner)
        return found

    def entry(self, number: int) -> Entry:
        """Return the entry in this line."""
        names = self.lines[number].split("|")
        if number >= len(self.place):
            return SmallBody(*names)
        ra, dec = self.place[number].tolist()
        kind, source = self.kinds[self.kind[number]], self.sources[self.source[number]]
        return Known(tuple(names), kind, ra, dec, *self.values[number].tolist(), source)

    def find(self, name: str) -> list[Entry]:
        """Return everything that has exactly this name, however it is written."""
        found = self._numbers.get(key(name), [])
        own = spelling(name)
        variable = own.startswith(VARIABLE)
        if len(found) > 1 or variable:
            same = [k for k in found if own in map(spelling, self.lines[k].split("|"))]
            found = same if variable else same or found
        return [self.entry(number) for number in found]

    def abbreviated(self, name: str) -> list[Entry]:
        """Return the objects that have a short form as their name, like WISE 0855 or 2M0415-09.

        The numbers are the beginning of the place that is part of the full name.
        """
        form = r"([a-z]*|2 ?m(?:ass)?) ?j? ?([012]\d[0-5]\d)(?: ?([+-]\d\d)(\d\d)?)?"
        parts = re.fullmatch(form, name.casefold().replace("−", "-").strip())
        if not parts:
            return []
        catalogue = {"": "", "j": "", "w": "wise", "2m": "2mass"}.get(
            parts[1].replace(" ", ""), parts[1]
        )
        south = rf"\d*\.?\d*{re.escape(parts[3])}{parts[4] or ''}" if parts[3] else ""
        begins = r"(?:^|\|)" + (rf"{catalogue}\w*" if catalogue else r"[^|\n]*")
        wanted = re.compile(rf"{begins} ?J{parts[2]}{south}", re.IGNORECASE | re.MULTILINE)
        starts = np.cumsum([0, *[len(line) + 1 for line in self.lines]])
        found = {
            int(np.searchsorted(starts, m.start(), "right")) - 1 for m in wanted.finditer(self.text)
        }
        return [self.entry(number) for number in sorted(found)]

    def similar(self, name: str, most: int = 5) -> list[str]:
        """Return names that differ from this one by a few letters, the most similar one first.

        Numbers must be the same. Otherwise every star of a catalogue would be similar to others.
        """
        wanted = key(_corrected(name))
        keys = list(self._numbers)
        close = _distances(wanted, keys, min(MOST, len(wanted) // 3))
        for k, one in enumerate(keys):
            if len(wanted) > 3 and one.startswith(wanted):
                close.setdefault(k, 1.5)
        digits = re.sub(r"\D", "", wanted)
        order = []
        for k, away in close.items():
            one = keys[k]
            if digits and re.sub(r"\D", "", one)[: len(digits)] != digits:
                continue
            number = self._numbers[one][0]
            # Many names, or a low number of an asteroid, are a sign that an object is well known.
            body = number - len(self.place)
            known = 0.02 * body if body >= 0 else 100 / (1 + self.lines[number].count("|"))
            order.append((away, one[0] != wanted[0], known, one, number))
        found = []
        for *_, one, number in sorted(order):
            names = self.lines[number].split("|")
            own = next((n for n in names if key(n) == one), " ".join(names))
            if number >= len(self.place) and own != " ".join(names):
                own = " ".join(names)
            if own not in found:
                found.append(own)
        return found[:most]


def _corrected(name: str) -> str:
    """Return a name without wrong letters in constellations and Greek letters."""
    known = [
        word for word in " ".join(CONSTELLATIONS.split()).replace(",", "").split() if len(word) > 4
    ]
    known = [*known, *(word for word in GREEK if len(word) > 3)]
    words = name.lower().split()
    for k, word in enumerate(words):
        if len(word) > 3 and word not in known:
            close = _distances(word, known, MOST if len(word) > 6 else 1)
            if close:
                words[k] = known[min(close, key=lambda n: close[n])]
    return " ".join(words)


def _distances(wanted: str, keys: Sequence[str], most: int) -> dict[int, float]:
    """Return which keys differ from a word by at most so many letters, and by how many.

    A letter can be wrong, missing or too many, and two neighbours can have changed places.
    """
    chosen = [k for k, one in enumerate(keys) if abs(len(one) - len(wanted)) <= most]
    if not chosen or not wanted or most < 1:
        return {}
    width = len(wanted) + most
    ascii_ = [keys[k].encode("ascii", "replace").ljust(width, b"\0") for k in chosen]
    letters = np.frombuffer(b"".join(ascii_), np.uint8).reshape(len(chosen), width)
    lengths = np.array([len(keys[k]) for k in chosen])
    own = wanted.encode("ascii", "replace")

    # The usual table for the distance of two words, one row for each letter of the wanted word.
    before = np.zeros((len(chosen), width + 1), np.int8)
    row = np.tile(np.arange(width + 1, dtype=np.int8), (len(chosen), 1))
    for i, letter in enumerate(own):
        previous, before2 = row, before
        row = np.empty_like(previous)
        row[:, 0] = i + 1
        for j in range(width):
            best = np.minimum(previous[:, j + 1], row[:, j]) + 1
            best = np.minimum(best, previous[:, j] + (letters[:, j] != letter))
            if i and j:
                swapped = (letters[:, j - 1] == letter) & (letters[:, j] == own[i - 1])
                best = np.where(swapped, np.minimum(best, before2[:, j - 1] + 1), best)
            row[:, j + 1] = best
        before = previous
    away = row[np.arange(len(chosen)), lengths]
    return {chosen[k]: float(away[k]) for k in np.flatnonzero(away <= most)}


@cache
def book() -> Book:
    """Return the book of this package."""
    return Book.read()
