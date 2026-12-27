"""Public services that know objects which are not in the book of names.

NASA's Exoplanet Archive has the planets of other stars, and stars where the TESS telescope may have
seen one. Wikidata has the catalogue names of eight million objects, taken over from SIMBAD. NED
knows galaxies and quasars. Gaia's own archive gives the exact motion of a star. Only the name that
was typed is sent.
"""

import json
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from faintpath.archive import ArchiveError, ask
from faintpath.names import Known
from faintpath.stars import Stars, star

WIKIDATA = "https://query.wikidata.org/sparql"
EXOPLANETS = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
NED = "https://ned.ipac.caltech.edu/srs/ObjectLookup"
CLIENT = "generic-python-client/1.0"
"""Wikidata refuses programs that do not say what they are. This says nothing about the user."""
PATIENCE = 12.0
"""Seconds until a service that says nothing counts as down."""
PLANET = "planet of another star"
TESS_YEAR = 2015.5
"""Year of the places in the TESS catalogue. Nobody tells it, but only so they agree with Gaia."""
FAST = 100.0
"""Milliarcseconds in a year. The place of a faster star must come from Gaia, because Wikidata does
not tell for which year its places are."""


def look_up(name: str) -> tuple[list[Known], list[str]]:
    """Ask all services at the same time for an object with exactly this name.

    Returns
    -------
    found, problems
        The objects of the first service that knows the name, and which services did not answer.
    """
    problems = []
    pool = ThreadPoolExecutor(len(SERVICES))
    try:
        for service, answer in [(s, pool.submit(s, name)) for s in SERVICES]:
            try:
                if found := answer.result():
                    return found, problems
            except ArchiveError as problem:
                title = service.__name__.removeprefix("from_").replace("_", " ")
                problems.append(f"{title}: {problem}")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return [], problems


def from_wikidata(name: str) -> list[Known]:
    """Return the objects of the sky that have this name in Wikidata."""
    names = " ".join(json.dumps(one, ensure_ascii=False) for one in ways_to_write(name))
    tagged = " ".join(
        f"{json.dumps(one, ensure_ascii=False)}@{language}"
        for one in ways_to_write(name)
        for language in ("en", "mul")
    )
    entries = _sparql(
        f"SELECT DISTINCT ?s WHERE {{ {{VALUES ?n {{{names}}} ?s wdt:P528 ?n}} UNION "
        f"{{VALUES ?n {{{tagged}}} ?s rdfs:label ?n}} UNION "
        f"{{VALUES ?n {{{tagged}}} ?s skos:altLabel ?n}} }} LIMIT 20"
    )
    numbers = [entry["s"].rpartition("/")[2] for entry in entries]
    if not numbers:
        return []
    lines = _sparql(
        "SELECT ?s ?ra ?dec ?east ?north ?parallax ?code ?kind ?name WHERE { VALUES ?s {"
        + " ".join(f"wd:{number}" for number in numbers)
        + "} ?s wdt:P6257 ?ra; wdt:P6258 ?dec. "
        "OPTIONAL {?s wdt:P10752 ?east; wdt:P10751 ?north} OPTIONAL {?s wdt:P2214 ?parallax} "
        'OPTIONAL {?s wdt:P528 ?code FILTER(STRSTARTS(?code, "Gaia DR"))} '
        'OPTIONAL {?s wdt:P31/rdfs:label ?kind FILTER(LANG(?kind) = "en")} '
        'OPTIONAL {?s rdfs:label ?name FILTER(LANG(?name) IN ("en", "mul"))} } LIMIT 500'
    )
    objects = {line["s"]: [other for other in lines if other["s"] == line["s"]] for line in lines}
    return [_known(name, same) for same in objects.values()]


def _known(typed: str, lines: Sequence[dict[str, str]]) -> Known:
    """Return an object of Wikidata, with the values of Gaia if it moves fast."""
    first = lines[0]
    names = tuple(dict.fromkeys([first.get("name", typed), typed]))
    kind = min((line.get("kind", "object") for line in lines), key=len)
    kind = PLANET if kind == "exoplanet" else kind
    try:
        ra, dec, east, north, parallax = (
            float(first.get(key, 0)) for key in ("ra", "dec", "east", "north", "parallax")
        )
    except ValueError as problem:
        raise ArchiveError(f"Wikidata has no usable place for {typed}") from problem
    numbers = {m[1] for line in lines if (m := re.search(r"DR[23] (\d+)$", line.get("code", "")))}
    if np.hypot(east, north) > FAST:
        for number in sorted(numbers):
            exact = star(int(number))
            if exact is not None:
                return from_gaia(exact, names, kind)
    return Known(names, kind, ra, dec, east, north, parallax, 0.0, "Wikidata")


def from_the_exoplanet_archive(name: str) -> list[Known]:
    """Return the star of a planet, or a star where TESS may have seen one.

    The archive writes "TOI-5628 A b", and papers also "TOI-5628Ab". So spaces do not count.
    """
    wanted = re.sub(r"[^a-z0-9.+-]", "", name.replace("−", "-").lower())
    stars = _exoplanets(
        "SELECT pl_name,hostname,hd_name,hip_name,tic_id,gaia_dr3_id FROM pscomppars WHERE "  # noqa: S608
        + " OR ".join(
            f"lower(replace({column},' ',''))='{wanted}'"
            for column in ("pl_name", "hostname", "hd_name", "hip_name", "tic_id")
        )
    )
    for found in stars:
        number = re.search(r"DR3 (\d+)$", found["gaia_dr3_id"] or "")
        exact = star(int(number[1])) if number else None
        if exact is not None:
            planet = _plain(found["pl_name"]) == _plain(name)
            names = dict.fromkeys([found["pl_name"] if planet else name, found["hostname"]])
            return [from_gaia(exact, tuple(names), PLANET if planet else "star")]
    parts = re.fullmatch(r"(toi|tic)-?(\d{1,12})(?:\.\d\d)?", wanted)
    if not parts:
        return []
    column = "toipfx" if parts[1] == "toi" else "tid"
    signals = _exoplanets(
        f"SELECT toipfx,tid,ra,dec,st_pmra,st_pmdec,st_pmraerr1,st_pmdecerr1 FROM toi WHERE {column}={int(parts[2])}"  # noqa: S608
    )
    if not signals:
        return []
    first = signals[0]
    names = f"TOI-{first['toipfx']}", f"TIC {first['tid']}"
    place, motion, errors = (
        [float(first[key] or 0) for key in keys]
        for keys in (("ra", "dec"), ("st_pmra", "st_pmdec"), ("st_pmraerr1", "st_pmdecerr1"))
    )
    none = [np.nan] * 5
    values = (np.array([value]) for value in (0, *place, *motion, *none, TESS_YEAR))
    entry = from_gaia(Stars(*values), names, source="the TESS catalogue")
    return [replace(entry, error=float(np.linalg.norm(errors)))]


def _exoplanets(question: str) -> list[dict[str, str]]:
    status, _, data = ask(
        EXOPLANETS, fields={"query": question, "format": "json"}, patience=PATIENCE, repeat=1
    )
    try:
        lines = json.loads(data) if status == 200 else None
    except ValueError:
        lines = None
    if not isinstance(lines, list):
        raise ArchiveError(f"no answer (status {status})")
    return lines


def _plain(name: str) -> str:
    return re.sub(r"\s", "", name).lower()


def from_gaia(
    exact: Stars, names: tuple[str, ...], kind: str = "star", source: str = "Gaia DR3"
) -> Known:
    """Return a star of Gaia's list as an object with its place in the year 2000.

    An object has no speed towards us, which makes a near star a little faster every year. So the
    way back to 2000 leaves it out too. Then the place is exact in Gaia's year, 2016, and wrong by at
    most 0.06 arcseconds ten years later, for Barnard's Star.
    """
    past = replace(exact, speed_away=np.zeros(len(exact))).in_year(2000.0)
    values = [
        float(np.nan_to_num(getattr(past, key)[0])) for key in ("motion_east", "motion_north")
    ]
    parallax = float(np.nan_to_num(past.parallax[0]))
    place = float(past.ra[0]) % 360, float(past.dec[0])
    if kind.endswith("source") or kind.startswith("high proper"):  # words of old catalogues
        kind = "star"
    return Known(names, kind, *place, *values, parallax, 0.05, source)


def _sparql(question: str) -> list[dict[str, str]]:
    headers = {"Accept": "application/sparql-results+json", "User-Agent": CLIENT}
    status, _, data = ask(
        WIKIDATA, fields={"query": question}, headers=headers, patience=PATIENCE, repeat=1
    )
    try:
        lines = json.loads(data)["results"]["bindings"] if status == 200 else None
    except (ValueError, KeyError, TypeError):
        lines = None
    if lines is None:
        raise ArchiveError(f"no answer (status {status})")
    return [{key: value["value"] for key, value in line.items()} for line in lines]


def from_ned(name: str) -> list[Known]:
    """Return the galaxy, quasar or nebula that has this name in NASA's extragalactic database."""
    status, _, data = ask(NED, fields={"name": name}, patience=PATIENCE, repeat=0)
    try:
        answer = json.loads(data) if status == 200 else {}
        if answer.get("ResultCode") != 3:
            if "ResultCode" in answer:
                return []
            raise ArchiveError(f"no answer (status {status})")
        found = answer["Preferred"]
        place = found["Position"]["RA"], found["Position"]["Dec"]
        kind = KINDS.get((found.get("ObjType") or {}).get("Value", ""), "object")
        names = tuple(dict.fromkeys([name, found["Name"]]))
        return [Known(names, kind, float(place[0]), float(place[1]), 0.0, 0.0, 0.0, 0.0, "NED")]
    except (ValueError, KeyError, TypeError, AttributeError) as problem:
        raise ArchiveError("the answer cannot be read") from problem


SERVICES = from_the_exoplanet_archive, from_wikidata, from_ned
"""All of them are asked. The first one that knows a name decides."""

KINDS = {
    "G": "galaxy",
    "QSO": "quasar",
    "GClstr": "galaxy cluster",
    "PN": "nebula",
    "SNR": "nebula",
}
"""What NED calls these kinds."""


def ways_to_write(name: str) -> list[str]:
    """Return a name as catalogues write it: hd48915 is HD 48915 there."""
    plain = " ".join(name.replace("−", "-").split())
    spaced = re.sub(r"^([A-Za-z]{2,}) ?(?=\d)", r"\1 ", plain)
    first = spaced.partition(" ")[0]
    upper = spaced.replace(first, first.upper(), 1) if first.isalpha() else spaced
    title = plain[:1].upper() + plain[1:]
    return list(dict.fromkeys([plain, spaced, upper, title]))
