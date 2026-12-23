"""How the test fields were chosen. Kept as a record, and to add more fields the same way.

48 positions are drawn at random over the whole sky. Each belongs to one of six kinds of sky: few,
medium or many stars, near the ecliptic or far from it. Far from the ecliptic, the first position of
each kind is open and the second one is locked. Near the ecliptic, the three open fields were known
before (the dwarf planet Eris, a very bright star, the Milky Way), so the first one is locked.

    uv run python benchmarks/choose_fields.py [NAME ...]
"""

import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

from faintpath.archive import find_images
from faintpath.bench.fields import FieldPlan, KnownObject, data_folder, download
from faintpath.exposure import Exposure
from faintpath.square import SquareField

SEED = 20261223
KNOWN_BEFORE = {
    "few-stars-near": (27.37787, -0.119357),  # Eris on 19 July 2025
    "medium-stars-near": (113.0, 20.0),
    "many-stars-near": (94.0, 20.0),
}
GAP = 30  # days without images between two visits
ENOUGH = 40  # images of detectors 1 to 3 that a searched visit needs


def ask(address: str, **query: str) -> str:
    """Ask a public service and return its answer."""
    with urllib.request.urlopen(f"{address}?{urllib.parse.urlencode(query)}", timeout=60) as reply:  # noqa: S310
        return reply.read().decode()


def stars_near(ra: float, dec: float) -> int:
    """Count the 2MASS stars brighter than J = 15.5 within 5.6 arcminutes."""
    place = f"CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.0940))=1"
    query = f"SELECT j_m FROM fp_psc WHERE {place} AND j_m<15.5"  # noqa: S608
    answer = ask("https://irsa.ipac.caltech.edu/TAP/sync", QUERY=query, FORMAT="CSV")
    return len(answer.split()) - 1


def kind_of_sky(ra: float, dec: float) -> str:
    """Return one of the six kinds of sky."""
    stars = stars_near(ra, dec)
    latitude = SkyCoord(ra * u.deg, dec * u.deg).barycentrictrueecliptic.lat.deg
    amount = "few" if stars < 40 else "medium" if stars <= 200 else "many"
    return f"{amount}-stars-{'near' if abs(latitude) < 30 else 'far'}"


def choose() -> dict[str, tuple[float, float]]:
    """Return the names and positions of the fields drawn by chance."""
    rng = np.random.default_rng(SEED)
    ras, sines = rng.uniform(0, 360, 48), rng.uniform(-1, 1, 48)
    chosen: dict[str, tuple[float, float]] = {}
    seen: dict[str, int] = defaultdict(int)
    places = list(zip(ras.tolist(), np.degrees(np.arcsin(sines)).tolist(), strict=True))
    with ThreadPoolExecutor(12) as pool:
        kinds = list(pool.map(kind_of_sky, *zip(*places, strict=True)))
    for (ra, dec), kind in zip(places, kinds, strict=True):
        seen[kind] += 1
        if kind.endswith("far") and seen[kind] == 1:
            chosen[kind] = ra, dec
        elif seen[kind] == (2 if kind.endswith("far") else 1):
            chosen[f"locked-{kind}"] = ra, dec
        if len(chosen) == 9:
            break
    return chosen


def eris() -> KnownObject:
    """Ask JPL where Eris was during the visit of July 2025."""
    answer = ask(
        "https://ssd.jpl.nasa.gov/api/horizons.api",
        format="text",
        COMMAND="'136199;'",
        OBJ_DATA="NO",
        EPHEM_TYPE="OBSERVER",
        CENTER="'500@399'",
        QUANTITIES="'1'",
        ANG_FORMAT="DEG",
        CSV_FORMAT="YES",
        CAL_FORMAT="JD",
        EXTRA_PREC="YES",
        START_TIME="'2025-07-01'",
        STOP_TIME="'2025-08-20'",
        STEP_SIZE="'1d'",
    )
    table = answer.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()
    rows = [[float(line.split(",")[i]) for i in (0, 3, 4)] for line in table]
    path = tuple((round(jd - 2400000.5, 6), ra, dec) for jd, ra, dec in rows)
    return KnownObject("Eris", "JPL Horizons, seen from the centre of the Earth", path)


def define(name: str, ra: float, dec: float, known: tuple[KnownObject, ...] = ()) -> FieldPlan:
    """Download a field and write its definition."""
    entries = find_images(SquareField(ra, dec, 0), detectors=(1, 2, 3))
    folder = data_folder() / name
    print(name, len(entries), "images", flush=True)
    codes = download([e.name for e in entries], ra, dec, folder)
    times = np.sort([Exposure.load(p).mjd for p in folder.glob("*.npz")])
    edges = [0, *(np.flatnonzero(np.diff(times) > GAP) + 1), len(times)]
    first = next((a, b) for a, b in pairwise(edges) if b - a >= ENOUGH)
    visit = float(times[first[0]]) - 0.001, float(times[first[1] - 1]) + 0.001
    locked = name.startswith("locked-")
    return FieldPlan(name, name.removeprefix("locked-"), locked, ra, dec, visit, codes, known)


def main(wanted: list[str]) -> None:
    """Define all fields, or only the named ones."""
    bodies = {"few-stars-near": eris()}
    places = KNOWN_BEFORE if {*wanted} and {*wanted} <= {*KNOWN_BEFORE} else choose() | KNOWN_BEFORE
    target = Path(__file__).parents[1] / "src/faintpath/bench/fields"
    for name in wanted or places:
        plan = define(name, *places[name], (bodies[name],) if name in bodies else ())
        (target / f"{name}.json").write_text(plan.to_json())
        print(
            name, places[name], len(plan.images), "images, searched visit", plan.visit, flush=True
        )


if __name__ == "__main__":
    main(sys.argv[1:])
