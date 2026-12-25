"""The ``faintpath search`` command: search a place for moving bodies."""

import argparse
import csv
import os
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from astropy.coordinates import Angle
from numpy.typing import NDArray

from faintpath.archive import ArchiveError
from faintpath.engine import Candidate
from faintpath.motion import Viewpoints
from faintpath.options import add_place, between, say
from faintpath.orbit_search import MOST, Found, OrbitSearch, limit
from faintpath.pictures import BORDER, write_png
from faintpath.square import SquareField
from faintpath.stack import STEP
from faintpath.study import LARGEST, NoStudyError, add_visit, studies
from faintpath.subtraction import candidates
from faintpath.tracks import Visit
from faintpath.worlds import Seen, far_worlds

NEAREST, FARTHEST = 30.0, 500.0
"""Usual distances in AU."""
EMPTY = 20
"""Searches with mixed-up times. The chance that a real search without any body reaches a stronger signal
than all of them is 1 in 21, so 5 %."""
SAME = 15.0
"""A known world closer than this many arcseconds is the candidate."""
AROUND = 60.0
"""Size of the pictures of a candidate, from its middle to the border in arcseconds."""
PROCESSES = 8

COLUMNS = (
    "signal",
    "ra_deg",
    "dec_deg",
    "mjd_utc",
    "distance_au",
    "distance_low_au",
    "distance_high_au",
    "motion_east_arcsec_per_day",
    "motion_north_arcsec_per_day",
    "light_ujy",
    "candidate",
    "known_as",
)

LEGEND = """signal: how far the light stands out, in units of the noise
place:  in the middle of the visit, seen from the centre of the Earth
68 %:   the true distance is in this range in 68 % of all cases
motion: its own, without the shift that comes from the motion of the Earth
light:  average over all images. Usually 5 to 25 % is missing, because the model explains a part
        of a slow body as fixed light"""


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    search = commands.add_parser(
        "search",
        help="search a place for distant bodies that move",
        description="Subtract everything that does not move at a place, then add the images of one "
        "visit along all orbits that a distant body can have. Searches with mixed-up times show "
        "how strong a signal chance alone can give.",
    )
    add_place(search, detectors=(1, 2, 3), largest=LARGEST)
    add_visit(search, "that is searched")
    search.add_argument(
        "--distances",
        nargs=2,
        type=between(25, 2000),
        metavar=("FROM", "TO"),
        default=(NEAREST, FARTHEST),
        help=f"in AU (default: {NEAREST:.0f} {FARTHEST:.0f}). A search from 80 AU is much faster",
    )
    search.add_argument(
        "--all-images",
        action="store_true",
        help="use all images of the visit. Usually this is the case, but close to the poles of the "
        "ecliptic there are hundreds, and only 60 of each detector are used. All of them show "
        "bodies that are up to 1 mag fainter, and take several times longer",
    )
    search.add_argument(
        "--picture",
        type=Path,
        metavar="FILE",
        help="PNG file with a row for each candidate: all images added along its path (left), and "
        "added without any motion (right)",
    )
    search.add_argument(
        "--save", type=Path, metavar="FILE", help="CSV file with all candidates, also weaker ones"
    )


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    nearest, farthest = options.distances
    if nearest >= farthest:
        say("The first distance must be smaller than the second one.")
        return 2
    searched, remains = [], []
    try:
        for place in studies(options, every=options.all_images):
            remains.append([m.astype(np.float32) for m in place.sky.for_search(place.searched)])
            searched += place.searched
            say(f"fixed sky explained in {time.monotonic() - place.started:.0f} s")
    except NoStudyError as reason:
        return reason.code
    light, weight = (np.concatenate(maps) for maps in zip(*remains, strict=True))
    views = Viewpoints.of(searched)
    started = time.monotonic()
    search = OrbitSearch(
        place.field, STEP, nearest, farthest, min(PROCESSES, os.process_cpu_count() or 1)
    )
    detectors = np.array([exposure.detector for exposure in searched])
    found = search(light, weight, views, detectors)
    say(f"searched in {time.monotonic() - started:.0f} s")
    chance = []
    for signal in search.chance(light, weight, views, detectors, found, EMPTY):
        chance.append(signal)
        say(f"\r{len(chance)} of {EMPTY} searches with mixed-up times", end="")
    say(f", {time.monotonic() - started:.0f} s")

    level = max(chance)
    every = candidates(found, searched)
    strong = [candidate for candidate in every if candidate.signal > level]
    print(
        f"{found.orbits:,} orbits from {nearest:g} to {farthest:g} AU were tried at every place of "
        f"the field."
    )
    names: dict[int, str] = {}
    if strong:
        try:
            names, missed = recognise(strong, place.field)
        except ArchiveError as problem:
            missed = []
            say(f"no names of known worlds: {problem}")
        print(table(strong, names))
        for world in missed:
            bright = "" if world.magnitude is None else f" (V {world.magnitude:g})"
            print(f"Known in this field, but not found: {world.name}{bright}")
    else:
        strongest = f" The strongest signal has {every[0].signal:.1f} σ." if every else ""
        print(f"No candidate.{strongest}")
    print(
        f"Chance: {EMPTY} searches with mixed-up times reached {np.median(chance):.1f} σ in the "
        f"middle and {level:.1f} σ at most. If nothing moves here, the real search is stronger "
        f"than all of them in 1 of {EMPTY + 1} cases."
    )
    if options.picture and strong:
        write_png(options.picture, pictures(light, weight, views, found, len(strong)), width=240)
        print(f"{options.picture}: added along the path (left), and without motion (right)")
    if options.save:
        save(options.save, every, level, names)
        print(f"{options.save}: {len(every)} signals, {len(strong)} of them candidates")
    return 0 if place.complete else 1


def recognise(strong: Sequence[Candidate], field: SquareField) -> tuple[dict[int, str], list[Seen]]:
    """Return the names of candidates that are known worlds, and the known worlds not found.

    The names have the number of the candidate, counted from 0.
    """
    names, missed = {}, []
    ra, dec = np.array([(candidate.ra, candidate.dec) for candidate in strong]).T
    for world in far_worlds(field, strong[0].mjd):
        away = np.hypot(*SquareField(world.ra, world.dec, 0).offsets(ra, dec))
        closest = int(np.argmin(away))
        if away[closest] < SAME:
            names[closest] = world.name
        else:
            missed.append(world)
    return names, missed


def table(strong: Sequence[Candidate], names: dict[int, str]) -> str:
    """Return the candidates as text."""
    head = f"{'signal':>10s}  {'place (J2000)':22s}{'distance':>9s}{'68 %':>14s}"
    lines = [f"{head}{'motion':>13s}{'light':>11s}"]
    for k, candidate in enumerate(strong):
        near, far = candidate.distances or (np.nan, np.nan)
        limits = f"{near:.0f} to {far:.0f}" if np.isfinite(far) else f"over {near:.0f}"
        motion = np.hypot(*(candidate.motion or (np.nan, np.nan)))
        lines.append(
            f"{k + 1:2d}{candidate.signal:6.1f} σ  {_sexagesimal(candidate.ra, candidate.dec):22s}"
            f"{candidate.distance:6.0f} AU{limits:>14s}{motion:6.2f} ″/day"
            f"{candidate.light or np.nan:7.0f} µJy  {names.get(k, 'not known')}"
        )
    return "\n".join([*lines, LEGEND])


def _sexagesimal(ra: float, dec: float) -> str:
    hours = Angle(ra, "deg").to_string(unit="hourangle", sep=":", precision=1, pad=True)
    degrees = Angle(dec, "deg").to_string(sep=":", precision=0, pad=True, alwayssign=True)
    return f"{hours} {degrees}"


def pictures(
    light: NDArray[np.floating],
    weight: NDArray[np.floating],
    views: Viewpoints,
    found: Found,
    count: int,
) -> list[list[NDArray[np.float64]]]:
    """Return two small pictures for each candidate: with its motion, and as if it stood still.

    Black is 3 σ below nothing, and white is the signal of the candidate.
    """
    visit = Visit(found.visit.field, views, weight.sum(axis=(1, 2)))
    reach, side = round(AROUND / STEP), weight.shape[1]
    border = (0, 0), (reach, reach), (reach, reach)
    light, weight = np.pad(limit(light, weight, MOST), border), np.pad(weight, border)
    rows = []
    for body in found.bodies[:count]:
        still = np.append(body[:2], [0, 0, 1e-9])
        row = []
        for path in visit.paths(np.array([body, still])):
            total, sure = np.zeros((2, 2 * reach + 1, 2 * reach + 1))
            for k, (north, west) in enumerate(np.rint(path / STEP).astype(int) + side // 2):
                if 0 <= north < side and 0 <= west < side:
                    around = np.s_[k, north : north + len(sure), west : west + len(sure)]
                    total += light[around]
                    sure += weight[around]
            row.append(total / np.sqrt(np.where(sure > 0, sure, np.nan)))
        top = row[0][reach, reach]
        rows.append(
            [np.nan_to_num((signal + 3) / (top + 3), nan=BORDER).clip(0, 1) for signal in row]
        )
    return rows


def save(path: Path, every: Sequence[Candidate], level: float, names: dict[int, str]) -> None:
    """Write all signals to a CSV file, strongest first."""
    with path.open("w", newline="", encoding="utf-8") as file:
        lines = csv.writer(file)
        lines.writerow(COLUMNS)
        for k, candidate in enumerate(every):
            near, far = candidate.distances or (np.nan, np.nan)
            east, north = candidate.motion or (np.nan, np.nan)
            lines.writerow(
                [
                    f"{candidate.signal:.2f}",
                    f"{candidate.ra:.6f}",
                    f"{candidate.dec:.6f}",
                    f"{candidate.mjd:.5f}",
                    f"{candidate.distance:.2f}",
                    f"{near:.2f}",
                    f"{far:.2f}",
                    f"{east:.4f}",
                    f"{north:.4f}",
                    f"{candidate.light or np.nan:.2f}",
                    "yes" if candidate.signal > level else "no",
                    names.get(k, ""),
                ]
            )
