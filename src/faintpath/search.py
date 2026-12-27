"""The ``faintpath search`` command: search a place for moving bodies."""

import argparse
import csv
import os
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from faintpath.archive import ArchiveError
from faintpath.chance import ALARM, LEAST, Chance, enough_searches, false_signals
from faintpath.engine import Candidate
from faintpath.limit_drawing import draw_limits
from faintpath.limits import Limits
from faintpath.motion import Viewpoints
from faintpath.options import add_place, add_visit, between, say
from faintpath.orbit_search import EDGE, MOST, Found, OrbitSearch, limit
from faintpath.pace import remember, work
from faintpath.pictures import BORDER, write_png
from faintpath.reach import holds_from
from faintpath.square import SquareField
from faintpath.stack import STEP
from faintpath.study import LARGEST, NoStudyError, Study, studies
from faintpath.subtraction import candidates
from faintpath.tracks import Visit
from faintpath.trial import PLANETS, Trial
from faintpath.worlds import Seen, far_worlds

NEAREST, FARTHEST = 30.0, 500.0
"""Usual distances in AU."""
SAME = 15.0
"""A known world closer than this many arcseconds is the candidate."""
AROUND = 60.0
"""Size of the pictures of a candidate, from its middle to the border in arcseconds."""
PROCESSES = 8
SMALLEST = 4.0
"""Side length of a field in arcminutes. The border is not searched, and in a smaller field too little
is left."""
FEWEST, MOST_PLANETS = 20, 2000
"""Numbers of synthetic planets that make sense."""
ENOUGH = 10
"""Limits are not stated with fewer planets than this."""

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
    "chance",
    "candidate",
    "known_as",
)

UNUSUAL_PLACE = """This place is unusual: false signals are much stronger than in other places, most often because
of a very bright star. Every chance stated here comes from this place alone, and is less certain."""
LEGEND = """signal: how far the light stands out, in units of the noise
place:  in the middle of the visit, seen from the centre of the Earth
68 %:   the true distance is in this range in 68 % of all cases. For a faint body with a strong
        colour only in about 60 %, and its motion can be wrong as well
motion: its own, without the shift that comes from the motion of the Earth
light:  average over all images. Usually 5 to 30 % is missing, because the model explains a part
        of a slow body as fixed light
chance: how many searches show such a strong signal although nothing moves"""


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    search = commands.add_parser(
        "search",
        help="search a place for distant bodies that move",
        description="Subtract everything that does not move at a place, then add the images of one "
        "visit along all orbits that a distant body can have. Searches with the visit in another "
        "order tell for each candidate how often chance alone looks like this. Synthetic planets, "
        "added to the same images, show which planets would have been found.",
    )
    add_place(search, detectors=(1, 2, 3), largest=LARGEST, smallest=SMALLEST)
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
    search.add_argument(
        "--planets",
        type=count_of_planets,
        metavar="NUMBER",
        default=PLANETS,
        help="synthetic planets that measure the limits of this search. More of them make the "
        f"limits more certain, and 0 leaves the limits out (default: {PLANETS})",
    )
    search.add_argument(
        "--limits",
        type=drawing_or_table,
        metavar="FILE",
        help="the limits as a drawing (a name that ends with .svg) or as a table (.csv): the "
        "smallest planets that would have been found at each distance",
    )


def usual(options: argparse.Namespace) -> bool:
    """Tell whether a search has the usual settings, so that its time says something about others."""
    settings = options.distances, options.planets, options.all_images
    return settings == ((NEAREST, FARTHEST), PLANETS, False)


def leaving(place: Study, distances: Sequence[float]) -> str:
    """Return which bodies stay in the field during the visit."""
    field, times = place.field, np.array([exposure.mjd for exposure in place.searched])
    nearest = holds_from(field.ra, field.dec, times, field.size / 2 - EDGE)
    if nearest <= distances[0]:
        return "Every body in the middle of the field stays in it during the whole visit."
    return (
        f"During this visit, a body in the middle of the field can leave it if it is nearer than "
        f"{nearest:.0f} AU.\nThen fewer images show it, and the limits below take that into account."
    )


def count_of_planets(text: str) -> int:
    """Read the number of synthetic planets."""
    number = int(text)
    if number != 0 and not FEWEST <= number <= MOST_PLANETS:
        raise argparse.ArgumentTypeError(f"must be 0, or from {FEWEST} to {MOST_PLANETS}")
    return number


def drawing_or_table(text: str) -> Path:
    """Read the name of a file whose ending tells what it shall contain."""
    path = Path(text)
    if path.suffix not in {".svg", ".csv"}:
        raise argparse.ArgumentTypeError("the name must end with .svg or .csv")
    return path


def tell(limits: Limits, path: Path | None, place: Study) -> None:
    """Print the limits of a search, and write them to a file."""
    if limits.count < ENOUGH:
        print(
            f"Its limits are not known. Only {limits.count} synthetic planets could be used, because "
            f"others have no\nroom or are beside a candidate."
        )
        return
    print(limits.text())
    if path is None:
        return
    if path.suffix == ".csv":
        limits.save(path)
    else:
        middle = _sexagesimal(place.field.ra, place.field.dec)
        title = f"What the search at {middle}, {place.when}, would have found"
        path.write_text(draw_limits(title, limits, place.field.size), encoding="utf-8")
    print(f"{path}: the smallest planets that would have been found")


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    nearest, farthest = options.distances
    if nearest >= farthest:
        say("The first distance must be smaller than the second one.")
        return 2
    searched, remains, trial, first = [], [], None, 0.0
    try:
        for place in studies(options, every=options.all_images):
            if not remains:
                first = place.started
                print(leaving(place, options.distances))
            remains.append([m.astype(np.float32) for m in place.sky.for_search(place.searched)])
            searched += place.searched
            say(f"fixed sky explained in {time.monotonic() - place.started:.0f} s")
            if options.planets:
                if trial is None:
                    trial = Trial(
                        place.field,
                        Viewpoints.of(place.searched),
                        remains[-1][1].sum(axis=(1, 2)),
                        options.distances,
                        options.planets,
                        place.parts,
                    )
                trial.add(place.sky, place.searched, *remains[-1])
                say(f"synthetic planets added, {time.monotonic() - place.started:.0f} s")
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
    false, count = [], enough_searches(search.area)
    for signals in false_signals(search, light, weight, views, detectors, found, count):
        false.append(signals)
        say(f"\r{len(false)} of {count} searches with the visit in another order", end="")
    say(f", {time.monotonic() - started:.0f} s")

    chance = Chance.of(false, search.area)
    every = candidates(found, searched)
    strong = [candidate for candidate in every if chance(candidate.signal) < ALARM]
    print(
        f"{found.orbits:,} orbits from {nearest:g} to {farthest:g} AU were tried at every place that "
        f"is at least {EDGE:.0f}″ away from the border."
    )
    names: dict[int, str] = {}
    if strong:
        asked = time.monotonic()
        try:
            names, missed = recognise(strong, place.field)
        except ArchiveError as problem:
            missed = []
            say(f"no names of known worlds: {problem}")
        first += time.monotonic() - asked  # JPL's answer says nothing about this computer
        print(table(strong, names, chance))
        print(answer(strong, chance))
        for world in missed:
            bright = "" if world.magnitude is None else f" (V {world.magnitude:g})"
            print(f"Known in this field, but not found: {world.name}{bright}")
    else:
        print("No candidate." + strongest(every, chance))
    print(
        f"In this place, chance alone reaches {chance.level():.1f} σ in 1 of {1 / ALARM:.0f} searches. "
        f"Whoever searches {1 / ALARM:.0f} places must expect one false candidate."
    )
    if chance.unusual():
        print(UNUSUAL_PLACE)
    if strong:
        print(LEGEND)
    if trial is not None:
        limits = trial.measure(search, light, weight, views, detectors, found.noise, chance.level())
        say(f"limits measured, {time.monotonic() - started:.0f} s")
        tell(limits, options.limits, place)
    if options.picture and strong:
        write_png(options.picture, pictures(light, weight, views, found, len(strong)), width=240)
        print(f"{options.picture}: added along the path (left), and without motion (right)")
    if usual(options):
        remember("search", work(place.images, options.size), time.monotonic() - first)
    if options.save:
        save(options.save, every, chance, names)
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


def share(chance: float) -> str:
    """Return a small chance in words."""
    return f"1 in {1 / chance:,.0f}" if chance >= LEAST else f"below 1 in {1 / LEAST:,.0f}"


def answer(strong: Sequence[Candidate], chance: Chance) -> str:
    """Say in plain words whether the candidates can be chance."""
    lines = []
    for k, candidate in enumerate(strong):
        own = chance(candidate.signal)
        verdict = (
            f"This can be chance: {share(own)} searches show such a signal although nothing moves."
            if own >= LEAST
            else f"Too strong for chance: {share(own)} searches."
        )
        lines.append(f"{k + 1:2d}  {verdict}")
    return "\n".join(["Could it be chance?", *lines])


def strongest(every: Sequence[Candidate], chance: Chance) -> str:
    """Return a sentence about the strongest signal if it is no candidate."""
    if not every:
        return ""
    signal = every[0].signal
    return (
        f" The strongest signal has {signal:.1f} σ. Chance alone reaches this in "
        f"{100 * chance(signal):.0f} of 100 searches."
    )


def table(strong: Sequence[Candidate], names: dict[int, str], chance: Chance) -> str:
    """Return the candidates as text."""
    head = f"{'signal':>10s}  {'place (J2000)':22s}{'distance':>9s}{'68 %':>14s}"
    lines = [f"{head}{'motion':>13s}{'light':>11s}{'chance':>17s}"]
    for k, candidate in enumerate(strong):
        near, far = candidate.distances or (np.nan, np.nan)
        limits = f"{near:.0f} to {far:.0f}" if np.isfinite(far) else f"over {near:.0f}"
        motion = np.hypot(*(candidate.motion or (np.nan, np.nan)))
        lines.append(
            f"{k + 1:2d}{candidate.signal:6.1f} σ  {_sexagesimal(candidate.ra, candidate.dec):22s}"
            f"{candidate.distance:6.0f} AU{limits:>14s}{motion:6.2f} ″/day"
            f"{candidate.light or np.nan:7.0f} µJy{share(chance(candidate.signal)):>17s}"
            f"  {names.get(k, 'not known')}"
        )
    return "\n".join(lines)


def _sexagesimal(ra: float, dec: float) -> str:
    """Return a place as hours and degrees, with minutes and seconds."""
    tenths = round(ra * 2400) % (24 * 36000)
    seconds = round(abs(dec) * 3600)
    hours = f"{tenths // 36000:02d}:{tenths // 600 % 60:02d}:{tenths % 600 / 10:04.1f}"
    degrees = f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
    return f"{hours} {'-' if dec < 0 else '+'}{degrees}"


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


def save(path: Path, every: Sequence[Candidate], chance: Chance, names: dict[int, str]) -> None:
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
                    f"{max(chance(candidate.signal), LEAST):.3g}",
                    "yes" if chance(candidate.signal) < ALARM else "no",
                    names.get(k, ""),
                ]
            )
