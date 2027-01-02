"""The ``faintpath search`` command: search a place for moving bodies."""

import argparse
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from faintpath import results
from faintpath.archive import ArchiveError
from faintpath.chance import Chance, enough_searches, false_signals
from faintpath.engine import Candidate
from faintpath.field import FieldImages
from faintpath.image_index import code
from faintpath.measurement import Recipe
from faintpath.motion import Viewpoints
from faintpath.options import add_place, add_visit, between, say
from faintpath.orbit_search import EDGE, MOST, Found, Maps, OrbitSearch, limit
from faintpath.outcome import Names, Outcome
from faintpath.pace import remember, work
from faintpath.pictures import BORDER, png
from faintpath.reach import holds_from
from faintpath.results import Result
from faintpath.square import SquareField
from faintpath.stack import STEP
from faintpath.study import LARGEST, NoStudyError, Order, StarLists, Study, Used, plan, studies
from faintpath.subtraction import candidates
from faintpath.tracks import Visit
from faintpath.trial import PLANETS, Trial
from faintpath.worlds import far_worlds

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
AGAIN = timedelta(days=30)
"""JPL is asked again for the names of known worlds if the last answer is older."""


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
        "--planets",
        type=count_of_planets,
        metavar="NUMBER",
        default=PLANETS,
        help="synthetic planets that measure the limits of this search. More of them make the "
        f"limits more certain, and 0 leaves the limits out (default: {PLANETS})",
    )
    add_files(search)


def add_files(command: argparse.ArgumentParser) -> None:
    """Add the files that show a result to a command."""
    command.add_argument(
        "--picture",
        type=Path,
        metavar="FILE",
        help="PNG file with a row for each candidate: all images added along its path (left), and "
        "added without any motion (right)",
    )
    command.add_argument(
        "--save", type=Path, metavar="FILE", help="CSV file with all candidates, also weaker ones"
    )
    command.add_argument(
        "--limits",
        type=drawing_or_table,
        metavar="FILE",
        help="the limits as a drawing (a name that ends with .svg) or as a table (.csv): the "
        "smallest planets that would have been found at each distance",
    )


@dataclass(frozen=True)
class Wish:
    """How a place is searched."""

    distances: tuple[float, float]
    """Nearest and farthest distance in AU."""
    planets: int
    """Synthetic planets that measure the limits."""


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


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    nearest, farthest = options.distances
    if nearest >= farthest:
        say("The first distance must be smaller than the second one.")
        return 2
    wish = Wish((nearest, farthest), options.planets)
    try:
        order = plan(options, every=options.all_images)
        result = results.stored(recipe(order, wish))
        if result:
            say(f"Nothing has changed since {result.made} UTC, so the stored result is shown.")
            result, missing = with_fresh_names(result), ()
        else:
            _tell_about_earlier(order, wish)
            result = calculate(order, wish)
            missing = result.missing
            results.keep(result, say)
    except NoStudyError as reason:
        return reason.code
    print(result.outcome.text())
    write(result.files(), options)
    print(f"Result {result.code}")
    for k in result.outcome.unknown[:1]:
        print(f"Is candidate {k + 1} real? Test it: faintpath evidence {result.code} {k + 1}")
    return 1 if missing else 0


def recipe(order: Order, wish: Wish, loaded: FieldImages | None = None) -> Recipe:
    """Return the recipe of a search.

    Parameters
    ----------
    order, wish
        What is searched, and how.
    loaded
        The images that were really used. Without them, the recipe says what a search would use now.
    """
    codes = {image.name: image.code for image in order.images}
    if loaded:
        codes = {name: number for name, number in codes.items() if name not in loaded.failed}
        # NASA may have exchanged an image after our list was made.
        codes |= {e.name: code(e.version) for p in loaded.pieces if (e := p.exposure).version}
    part = {image.name: image.part for image in order.images}
    settings = {
        **asdict(order.field),
        "distances": [float(distance) for distance in wish.distances],
        "planets": wish.planets,
    }
    images = {name: results.role(part[name], number) for name, number in codes.items()}
    return Recipe.now(
        "search", settings, {**dict(zip(results.STARS, order.stars.codes, strict=True)), **images}
    )


def order_of(result: Result) -> Order:
    """Return what was studied for a stored result, with the same images and stars."""
    field = result.outcome.field
    return Order(
        field=field,
        when=result.outcome.when,
        images=tuple(Used(*image) for image in result.images),
        stars=StarLists.around(field, result.releases),
        target=result.target,
        opening=result.opening,
        shown=result.shown,
        limits=result.limits,
    )


def calculate(
    order: Order, wish: Wish, look: Callable[[Study, Maps, Maps], None] = lambda *_: None
) -> Result:
    """Search a place and measure the limits of the search.

    Parameters
    ----------
    order, wish
        What is searched, and how.
    look
        Gets each study with everything that remains of its images, light and weight, before the
        search. It is for tests that want to measure something at a place that they know.
    """
    begin = time.monotonic()
    searched, remains, trial, first = [], [], None, 0.0
    for place in studies(order):
        first = first or place.started
        remains.append([m.astype(np.float32) for m in place.sky.for_search(place.searched)])
        searched += place.searched
        look(place, *remains[-1])
        say(f"fixed sky explained in {time.monotonic() - place.started:.0f} s")
        if wish.planets:
            if trial is None:
                trial = Trial(
                    place.field,
                    Viewpoints.of(place.searched),
                    remains[-1][1].sum(axis=(1, 2)),
                    wish.distances,
                    wish.planets,
                    place.parts,
                )
            trial.add(place.sky, place.searched, *remains[-1])
            say(f"synthetic planets added, {time.monotonic() - place.started:.0f} s")
    light, weight = (np.concatenate(maps) for maps in zip(*remains, strict=True))
    views = Viewpoints.of(searched)
    started = time.monotonic()
    search = OrbitSearch(
        order.field, STEP, *wish.distances, min(PROCESSES, os.process_cpu_count() or 1)
    )
    detectors = np.array([exposure.detector for exposure in searched])
    found = search(light, weight, views, detectors)
    say(f"searched in {time.monotonic() - started:.0f} s")
    false, count = [], enough_searches(search.area)
    for signals in false_signals(search, light, weight, views, detectors, found, count):
        false.append(signals)
        say(f"\r{len(false)} of {count} searches with the visit in another order", end="")
    say(f", {time.monotonic() - started:.0f} s")
    chance, limits = Chance.of(false, search.area), None
    if trial is not None:
        limits = trial.measure(search, light, weight, views, detectors, found.noise, chance.level())
        say(f"limits measured, {time.monotonic() - started:.0f} s")
    outcome = Outcome(
        field=order.field,
        when=order.when,
        distances=wish.distances,
        stays_from=holds_from(
            order.field.ra,
            order.field.dec,
            [exposure.mjd for exposure in searched],
            order.field.size / 2 - EDGE,
        ),
        orbits=found.orbits,
        signals=tuple(candidates(found, searched)),
        chance=chance,
        limits=limits,
    )
    strong = len(outcome.candidates)
    picture = png(pictures(light, weight, views, found, strong), width=240) if strong else b""
    if order.parts == 1 and (*wish.distances, wish.planets) == (NEAREST, FARTHEST, PLANETS):
        # The usual settings, so this time says something about others. JPL's answer does not.
        remember("search", work(place.images, order.field.size / 60), time.monotonic() - first)
    return Result(
        recipe=recipe(order, wish, place.loaded),
        outcome=replace(outcome, names=recognise(outcome.candidates, order.field)),
        picture=picture,
        target=order.target,
        opening=order.opening,
        made=results.now(),
        seconds=round(time.monotonic() - begin),
        shown=order.shown,
        missing=tuple(place.loaded.failed),
        limits=order.limits,
    )


def with_fresh_names(result: Result) -> Result:
    """Return a stored result in which the names of known worlds are not too old."""
    outcome = result.outcome
    if not outcome.candidates:
        return result
    asked = outcome.names.asked
    if asked and results.age(asked) < AGAIN:
        return result
    names = recognise(outcome.candidates, outcome.field)
    if not names.asked:
        say(f"The names are from {asked} UTC." if asked else "The names are not known.")
        return result
    result = replace(result, outcome=replace(outcome, names=names))
    results.keep(result, say)
    return result


def write(files: Mapping[str, bytes], options: argparse.Namespace) -> None:
    """Write the files that were asked for on the command line."""
    if options.picture and files.get(results.PICTURE):
        options.picture.write_bytes(files[results.PICTURE])
        print(f"{options.picture}: added along the path (left), and without motion (right)")
    if options.save and files.get(results.SIGNALS):
        options.save.write_bytes(files[results.SIGNALS])
        print(f"{options.save}: all signals, also those that are no candidates")
    if options.limits:
        content = files.get(results.TABLE if options.limits.suffix == ".csv" else results.DRAWING)
        if content:
            options.limits.write_bytes(content)
            print(f"{options.limits}: the smallest planets that would have been found")


def _tell_about_earlier(order: Order, wish: Wish) -> None:
    """Say why an earlier result of the same visit is not shown."""
    now = recipe(order, wish)
    earlier = results.latest(now)
    if earlier:
        say(
            f"Result {earlier.code} from {earlier.made} UTC is not shown, because something has "
            f"changed: {', '.join(results.changes(earlier.recipe, now))}."
        )


def recognise(strong: Sequence[Candidate], field: SquareField) -> Names:
    """Ask JPL which candidates are known worlds, and which known worlds were not found."""
    if not strong:
        return Names({})
    try:
        worlds = far_worlds(field, strong[0].mjd)
    except ArchiveError as problem:
        say(f"no names of known worlds: {problem}")
        return Names({})
    names, missed = {}, []
    ra, dec = np.array([(candidate.ra, candidate.dec) for candidate in strong]).T
    for world in worlds:
        away = np.hypot(*SquareField(world.ra, world.dec, 0).offsets(ra, dec))
        closest = int(np.argmin(away))
        if away[closest] < SAME:
            names[closest] = world.name
        else:
            missed.append(world)
    return Names(names, tuple(missed), results.now())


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
