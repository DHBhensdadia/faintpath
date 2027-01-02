"""The ``faintpath bench worlds`` command: search all known bodies that are bright enough."""

import argparse
import re
from collections.abc import Iterable
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from sys import stderr

from faintpath.archive import ArchiveError
from faintpath.bench.world_drawing import draw
from faintpath.bench.world_report import Report, rows
from faintpath.bench.world_search import examine, read, store
from faintpath.bench.worlds import Appearance, Plan, path_of, question
from faintpath.image_index import ImageList
from faintpath.index_update import current
from faintpath.options import say
from faintpath.results import ResultError
from faintpath.study import NoStudyError

PLAN = "plan.json"
"""File in the folder that says what is searched."""
PAGE, TABLE, DRAWING = "known-worlds.md", "known-worlds.csv", "known-worlds.svg"


def add_to(actions: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the bench."""
    worlds = actions.add_parser(
        "worlds",
        help="search all known bodies beyond 30.5 AU that are bright enough",
        description="Search every known body beyond 30.5 AU that is bright enough, in every visit, "
        "without telling the search that it is there. Then compare how many were found with how many "
        "our limits promise.",
    )
    steps = worlds.add_subparsers(dest="step", required=True)

    plan = steps.add_parser("plan", help="find all bodies and visits, and write them into a file")
    run = steps.add_parser("run", help="search the visits that have no result yet, then show all")
    show = steps.add_parser("show", help="compare the results with our limits")
    for step in (plan, run, show):
        step.add_argument("folder", type=Path, help="where plan and results are")
    for step in (plan, run):
        step.add_argument(
            "--again", action="store_true", help="also search the visits that have a result"
        )
    run.add_argument(
        "--part",
        type=part_of,
        metavar="NUMBER/OF",
        help="only this part of the searches in the plan of the folder, like 2/10. So several "
        "computers can share them",
    )
    show.add_argument(
        "--out",
        type=Path,
        metavar="FOLDER",
        help=f"where to write the page ({PAGE}), all numbers ({TABLE}) and the drawing ({DRAWING})",
    )


def part_of(text: str) -> tuple[int, int]:
    """Read something like 2/10."""
    known = re.fullmatch(r"(\d+)/(\d+)", text)
    if not known or not 1 <= int(known[1]) <= int(known[2]):
        raise argparse.ArgumentTypeError("must be like 2/10")
    return int(known[1]), int(known[2])


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    folder: Path = options.folder
    if options.step == "show":
        return _show(folder, options.out)
    try:
        images = current(say)
        if images is None:
            return 1
        if options.step == "run" and options.part:
            plan = Plan.read(folder / PLAN)
        else:
            plan = _plan(folder, images, again=options.again)
            print(plan.text())
    except (ArchiveError, OSError) as problem:
        say(str(problem))
        return 1
    wanted = [one for one in plan.searched if one.wanted]
    if options.step == "plan":
        print(f"{len(wanted)} searches to do")
        return 0
    if options.part:
        number, count = options.part
        # Visits of the same body stay together, because each computer has to ask JPL for its path.
        ends = [round(k * len(wanted) / count) for k in (number - 1, number)]
        wanted = [one for one in wanted[slice(*ends)] if not _done(folder, one)]
    failed = _search(folder, wanted, images)
    code = 0 if options.part else _show(folder, None)
    return 1 if failed else code


def _plan(folder: Path, images: ImageList, *, again: bool) -> Plan:
    """Find all visits, and decide which ones have to be searched."""
    plan = Plan.made(images, say)
    visits = tuple(
        replace(one, wanted=not one.left_out and (again or outdated(folder, one, images)))
        for one in plan.visits
    )
    plan = replace(plan, visits=visits)
    plan.write(folder / PLAN)
    return plan


def outdated(folder: Path, one: Appearance, images: ImageList) -> bool:
    """Return whether a visit has no result, or one from images that are not the same any more."""
    path = file_of(folder, one)
    if not path.exists():
        return True
    try:
        result, _ = read(path)
    except ResultError as problem:
        say(str(problem))
        return True
    return bool(result.missing) or bool(
        images.differences([(name, number) for name, _, number in result.images])
    )


def _done(folder: Path, one: Appearance) -> bool:
    """Return whether a visit was searched after the plan was made. So a part can be continued."""
    path = file_of(folder, one)
    return path.exists() and path.stat().st_mtime > (folder / PLAN).stat().st_mtime


def file_of(folder: Path, one: Appearance) -> Path:
    """Return the file of one search."""
    return folder / f"{one.key}.zip"


def _search(folder: Path, wanted: Iterable[Appearance], images: ImageList) -> int:
    """Search some visits and return how many of them failed."""
    wanted = list(wanted)
    failed = 0
    for number, one in enumerate(wanted, 1):
        begin = datetime.now(UTC)
        say(f"{number} of {len(wanted)}: {one.name}, {one.day}")
        try:
            world = path_of(one.number, images)
            with redirect_stdout(stderr):
                result, truth = examine(one, world, question(one, world, images))
        except (ArchiveError, MemoryError, NoStudyError, ValueError) as problem:
            say(f"{one.name}, {one.day} failed: {problem}")
            failed += 1
            continue
        store(file_of(folder, one), result, truth)
        signal = truth.found is not None and result.outcome.candidates[truth.found].signal
        words = f"found with {signal:.1f} σ" if signal else "not found"
        seconds = (datetime.now(UTC) - begin).total_seconds()
        print(f"{one.name}, {one.day}: {words}, {seconds:.0f} s", flush=True)
    return failed


def _show(folder: Path, out: Path | None) -> int:
    """Compare all results of a folder with our limits."""
    try:
        plan = Plan.read(folder / PLAN)
    except (OSError, ValueError) as problem:
        say(str(problem))
        return 1
    searches = []
    # A visit can get another first day when NASA exchanges images. Its old result does not count.
    for path in (file_of(folder, one) for one in plan.searched):
        if not path.exists():
            continue
        try:
            searches.append(read(path))
        except ResultError as problem:
            say(str(problem))
    report = Report(rows(searches), plan)
    print(report.summary())
    if out:
        out.mkdir(parents=True, exist_ok=True)
        for name, text in {
            PAGE: report.page(DRAWING),
            TABLE: report.csv(),
            DRAWING: draw(report.rows),
        }.items():
            (out / name).write_text(text, "utf-8", newline="\n")
        print(f"Written: {', '.join(str(out / name) for name in (PAGE, TABLE, DRAWING))}")
    return 0
