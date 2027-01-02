"""The ``faintpath bench evidence`` command: how often the evidence for a candidate is wrong."""

import argparse
import json
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from sys import stderr

from faintpath.archive import ArchiveError
from faintpath.bench.evidence_cases import Case, cases, failures
from faintpath.bench.evidence_report import page, table
from faintpath.bench.world_command import part_of
from faintpath.index_update import current
from faintpath.options import say

PAGE, TABLE = "evidence.md", "evidence.csv"


def add_to(actions: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the bench."""
    evidence = actions.add_parser(
        "evidence",
        help="test the evidence for candidates with signals whose truth is known",
        description="Ask for the evidence of known bodies without telling their names, of signals "
        "that chance explains, and of bodies that are planted into the images of all visits. Then "
        "count how often the answer is wrong.",
    )
    steps = evidence.add_subparsers(dest="step", required=True)
    run = steps.add_parser("run", help="test the signals of stored searches")
    run.add_argument("searches", type=Path, help="folder with files of searches")
    run.add_argument(
        "--part",
        type=part_of,
        default=(1, 1),
        metavar="NUMBER/OF",
        help="only this part of the searches, like 2/10. So several computers can share them",
    )
    show = steps.add_parser("show", help="count the answers")
    show.add_argument("--out", type=Path, metavar="FOLDER", help=f"where to write {PAGE}, {TABLE}")
    for step in (run, show):
        step.add_argument("folder", type=Path, help="where the answers are")


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    return _run(options) if options.step == "run" else _show(options)


def _run(options: argparse.Namespace) -> int:
    """Test a part of all searches, and continue where an earlier run has stopped."""
    try:
        listed = current(say)
    except ArchiveError as problem:
        say(str(problem))
        return 1
    if listed is None:
        return 1
    options.folder.mkdir(parents=True, exist_ok=True)
    part, count = options.part
    searches = list(enumerate(sorted(options.searches.glob("*.zip"))))[part - 1 :: count]
    failed = 0
    for number, path in searches:
        done = options.folder / f"{path.stem}.done"
        if done.exists():
            continue
        begin = datetime.now(UTC)
        try:
            with redirect_stdout(stderr):
                found = list(cases(path, number, listed, say))
        except failures() as problem:
            say(f"{path.stem} failed: {problem!r}")
            failed += 1
            continue
        for case in found:
            (options.folder / f"{case.key}.json").write_text(
                json.dumps(case.numbers(), ensure_ascii=False, allow_nan=False), encoding="utf-8"
            )
        done.touch()
        seconds = (datetime.now(UTC) - begin).total_seconds()
        answers = ", ".join(f"{case.kind}: {case.evidence.answer}" for case in found) or "no case"
        print(f"{path.stem}: {answers}, {seconds:.0f} s", flush=True)
    return 1 if failed else 0


def _show(options: argparse.Namespace) -> int:
    """Count how often the answers are right and wrong."""
    found = [
        Case.of(json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(options.folder.glob("*.json"))
    ]
    if not found:
        say(f"There are no answers in {options.folder}.")
        return 1
    text = page(found)
    print(text)
    if options.out:
        options.out.mkdir(parents=True, exist_ok=True)
        (options.out / PAGE).write_text(text, "utf-8", newline="\n")
        (options.out / TABLE).write_text(table(found), "utf-8", newline="\n")
    return 0
