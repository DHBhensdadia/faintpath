"""The ``faintpath bench`` command."""

import argparse
import os
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from faintpath.bench import evidence_command, world_command
from faintpath.bench.fields import FieldPlan, fetch_field, field_names
from faintpath.bench.run import FULL, QUICK, examine
from faintpath.bench.scores import comparison_table, load, save, score_table
from faintpath.engine import Engine

USES = "locked-fields.md"
"""Every use of the locked fields is written into this file, next to the results."""


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    bench = commands.add_parser(
        "bench",
        help="measure how faint a planet a search engine finds",
        description="Measure how faint a planet a search engine finds in fixed test fields.",
    )
    actions = bench.add_subparsers(dest="action", required=True)

    fetch = actions.add_parser("fetch", help="download the images of the test fields")
    fetch.add_argument("fields", nargs="*", help="names of fields (default: all open ones)")
    fetch.add_argument("--locked", action="store_true", help="also the locked fields")

    run = actions.add_parser("run", help="test an engine and print its scores")
    run.add_argument("fields", nargs="*", help="names of fields (default: all open ones)")
    run.add_argument("--engine", default="baseline", help="name of the engine")
    run.add_argument("--quick", action="store_true", help="few planets, for a first look")
    run.add_argument("--out", type=Path, help="file for the results (JSON)")
    run.add_argument(
        "--processes", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="at the same time"
    )
    run.add_argument(
        "--locked",
        metavar="REASON",
        help="use the locked fields instead. They are for final checks only: whoever improves an "
        "engine with them makes them useless. The reason is written down before the test starts",
    )

    show = actions.add_parser("show", help="print the scores in a file of results")
    show.add_argument("results", type=Path)

    compare = actions.add_parser("compare", help="compare two engines on the same planets")
    compare.add_argument("old", type=Path)
    compare.add_argument("new", type=Path)

    world_command.add_to(actions)
    evidence_command.add_to(actions)


def execute(options: argparse.Namespace, engines: Mapping[str, Callable[[], Engine]]) -> int:
    """Do what the command line asks for and return the exit code."""
    match options.action:
        case "fetch":
            names = options.fields or field_names() + options.locked * field_names(locked=True)
            for name in names:
                _say(f"{name} ...")
                fetch_field(FieldPlan.read(name))
        case "run":
            return _run(options, engines)
        case "show":
            print(score_table(load(options.results)))
        case "compare":
            print(comparison_table(load(options.old), load(options.new)))
        case "worlds":
            return world_command.execute(options)
        case "evidence":
            return evidence_command.execute(options)
    return 0


def _run(options: argparse.Namespace, engines: Mapping[str, Callable[[], Engine]]) -> int:
    if options.engine not in engines:
        _say(f"unknown engine {options.engine}. There are: {', '.join(engines)}")
        return 2
    locked = options.locked is not None
    plans = [FieldPlan.read(name) for name in options.fields or field_names(locked=locked)]
    if any(plan.locked for plan in plans) != locked or (locked and not options.locked.strip()):
        _say("locked fields need --locked with a reason, and are never mixed with open ones")
        return 2
    if locked:
        if not options.out:
            _say("results of locked fields have to be kept, use --out")
            return 2
        _write_down(options.out.parent / USES, options)
    results = []
    for plan in plans:
        size = QUICK if options.quick else FULL
        engine = engines[options.engine]()
        results.append(
            examine(
                engine,
                plan,
                size,
                processes=options.processes,
                report=lambda step, name=plan.name: _say(f"{name}: {step}"),
            )
        )
        if options.out:
            save(results, options.out)
    print(score_table(results))
    return 0


def _write_down(path: Path, options: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            "# Uses of the locked fields\n\n| Date | Engine | Reason |\n|---|---|---|\n"
        )
    with path.open("a") as log:
        reason = " ".join(options.locked.replace("|", "/").split())
        log.write(f"| {datetime.now(UTC):%Y-%m-%d} | {options.engine} | {reason} |\n")


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)
