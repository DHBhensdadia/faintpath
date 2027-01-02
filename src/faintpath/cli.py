"""The ``faintpath`` command."""

import argparse
import sys
from collections.abc import Callable, Sequence

from faintpath import (
    detectors_command,
    evidence_command,
    find_command,
    images,
    index_command,
    known_stars,
    planet,
    results_command,
    search,
    sky,
    spectrum_command,
    watch,
)
from faintpath.baseline import Baseline
from faintpath.bench import command as bench
from faintpath.engine import Engine
from faintpath.environment import software_versions
from faintpath.options import QuestionError, say, with_minus
from faintpath.subtraction import Subtraction

COMMANDS = {
    "find": find_command,
    "images": images,
    "stars": known_stars,
    "sky": sky,
    "watch": watch,
    "detectors": detectors_command,
    "spectrum": spectrum_command,
    "search": search,
    "evidence": evidence_command,
    "results": results_command,
    "planet": planet,
    "index": index_command,
}
"""All commands but the bench, in the order of the help."""
ENGINES: dict[str, Callable[[], Engine]] = {"baseline": Baseline, "fixed-sky": Subtraction}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit code."""
    parser = argparse.ArgumentParser(
        prog="faintpath",
        description="Search NASA SPHEREx images for faint moving objects.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="show the versions of faintpath and its libraries, for reports and bug reports",
    )
    commands = parser.add_subparsers(dest="command", title="commands")
    for module in COMMANDS.values():
        module.add_to(commands)
    bench.add_to(commands)
    options = parser.parse_args(with_minus(sys.argv[1:] if argv is None else argv))
    if options.version:
        for name, number in software_versions().items():
            print(f"{name} {number}")
        return 0
    try:
        if options.command:
            return run(options)
    except QuestionError as problem:
        say(str(problem))
        return 2
    parser.print_help()
    return 0


def run(options: argparse.Namespace) -> int:
    """Run the chosen command and return its exit code."""
    if options.command == "bench":
        return bench.execute(options, ENGINES)
    return COMMANDS[options.command].execute(options)
