"""The ``faintpath`` command."""

import argparse
from collections.abc import Callable, Sequence

from faintpath import images, index_command, known_stars, planet, search, sky
from faintpath.baseline import Baseline
from faintpath.bench import command as bench
from faintpath.engine import Engine
from faintpath.environment import software_versions
from faintpath.subtraction import Subtraction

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
    images.add_to(commands)
    known_stars.add_to(commands)
    sky.add_to(commands)
    search.add_to(commands)
    planet.add_to(commands)
    index_command.add_to(commands)
    bench.add_to(commands)
    options = parser.parse_args(argv)
    if options.version:
        for name, number in software_versions().items():
            print(f"{name} {number}")
        return 0
    if options.command == "images":
        return images.execute(options)
    if options.command == "stars":
        return known_stars.execute(options)
    if options.command == "sky":
        return sky.execute(options)
    if options.command == "search":
        return search.execute(options)
    if options.command == "planet":
        return planet.execute(options)
    if options.command == "index":
        return index_command.execute(options)
    if options.command == "bench":
        return bench.execute(options, ENGINES)
    parser.print_help()
    return 0
