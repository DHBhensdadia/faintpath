"""The ``faintpath`` command."""

import argparse
from collections.abc import Sequence

from faintpath.environment import software_versions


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
    options = parser.parse_args(argv)
    if options.version:
        for name, number in software_versions().items():
            print(f"{name} {number}")
        return 0
    parser.print_help()
    return 0
