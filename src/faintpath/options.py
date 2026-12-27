"""Options that several commands share: a place in the sky, detectors and a range of days."""

import argparse
import sys
from collections.abc import Callable

from astropy.time import Time

from faintpath.archive import DETECTORS, ImageEntry
from faintpath.index_update import find_images
from faintpath.square import SquareField


def add_place(
    command: argparse.ArgumentParser,
    detectors: tuple[int, ...] = DETECTORS,
    largest: float = 60.0,
    smallest: float = 1.0,
) -> None:
    """Add a place, a size, detectors and days to a command."""
    command.add_argument("ra", type=between(0, 360), help="right ascension in degrees")
    command.add_argument("dec", type=between(-90, 90), help="declination in degrees")
    command.add_argument(
        "--size",
        type=between(smallest, largest),
        default=10.0,
        help=f"side length in arcminutes, from {smallest:g} to {largest:g} (default: 10)",
    )
    command.add_argument(
        "--detectors",
        type=_detectors,
        default=detectors,
        help="for example 123, from short to long wavelengths "
        f"(default: {''.join(map(str, detectors))})",
    )
    command.add_argument("--from", dest="first", type=_day, help="first day, like 2026-01-31")
    command.add_argument("--to", dest="last", type=_day, help="last day")


def find(options: argparse.Namespace) -> tuple[SquareField, list[ImageEntry]]:
    """Return the field that was asked for, and the images that show it."""
    field = SquareField(options.ra, options.dec, options.size * 60)
    last = None if options.last is None else options.last + 1  # to the end of that day
    entries = find_images(
        field, detectors=options.detectors, first=options.first, last=last, say=say
    )
    return field, entries


def between(low: float, high: float) -> Callable[[str], float]:
    """Return a function that reads a number and refuses it outside of a range."""

    def read(text: str) -> float:
        value = float(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{text} is not between {low:g} and {high:g}")
        return value

    return read


def say(text: str, end: str = "\n") -> None:
    """Tell the user something that is not a result."""
    print(text, file=sys.stderr, flush=True, end=end)


def _detectors(text: str) -> tuple[int, ...]:
    chosen = tuple(sorted({int(digit) for digit in text}))
    if not chosen or not set(chosen) <= set(DETECTORS):
        raise argparse.ArgumentTypeError("the detectors have the numbers 1 to 6")
    return chosen


def _day(text: str) -> float:
    return float(Time(text, scale="utc").mjd)
