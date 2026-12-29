"""Options that several commands share: a target, detectors, a range of days and a visit."""

import argparse
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.time import Time
from numpy.typing import NDArray

from faintpath import archive
from faintpath.archive import DETECTORS, ArchiveError, ImageEntry
from faintpath.index_update import current, find_images
from faintpath.positions import PositionError
from faintpath.square import SquareField
from faintpath.target import Target, TargetError, find_target, today
from faintpath.visits import days, visits
from faintpath.worlds import World

STILL = 0.1
"""A target that moves less than this share of half the field counts as fixed."""
DIGITS = 4
"""Of the middle of a field around a moving target, in degrees. The last one is 0.36 arcseconds."""


def add_place(
    command: argparse.ArgumentParser,
    detectors: tuple[int, ...] = DETECTORS,
    largest: float = 60.0,
    smallest: float = 1.0,
) -> None:
    """Add a target, a size, detectors and days to a command."""
    add_target(command)
    command.add_argument(
        "--size",
        type=between(smallest, largest),
        default=10.0,
        help=f"side length in arcminutes, from {smallest:g} to {largest:g} (default: 10)",
    )
    add_limits(command, detectors)


def add_limits(command: argparse.ArgumentParser, detectors: tuple[int, ...] = DETECTORS) -> None:
    """Add the choice of detectors and days to a command."""
    command.add_argument(
        "--detectors",
        type=_detectors,
        default=detectors,
        help="for example 123, from short to long wavelengths "
        f"(default: {''.join(map(str, detectors))})",
    )
    command.add_argument("--from", dest="first", type=_day, help="first day, like 2026-01-31")
    command.add_argument("--to", dest="last", type=_day, help="last day")


def add_target(command: argparse.ArgumentParser) -> None:
    """Add a target to a command."""
    command.add_argument(
        "target",
        nargs="+",
        help="a position like 27.35 -0.157, or the name of a star, a brown dwarf, a galaxy, a "
        "planet, an asteroid or a comet, like Eris or 'WISE 0855'",
    )


def add_visit(command: argparse.ArgumentParser, what: str) -> None:
    """Add the choice of a visit to a command."""
    command.add_argument(
        "--visit",
        type=int,
        metavar="NUMBER",
        help=f"the visit {what} (default: the one with the most images). The first one has the "
        f"number 1",
    )


def with_minus(arguments: Sequence[str]) -> list[str]:
    """Return arguments in which a declination like -07d14m is not taken for an option."""
    return ["−" + text[1:] if re.match(r"-\.?\d.*[^\d.]", text) else text for text in arguments]


class QuestionError(Exception):
    """What the user typed has no answer. The message says why, and what to type instead."""


@dataclass(frozen=True)
class Found:
    """A target, the field around it, and its images."""

    target: Target
    field: SquareField
    entries: list[ImageEntry]
    """All images that show the field or a part of it, from all visits."""
    shown: list[ImageEntry]
    """All images that show the target. For a target that does not move, the same as `entries`."""
    chosen: NDArray[np.intp]
    """Numbers of the `entries` of one visit."""
    number: int
    """Number of this visit, counted from 1."""
    count: int
    """Visits of the target."""
    stays: bool
    """Whether the target is in the middle of the field in all visits."""
    limits: Mapping[str, Any]
    """Which images were asked for: `detectors`, and the `first` and `last` moment."""

    @property
    def when(self) -> str:
        """First and last day of the visit."""
        return days(*(self.entries[k].mjd for k in self.chosen[[0, -1]]))


def find(options: argparse.Namespace) -> Found:
    """Return the target that was asked for, a field around it, and the images that show it.

    The field of a moving target is where the target is at the average time of the images.
    """
    try:
        target = find_target(" ".join(options.target))
    except PositionError as problem:
        raise QuestionError(f"This position cannot be read: {problem}.") from problem
    except TargetError as problem:
        raise QuestionError(str(problem)) from problem
    print(introduction(target))
    for hint in target.hints:
        print(f"Note: {hint}")
    size, wanted = options.size * 60, getattr(options, "visit", None)
    last = None if options.last is None else options.last + 1  # to the end of that day
    limits = {"detectors": options.detectors, "first": options.first, "last": last}
    if not target.moves:
        field = SquareField(*_place(target, today()), size)
        entries = find_images(field, **limits, say=say)
        parts = visits([entry.mjd for entry in entries])
        number = _number(parts, wanted)
        chosen = parts[number - 1] if parts else np.zeros(0, np.intp)
        return Found(target, field, entries, entries, chosen, number, len(parts), True, limits)

    listed = current(say)
    if listed is not None:
        shown = listed.entries(listed.follow(target.places, **limits))
    elif isinstance(target.body, World):
        raise ArchiveError("Without the list of all images, a moving body cannot be found in them.")
    else:
        say("Asking NASA's image search instead.")
        point = SquareField(*_place(target, today()), 0.0)
        shown = archive.find_images(point, **limits)
    times = np.array([entry.mjd for entry in shown])
    parts = visits(times)
    if not parts:
        field = SquareField(*_place(target, today()), size)
        return Found(target, field, [], [], np.zeros(0, np.intp), 0, 0, False, limits)
    number = _number(parts, wanted)
    # The search counts from the average time of the images. In a visit with a few early images this
    # is many days after the time half-way, and a near body is in another field then.
    middle = times[parts[number - 1]].mean()
    # JPL improves the orbits all the time. Without rounding, each time would give another field.
    field = SquareField(*(round(value, DIGITS) for value in _place(target, middle)), size)
    entries = (
        archive.find_images(field, **limits)
        if listed is None
        else listed.entries(listed.find(field, **limits))
    )
    around = visits([entry.mjd for entry in entries])
    spans = [np.array([entries[k].mjd for k in part[[0, -1]]]) for part in around]
    nearest = int(np.argmin([np.abs(span - middle).max() for span in spans]))
    away = np.hypot(*field.offsets(*target.places(times)))
    stays = bool(np.nan_to_num(away, nan=np.inf).max() < STILL * size / 2)
    return Found(target, field, entries, shown, around[nearest], number, len(parts), stays, limits)


def where(found: Found) -> str:
    """Return where the field of a moving target is, and whether the target leaves it."""
    field, name = found.field, found.target.name
    text = (
        f"Middle of the field: {field.ra:.{DIGITS}f} {field.dec:+.{DIGITS}f}, the place of {name} in the middle "
        f"of this visit."
    )
    times = np.array([found.entries[k].mjd for k in found.chosen])
    away = np.abs(field.offsets(*found.target.places(times)))
    inside = np.nan_to_num(away, nan=np.inf).max(axis=0) <= field.size / 2
    if not inside.all():
        text += f"\nNote: {name} is in this field in only {inside.sum()} of {len(inside)} images."
    return text


def introduction(target: Target) -> str:
    """Return what a target is and where its place comes from, in one line."""
    if target.kind == "position":
        return f"Position: {target.source}"
    values = "place and motion" if target.moves else "place"
    also = f" (also {target.also})" if target.also else ""
    return f"{target.name}{also}: {target.kind}, {values} from {target.source}"


def _place(target: Target, mjd: float) -> tuple[float, float]:
    ra, dec = target.places(mjd)
    return float(ra[0]), float(dec[0])


def _number(parts: Sequence[NDArray[np.intp]], wanted: int | None) -> int:
    """Return the number of the wanted visit, or of the one with the most images."""
    if not parts:
        return 0
    if wanted is None:
        return int(np.argmax([len(part) for part in parts])) + 1
    if not 1 <= wanted <= len(parts):
        there = "is only 1 visit" if len(parts) == 1 else f"are {len(parts)} visits"
        raise QuestionError(f"There {there}.")
    return wanted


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
