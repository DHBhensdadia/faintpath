"""Study a place: choose a visit, load the images, and explain everything that does not move."""

import argparse
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from faintpath.archive import ArchiveError, ImageEntry
from faintpath.copies import bright_stars, without_copies
from faintpath.exposure import Exposure
from faintpath.field import load_field
from faintpath.fixedsky import FixedSky
from faintpath.options import find, say
from faintpath.square import SquareField
from faintpath.stack import MARGIN, STEP
from faintpath.stars import field_stars
from faintpath.visits import days, visits

LARGEST = 15.0
"""Side length in arcminutes. This size needs 6 to 7 GB of memory with 250 images and 400 stars."""
MOST_IMAGES = 60, 90
"""Images of one detector that are used, from the visit and from all others. Close to the poles of the
ecliptic there are thousands, and no computer can hold them all."""
FAINTEST = 20.0
"""G magnitude of the faintest stars that are taken from Gaia."""


@dataclass(frozen=True)
class Study:
    """A place whose fixed sky is known."""

    field: SquareField
    sky: FixedSky
    searched: list[Exposure]
    """The images of the visit."""
    when: str
    """First and last day of the visit."""
    complete: bool
    """Whether all images could be loaded."""
    started: float
    """When all images were there, in seconds of the clock `time.monotonic`."""
    parts: int = 1
    """The images of the visit are shared among this many studies."""


def add_visit(command: argparse.ArgumentParser, what: str) -> None:
    """Add the choice of a visit to a command."""
    command.add_argument(
        "--visit",
        type=int,
        metavar="NUMBER",
        help=f"the visit {what} (default: the one with the most images). The first one has the "
        f"number 1",
    )


class NoStudyError(Exception):
    """The place cannot be studied. The reason was already printed."""

    def __init__(self, code: int) -> None:
        """Remember the exit code of the command."""
        super().__init__(code)
        self.code = code


def study(options: argparse.Namespace) -> Study | int:
    """Study the place that was asked for. Return the exit code if this is not possible."""
    try:
        return next(studies(options))
    except NoStudyError as reason:
        return reason.code


def studies(options: argparse.Namespace, *, every: bool = False) -> Iterator[Study]:
    """Study the place that was asked for.

    Parameters
    ----------
    options
        From the command line.
    every
        Whether to use all images of the visit. If they are too many for one study, there are
        several, and each has a part of the images from the whole time of the visit.
    """
    try:
        field, entries = find(options)
        if not entries:
            print("No image shows this place.")
            raise NoStudyError(0)
        times = np.array([entry.mjd for entry in entries])
        parts = visits(times)
        if len(parts) < 2:
            say("All images are from one visit. What moves is only known after a second one.")
            raise NoStudyError(1)
        number = options.visit or int(np.argmax([len(part) for part in parts])) + 1
        if not 1 <= number <= len(parts):
            say(f"There are {len(parts)} visits.")
            raise NoStudyError(2)
        chosen = parts[number - 1]
        when = days(*times[chosen[[0, -1]]])
        print(f"Visit {number} of {len(parts)}: {when}, {len(chosen)} of {len(entries)} images")

        used = np.array(spread(entries, chosen))
        inside = np.isin(used, chosen)
        others = {entries[k].name for k in used[~inside]}
        groups = in_groups(entries, chosen) if every else [used[inside]]
        count = sum(len(group) for group in groups)
        if count + len(others) < len(entries):
            say(
                f"Too many images: {count} of this visit and {len(others)} others are used, spread "
                f"evenly over time."
            )
        if len(groups) > 1:
            say(f"The images of this visit are studied in {len(groups)} groups.")

        # Stars outside also shine into the field.
        wide = SquareField(field.ra, field.dec, field.size + 2 * (MARGIN + 6) * STEP)
        own = [{entries[k].name for k in group} for group in groups]
        names = [entry.name for entry in entries if entry.name in others.union(*own)]
        images = load_field(names, wide, lambda n: say(f"\r{n} of {len(names)}", end=""))
        say("")
        for name, reason in images.failed.items():
            say(f"not loaded: {name}: {reason}")
        started = time.monotonic()
        stars = field_stars(wide, FAINTEST)[0]
        exposures = without_copies([p.exposure for p in images.pieces], bright_stars(wide))
        marked = [
            replace(piece, exposure=exposure)
            for piece, exposure in zip(images.pieces, exposures, strict=True)
        ]
        for searched in own:
            pieces = [p for p in marked if p.exposure.name in searched | others]
            sky = FixedSky.fit(field, pieces, searched, stars, say)
            for detector, reason in sky.skipped.items():
                say(f"detector {detector} is left out: {reason}")
            shown = [piece.exposure for piece in pieces if piece.exposure.name in searched]
            yield Study(field, sky, shown, when, not images.failed, started, len(own))
    except (ArchiveError, ValueError) as problem:
        say(str(problem))
        raise NoStudyError(1) from problem


def spread(entries: Sequence[ImageEntry], chosen: NDArray[np.intp]) -> list[int]:
    """Return the numbers of the images to use. If there are too many, take them evenly."""
    inside = np.isin(np.arange(len(entries)), chosen)
    detectors = np.array([entry.detector for entry in entries])
    used = []
    for detector in np.unique(detectors):
        for own, most in zip((inside, ~inside), MOST_IMAGES, strict=True):
            numbers = np.flatnonzero(own & (detectors == detector))
            steps = np.linspace(0, len(numbers) - 1, min(most, len(numbers)))
            used.extend(numbers[np.rint(steps).astype(int)].tolist())
    return sorted(used)


def in_groups(entries: Sequence[ImageEntry], chosen: NDArray[np.intp]) -> list[NDArray[np.intp]]:
    """Return the numbers of all images of a visit, in groups that one study can hold.

    Each group covers the whole visit, so that a planet moves away from its place in all of them.
    """
    detectors = np.array([entries[k].detector for k in chosen])
    own = [chosen[detectors == detector] for detector in np.unique(detectors)]
    count = -(-max(len(numbers) for numbers in own) // MOST_IMAGES[0])
    return [np.sort(np.concatenate([part[k::count] for part in own])) for k in range(count)]
