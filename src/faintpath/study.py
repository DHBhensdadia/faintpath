"""Study a place: choose a visit, load the images, and explain everything that does not move."""

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from faintpath.archive import ArchiveError, ImageEntry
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


def add_visit(command: argparse.ArgumentParser, what: str) -> None:
    """Add the choice of a visit to a command."""
    command.add_argument(
        "--visit",
        type=int,
        metavar="NUMBER",
        help=f"the visit {what} (default: the one with the most images). The first one has the "
        f"number 1",
    )


def study(options: argparse.Namespace) -> Study | int:
    """Study the place that was asked for. Return the exit code if this is not possible."""
    try:
        field, entries = find(options)
        if not entries:
            print("No image shows this place.")
            return 0
        times = np.array([entry.mjd for entry in entries])
        parts = visits(times)
        if len(parts) < 2:
            say("All images are from one visit. What moves is only known after a second one.")
            return 1
        number = options.visit or int(np.argmax([len(part) for part in parts])) + 1
        if not 1 <= number <= len(parts):
            say(f"There are {len(parts)} visits.")
            return 2
        chosen = parts[number - 1]
        when = days(*times[chosen[[0, -1]]])
        print(f"Visit {number} of {len(parts)}: {when}, {len(chosen)} of {len(entries)} images")

        used = spread(entries, chosen)
        if len(used) < len(entries):
            say(f"Too many images: {len(used)} are used, spread evenly over time.")
            entries, chosen = [entries[k] for k in used], np.flatnonzero(np.isin(used, chosen))

        # Stars outside also shine into the field.
        wide = SquareField(field.ra, field.dec, field.size + 2 * (MARGIN + 6) * STEP)
        names = [entry.name for entry in entries]
        images = load_field(names, wide, lambda n: say(f"\r{n} of {len(names)}", end=""))
        say("")
        for name, reason in images.failed.items():
            say(f"not loaded: {name}: {reason}")
        started = time.monotonic()
        searched = {entries[k].name for k in chosen}
        sky = FixedSky.fit(field, images.pieces, searched, field_stars(wide, FAINTEST)[0], say)
    except (ArchiveError, ValueError) as problem:
        say(str(problem))
        return 1
    for detector, reason in sky.skipped.items():
        say(f"detector {detector} is left out: {reason}")
    exposures = [piece.exposure for piece in images.pieces if piece.exposure.name in searched]
    return Study(field, sky, exposures, when, not images.failed, started)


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
