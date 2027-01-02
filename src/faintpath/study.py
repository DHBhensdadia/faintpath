"""Study a place: choose a visit, load the images, and explain everything that does not move."""

import argparse
import hashlib
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from dataclasses import field as made_by
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from faintpath.archive import ArchiveError, ImageEntry
from faintpath.copies import bright_stars, without_copies
from faintpath.exposure import Exposure
from faintpath.field import FieldImages
from faintpath.fixedsky import FixedSky
from faintpath.options import Found, find, introduction, say, where
from faintpath.pieces import load_pieces
from faintpath.square import SquareField
from faintpath.stack import MARGIN, STEP
from faintpath.stars import DR4, Stars, field_stars
from faintpath.target import Target, from_earth
from faintpath.visits import visits

LARGEST = 15.0
"""Side length in arcminutes. This size needs 6 to 7 GB of memory with 250 images and 400 stars."""
MOST_IMAGES = 60, 90
"""Images of one detector that are used, from the visit and from all others. Close to the poles of the
ecliptic there are thousands, and no computer can hold them all."""
FAINTEST = 20.0
"""G magnitude of the faintest stars that are taken from Gaia."""
SAME_STAR = 2.0
"""A star of the list this close to the target, in arcseconds, is the target."""
AROUND = 2 * (MARGIN + 6) * STEP
"""Arcseconds that are loaded in addition to the side of a field. Stars outside also shine into it."""

Choice = Callable[[Sequence[ImageEntry], NDArray[np.intp]], list[int]]
"""Gets all images, and the numbers of those of the chosen visit. Returns the numbers to use."""


@dataclass(frozen=True)
class Used:
    """An image and what it is used for."""

    name: str
    part: int
    """Number of the study that searches it, from 1, or 0 if it only explains the fixed sky."""
    code: int | None
    """Of its content, if it is known (see `faintpath.image_index.code`)."""


@dataclass(frozen=True)
class StarLists:
    """The stars that a study needs."""

    field: Stars
    """In and around the field."""
    bright: Stars
    """Bright ones in a wider area. Their light makes copies elsewhere on the detector."""
    releases: tuple[str, str] = (DR4.name, DR4.name)
    """Data release of Gaia that each of the two lists comes from."""

    @classmethod
    def around(cls, field: SquareField, releases: tuple[str, str] = (DR4.name, DR4.name)) -> Self:
        """Fetch the stars for a field. Those that are stored need no internet.

        `releases` are the ones that are wanted.
        """
        wide = _wide(field)
        stars, first = field_stars(wide, FAINTEST, releases[0])
        bright, second = bright_stars(wide, releases[1])
        return cls(stars, bright, (first, second))

    def including(self, target: Target, mjd: float) -> Self:
        """Return the lists with a star that moves, if it is too faint to be among them.

        Light that no list explains is taken for something that stands still.
        """
        if not (isinstance(target.body, Stars) and target.moves):
            return self
        views = from_earth(mjd)
        ra, dec = target.body.seen_from(views)
        others = self.field.seen_from(views)
        east = (others[0] - ra) * np.cos(np.radians(dec))
        if np.min(np.hypot(east, others[1] - dec), initial=np.inf) * 3600 < SAME_STAR:
            return self
        return replace(self, field=Stars.joined([self.field, target.body]))

    @property
    def codes(self) -> tuple[str, str]:
        """For each list its release, and a short code for all values of its stars."""
        found = []
        for stars, release in zip((self.field, self.bright), self.releases, strict=True):
            whole = hashlib.sha256()
            for value in fields(stars):
                whole.update(np.ascontiguousarray(getattr(stars, value.name)).tobytes())
            found.append(f"{release} {whole.hexdigest()[:12]}")
        return found[0], found[1]


@dataclass(frozen=True)
class Order:
    """What shall be studied, and with what. It is complete before any image is loaded."""

    field: SquareField
    when: str
    """First and last day of the visit."""
    images: tuple[Used, ...]
    stars: StarLists
    target: str = ""
    """What the user has asked for."""
    opening: str = ""
    """What was printed about the target and the visit."""
    shown: int = 0
    """How many images show the field, also those that are not used."""
    limits: Mapping[str, Any] = made_by(default_factory=dict)
    """Which images were asked for: `detectors`, and the `first` and `last` moment."""

    @property
    def wide(self) -> SquareField:
        """The area that is loaded."""
        return _wide(self.field)

    @property
    def parts(self) -> int:
        """How many studies share the images of the visit."""
        return max(image.part for image in self.images)


@dataclass(frozen=True)
class Study:
    """A place whose fixed sky is known."""

    field: SquareField
    sky: FixedSky
    searched: list[Exposure]
    """The images of the visit."""
    when: str
    """First and last day of the visit."""
    loaded: FieldImages
    """All images of the order, and those that could not be loaded."""
    started: float
    """When all images were there, in seconds of the clock `time.monotonic`."""
    images: int
    """How many images explain the fixed sky, together with those of the visit."""
    parts: int = 1
    """The images of the visit are shared among this many studies."""

    @property
    def complete(self) -> bool:
        """Whether all images could be loaded."""
        return not self.loaded.failed


class NoStudyError(Exception):
    """The place cannot be studied. The reason was already printed."""

    def __init__(self, code: int) -> None:
        """Remember the exit code of the command."""
        super().__init__(code)
        self.code = code


def study(options: argparse.Namespace) -> Study | int:
    """Study the place that was asked for. Return the exit code if this is not possible."""
    try:
        return next(studies(plan(options)))
    except NoStudyError as reason:
        return reason.code


def plan(options: argparse.Namespace, *, every: bool = False) -> Order:
    """Choose the visit and the images for the place that was asked for.

    Parameters
    ----------
    options
        From the command line.
    every
        Whether to use all images of the visit. If they are too many for one study, there are
        several, and each has a part of the images from the whole time of the visit.
    """
    return arrange(look_up(options), every=every)


def look_up(options: argparse.Namespace) -> Found:
    """Return the target that was asked for, a field around it, and the images that show it."""
    try:
        return find(options)
    except (ArchiveError, ValueError) as problem:
        say(str(problem))
        raise NoStudyError(1) from problem


def arrange(
    found: Found, *, every: bool = False, choose: Choice | None = None, together: bool = False
) -> Order:
    """Choose the images that a study of a field needs, and the stars.

    Parameters
    ----------
    found
        The target and the field.
    every
        As for `plan`.
    choose
        Returns the numbers of the images to use, as `spread` does.
    together
        Whether all visits count the same, as long as the target stays in the field, and the target
        belongs to what is known.
    """
    try:
        field, entries, chosen = found.field, found.entries, found.chosen
        if not entries:
            print("No image shows this place.")
            raise NoStudyError(0)
        if len(chosen) == len(entries):
            say("All images are from one visit. What moves is only known after a second one.")
            raise NoStudyError(1)
        visit = f"Visit {found.number} of {found.count}: {found.when}"
        about = [f"{visit}, {len(chosen)} of {len(entries)} images"]
        if together and found.stays:
            about = [f"{len(entries):,} images from {found.count} visits"]
        elif found.target.moves:
            about.append(where(found))
        print("\n".join(about))

        used = np.array((choose or spread)(entries, chosen))
        inside = np.isin(used, chosen)
        if together and found.stays:
            inside |= _elsewhere(entries, used, inside)
        groups = in_groups(entries, chosen) if every else [used[inside]]
        part = dict.fromkeys(used[~inside].tolist(), 0)
        for number, group in enumerate(groups, 1):
            part |= dict.fromkeys(group.tolist(), number)
        others = np.count_nonzero(~inside)
        if len(part) < len(entries):
            own = f"{len(part) - others} of this visit and {others} others"
            if together and found.stays:
                own = f"{len(part):,} of {len(entries):,}"
            say(f"Too many images: {own} are used, spread evenly over time.")
        if len(groups) > 1:
            say(f"The images of this visit are studied in {len(groups)} groups.")
        stars = StarLists.around(field)
        if together:
            stars = stars.including(
                found.target, float(np.median([entries[k].mjd for k in chosen.tolist()]))
            )
        if set(stars.releases) != {DR4.name}:
            say("ESA's archive does not answer, so some stars are from the older Gaia DR3.")
        return Order(
            field=field,
            when=found.when,
            images=tuple(Used(entries[k].name, part[k], entries[k].code) for k in sorted(part)),
            stars=stars,
            target=found.target.name,
            opening="\n".join([introduction(found.target), *about]),
            shown=len(entries),
            limits=found.limits,
        )
    except (ArchiveError, ValueError) as problem:
        say(str(problem))
        raise NoStudyError(1) from problem


def studies(order: Order) -> Iterator[Study]:
    """Load the images and explain the fixed sky, once for each group of the visit."""
    try:
        images = load_pieces([(image.name, image.code) for image in order.images], order.wide, say)
        for name, reason in images.failed.items():
            say(f"not loaded: {name}: {reason}")
        if images.failed and not images.pieces:
            raise ArchiveError("no image could be loaded")
        started = time.monotonic()
        exposures = without_copies([p.exposure for p in images.pieces], order.stars.bright)
        marked = [
            replace(piece, exposure=exposure)
            for piece, exposure in zip(images.pieces, exposures, strict=True)
        ]
        part = {image.name: image.part for image in order.images}
        for number in range(1, order.parts + 1):
            pieces = [piece for piece in marked if part[piece.exposure.name] in {0, number}]
            own = {name for name, k in part.items() if k == number}
            sky = FixedSky.fit(order.field, pieces, own, order.stars.field, say)
            for detector, reason in sky.skipped.items():
                say(f"detector {detector} is left out: {reason}")
            shown = [piece.exposure for piece in pieces if piece.exposure.name in own]
            yield Study(
                order.field, sky, shown, order.when, images, started, len(pieces), order.parts
            )
    except (ArchiveError, ValueError) as problem:
        say(str(problem))
        raise NoStudyError(1) from problem


def _elsewhere(
    entries: Sequence[ImageEntry], used: NDArray[np.intp], inside: NDArray[np.bool_]
) -> NDArray[np.bool_]:
    """Return images that can stand for the chosen visit, for detectors that did not look then.

    They are from the visit with the most images of this detector.
    """
    found = np.zeros(len(used), bool)
    detectors = np.array([entries[k].detector for k in used.tolist()])
    for detector in np.setdiff1d(detectors, detectors[inside]):
        own = np.flatnonzero(detectors == detector)
        found[own[max(visits([entries[k].mjd for k in used[own].tolist()]), key=len)]] = True
    return found


def _wide(field: SquareField) -> SquareField:
    return SquareField(field.ra, field.dec, field.size + AROUND)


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
