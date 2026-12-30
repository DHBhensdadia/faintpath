"""The ``faintpath watch`` command: see a place at every visit, and what changed there."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Self

import numpy as np
from astropy.io import fits
from astropy.table import Table
from numpy.typing import NDArray

from faintpath.archive import ImageEntry
from faintpath.comparing import (
    CERTAIN,
    FEWEST_IMAGES,
    FEWEST_STARS,
    Change,
    Comparison,
    changes,
    why_not,
)
from faintpath.deep import DeepImage, magnitude
from faintpath.disturbances import TOO_BRIGHT, Cause
from faintpath.fixedsky import DetectorSky
from faintpath.options import Found, QuestionError, add_place, add_visit, between, say
from faintpath.painting import Painter, Painting
from faintpath.quality import why_hidden
from faintpath.square import SquareField
from faintpath.stack import STEP
from faintpath.study import (
    LARGEST,
    MOST_IMAGES,
    NoStudyError,
    Study,
    arrange,
    look_up,
    spread,
    studies,
)
from faintpath.visits import days, visits
from faintpath.watch_drawing import Compared, Shown, film, sheet

SMALLEST = 3.0
"""Side length in arcminutes. In a smaller field there are too few stars to compare."""
MOST_VISITS = 6
"""Visits that are shown. Close to the poles of the ecliptic there are many more."""
NEAR = 8.0
"""Arcseconds between a change and the target up to which they are the same."""
HALO = 100.0
"""Arcseconds around a very bright star where changes are less certain."""
SMEARED = 6.0
"""A target that moves by more arcseconds within a visit has no sharp picture in it."""


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    watch = commands.add_parser(
        "watch",
        help="see a place at every visit, and what changed there",
        description="Paint a place at every visit of SPHEREx, so that steady stars look steady. "
        "List what got brighter or fainter, what is new, and what moved, with its uncertainty.",
    )
    add_place(watch, detectors=(1, 2, 3), largest=LARGEST, smallest=SMALLEST)
    add_visit(watch, "in which a moving target is in the middle of the field")
    watch.add_argument(
        "--compare",
        type=int,
        nargs=2,
        metavar=("EARLIER", "LATER"),
        help="two of the listed visits (default: the first and the last one)",
    )
    watch.add_argument(
        "--every",
        type=between(0.2, 30),
        metavar="DAYS",
        help="cut one visit into pieces of this length and show them instead of whole visits. For "
        "planets, asteroids and comets, which move within a visit",
    )
    watch.add_argument(
        "--movie",
        type=Path,
        metavar="FILE",
        help="SVG file that fades from visit to visit. Any browser shows it",
    )
    watch.add_argument(
        "--picture",
        type=Path,
        metavar="FILE",
        help="SVG file for a paper: two visits, what changed, and all images together",
    )
    watch.add_argument(
        "--save",
        type=Path,
        metavar="FILE",
        help="FITS file with all pictures, their uncertainties, and the list of changes",
    )


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    if options.every and (options.compare or options.picture or options.save):
        raise QuestionError(
            "--every shows the pieces of one visit as a film. Leave out --compare, --picture and "
            "--save."
        )
    try:
        found = look_up(options)
        study = next(studies(arrange(found, choose=spread if options.every else evenly)))
    except NoStudyError as reason:
        return reason.code
    if options.every:
        return _within(options, found, study)
    place = Watched.of(found, study)
    print(place.table())
    if len(place.shown) < 2:
        say("There are not two visits with enough images to compare.")
        return 1
    pair = place.pair(options.compare)
    comparisons = place.compare(*pair)
    listed = changes(comparisons) if comparisons else []
    if comparisons:
        print(report(place, pair, comparisons, listed))
    deep = [DeepImage.of(painter) for painter in place.painters]
    print(depths(deep))
    elsewhere = sorted(set(options.detectors) - {part.stack.detector for part in study.sky.parts})
    for note in [*place.notes(), *(_other_days(detector) for detector in elsewhere)]:
        print(f"Note: {note}")
    if options.movie:
        detectors = [painter.sky.stack.detector for painter in place.painters]
        _write_film(options.movie, found, detectors, [place.drawn(v) for v in place.shown])
    if options.picture and comparisons:
        options.picture.write_text(
            compared(place, pair, comparisons, listed, deep), encoding="utf-8"
        )
        print(f"{options.picture}: both visits, what changed, and all images together")
    if options.save:
        to_fits(place, pair, comparisons, listed, deep).writeto(options.save, overwrite=True)
        print(f"{options.save}: all pictures in MJy/sr, and the list of changes")
    return 0 if study.complete else 1


def _other_days(detector: int) -> str:
    return (
        f"detector {detector} did not see this place in the chosen visit. With --detectors "
        f"{detector} alone, its own visits are shown."
    )


def _write_film(path: Path, found: Found, detectors: list[int], shown: list[Shown]) -> None:
    path.write_text(film(found.target.name, detectors, shown), encoding="utf-8")
    print(f"{path}: fades from picture to picture. Any browser shows it")


def _within(options: argparse.Namespace, found: Found, study: Study) -> int:
    """Show the pieces of one visit. The detectors see a place on different days, so in turn."""
    own = {exposure.name for exposure in study.searched}
    pieces = []
    for part in study.sky.parts:
        painter, frames = Painter(part), part.stack.frames
        images = np.array([k for k, f in enumerate(frames) if f.exposure.name in own], np.intp)
        times = np.array([frames[k].exposure.mjd for k in images])
        for piece in visits(times, options.every):
            painting, when = painter.paint(images[piece]), times[piece]
            picture = painting.light / np.nanmedian(painting.noise)
            place = _inside(study.field, found, when.mean())
            pieces.append(Shown(when[0], when[-1], place, (picture,), painting.detector))
            count = len(piece)
            print(f"Detector {painting.detector}  {days(when[0], when[-1])}  {count:3d} images")
    pieces.sort(key=lambda shown: shown.first)
    if options.movie:
        detectors = [part.stack.detector for part in study.sky.parts]
        _write_film(options.movie, found, detectors, pieces)
    return 0 if study.complete else 1


def _inside(field: SquareField, found: Found, time: float) -> tuple[float, float] | None:
    """Return where the target is, in arcseconds to the north and west, if it is in the field."""
    north, west = (float(part[0]) for part in field.offsets(*found.target.places(np.array([time]))))
    return (north, west) if max(abs(north), abs(west)) <= field.size / 2 else None  # not for NaN


def evenly(entries: Sequence[ImageEntry], chosen: NDArray[np.intp]) -> list[int]:
    """Return the numbers of the images to use, about as many from each visit.

    If there are too many visits, some are left out, but never the first, the last and the chosen
    one.
    """
    most = sum(MOST_IMAGES)
    detectors = np.array([entry.detector for entry in entries])
    if max(np.count_nonzero(detectors == detector) for detector in np.unique(detectors)) <= most:
        return list(range(len(entries)))
    parts = visits([entry.mjd for entry in entries])
    own = next(k for k, part in enumerate(parts) if chosen[0] in part)
    steps = np.rint(np.linspace(0, len(parts) - 1, min(MOST_VISITS, len(parts)))).astype(int)
    if own not in steps:
        steps[1 + np.argmin(np.abs(steps[1:-1] - own))] = own
    used = []
    for part in (parts[k] for k in steps):
        for detector in np.unique(detectors):
            images = part[detectors[part] == detector]
            wanted = min(most // len(steps), len(images))
            used += images[np.rint(np.linspace(0, len(images) - 1, wanted)).astype(int)].tolist()
    return sorted(used)


@dataclass(frozen=True)
class Visit:
    """The images of one visit."""

    number: int
    times: NDArray[np.float64]
    """When the images of all detectors were taken, in order (MJD)."""
    images: tuple[NDArray[np.intp], ...]
    """Their numbers in the fixed sky of each detector."""

    @property
    def dates(self) -> str:
        """The first and the last day."""
        return days(self.times[0], self.times[-1])


@dataclass(frozen=True)
class Watched:
    """A place at several visits."""

    found: Found
    field: SquareField
    painters: list[Painter]
    shown: list[Visit]
    left_out: list[Visit]
    """Visits that have too few images."""
    without: list[int]
    """Detectors that have too few images in most visits."""

    @classmethod
    def of(cls, found: Found, study: Study) -> Self:
        """Sort the images of a study of this target into visits."""
        parts = list(study.sky.parts)
        times = np.array([entry.mjd for entry in found.entries])
        pieces = [times[part] for part in visits(times)]
        without = []
        while True:
            sorted_in = [_sort_in(number, piece, parts) for number, piece in enumerate(pieces, 1)]
            sorted_in = [visit for visit in sorted_in if len(visit.times)]
            counts = np.array([[len(own) for own in visit.images] for visit in sorted_in])
            enough = counts >= FEWEST_IMAGES
            if np.count_nonzero(enough.all(axis=1)) > 1 or len(parts) == 1:
                break
            without.append(parts.pop(int(np.argmin(enough.sum(axis=0)))).stack.detector)
        full = enough.all(axis=1).tolist()
        return cls(
            found,
            study.field,
            [Painter(part) for part in parts],
            [visit for visit, whole in zip(sorted_in, full, strict=True) if whole],
            [visit for visit, whole in zip(sorted_in, full, strict=True) if not whole],
            sorted(without),
        )

    @cached_property
    def paintings(self) -> dict[int, list[Painting]]:
        """For the number of each visit that is shown, a picture from each detector."""
        return {
            visit.number: [
                painter.paint(images)
                for painter, images in zip(self.painters, visit.images, strict=True)
            ]
            for visit in self.shown
        }

    @cached_property
    def units(self) -> list[float]:
        """Usual noise of the pictures of each detector in MJy/sr, that of the worst visit."""
        return [
            max(float(np.nanmedian(paintings[k].noise)) for paintings in self.paintings.values())
            for k in range(len(self.painters))
        ]

    def target_place(self, visit: Visit) -> tuple[float, float] | None:
        """Return where the target was, in arcseconds to the north and west of the middle."""
        return _inside(self.field, self.found, visit.times.mean())

    def _places(self, times: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.stack(self.field.offsets(*self.found.target.places(times)))

    def drawn(self, visit: Visit) -> Shown:
        """Return a visit as a film needs it."""
        pictures = tuple(
            painting.light / unit
            for painting, unit in zip(self.paintings[visit.number], self.units, strict=True)
        )
        return Shown(visit.times[0], visit.times[-1], self.target_place(visit), pictures)

    def pair(self, wanted: Sequence[int] | None) -> tuple[Visit, Visit]:
        """Return the two visits to compare.

        Without a wish these are the first and the last one. If the target is not in the field
        then, they are the first one with the target, and the one that is farthest away from it.
        """
        if wanted:
            numbers = {visit.number: visit for visit in self.shown}
            if len(set(wanted)) < 2 or not set(wanted) <= set(numbers):
                known = ", ".join(map(str, numbers))
                raise QuestionError(f"Compare two different visits out of {known}.")
            first, last = sorted(wanted)
            return numbers[first], numbers[last]
        first, last = self.shown[0], self.shown[-1]
        own = next((visit for visit in self.shown if self.target_place(visit)), first)
        if self.target_place(first) or self.target_place(last):
            return first, last
        return (
            (own, last)
            if last.times[0] - own.times[0] > own.times[0] - first.times[0]
            else (first, own)
        )

    def compare(self, earlier: Visit, later: Visit) -> list[Comparison]:
        """Compare two visits in every detector. Say why, if one of them is not possible."""
        found = []
        pictures = (self.paintings[visit.number] for visit in (earlier, later))
        for painter, first, last in zip(self.painters, *pictures, strict=True):
            reason = why_not(first, last)
            if reason:
                say(f"Detector {first.detector} cannot be compared: {reason}.")
            else:
                found.append(Comparison.of(painter, first, last))
        return found

    def table(self) -> str:
        """Return the visits with their numbers of images."""
        head = "".join(f"{f'D{painter.sky.stack.detector}':>4s}" for painter in self.painters)
        lines = [f"Visit  {'first and last day':26s}images{head}"]
        for visit in self.shown:
            counts = "".join(f"{len(images):4d}" for images in visit.images)
            lines.append(f"{visit.number:5d}  {visit.dates:32s}{counts}")
        if self.left_out:
            names = ", ".join(f"{visit.number} ({visit.dates})" for visit in self.left_out)
            lines.append(f"Not shown, because a detector has too few images: {names}")
        if self.without:
            names = ", ".join(map(str, self.without))
            lines.append(f"Without detector {names}, which has too few images in most visits")
        return "\n".join(lines)

    def notes(self) -> list[str]:
        """Return what the user has to know about the target in these pictures."""
        name, notes = self.found.target.name, []
        seen = [visit for visit in self.shown if self.target_place(visit)]
        blind: dict[Cause, list[str]] = {}
        for k, painter in enumerate(self.painters):
            paintings = [self.paintings[visit.number][k] for visit in seen]
            hidden = [self._hidden(painter, *both) for both in zip(paintings, seen, strict=True)]
            for cause in dict.fromkeys(filter(None, hidden)):
                own = [v.number for v, why in zip(seen, hidden, strict=True) if why == cause]
                where = f"detector {painter.sky.stack.detector}"
                if len(own) < len(seen):
                    where += f" in visit {' and '.join(map(str, own))}"
                blind.setdefault(cause, []).append(where)
        for cause, where in blind.items():
            painted = "It is painted with its usual light there"
            if cause == TOO_BRIGHT:
                # The halo of such a star is wide, and it changes and moves with the star.
                notes.append(
                    f"the middle of {name} is too bright for {', '.join(where)}. {painted}, so these "
                    f"pictures cannot say whether it got brighter. faintpath spectrum can measure "
                    f"stars that are not much too bright. Changes closer than {HALO:.0f}″ to it can be "
                    f"errors of its halo."
                )
            else:
                notes.append(
                    f"the middle of {name} is not seen by {', '.join(where)}: {cause.name}. {painted}."
                )
        for visit in seen:
            moved = float(np.max(np.ptp(self._places(visit.times), axis=1)))
            if moved > SMEARED:
                notes.append(
                    f"{name} moves by {moved:.0f}″ within visit {visit.number}, so its picture is "
                    f"smeared. With --every 2, the film shows this visit in pieces of 2 days."
                )
                break
        return notes

    def _hidden(self, painter: Painter, painting: Painting, visit: Visit) -> Cause | None:
        """Return what hides the middle of the target, if it is a known star without a middle."""
        place = np.array(self.target_place(visit) or (np.nan, np.nan))
        if not any(
            np.isnan(painting.group_light[k])
            and painter.star_light[group].sum() > 0
            and np.hypot(*(painter.place(int(group[0]), painting.images) - place)) < NEAR
            for k, group in enumerate(painter.groups)
        ):
            return None
        own = [painter.sky.stack.frames[k].exposure for k in painting.images.tolist()]
        times = np.array([exposure.mjd for exposure in own])
        return why_hidden(own, *self.found.target.places(times))


def _sort_in(number: int, times: NDArray[np.float64], parts: Sequence[DetectorSky]) -> Visit:
    """Return the images of each detector that were taken in a range of time."""
    images, found = [], []
    for part in parts:
        own = np.array([frame.exposure.mjd for frame in part.stack.frames])
        inside = np.flatnonzero((own >= times[0]) & (own <= times[-1]))
        images.append(inside)
        found.append(own[inside])
    return Visit(number, np.sort(np.concatenate(found)), tuple(images))


def report(
    place: Watched,
    pair: tuple[Visit, Visit],
    comparisons: Sequence[Comparison],
    listed: Sequence[Change],
) -> str:
    """Return the list of the changes that a second detector confirms, as text."""
    earlier, later = pair
    sure = [change for change in listed if change.confirmed]
    lines = [f"From visit {earlier.number} to visit {later.number}:"]
    detectors = [comparison.earlier.detector for comparison in comparisons]
    if sure:
        head = "".join(f"{f'D{detector}, µJy':>18s}" for detector in detectors)
        lines.append(f"  No  {'RA':>9s} {'Dec':>9s}  {'what':44s}{head}")
    for number, change in enumerate(sure, 1):
        ra, dec = place.field.places(np.array(change.north), np.array(change.west))
        looks = {look.detector: look for look in change.looks}
        values = "".join(
            f"{f'{look.after - look.before:+.0f} ({look.signal:+.1f} σ)' if look else '–':>18s}"
            for look in (looks.get(detector) for detector in detectors)
        )
        what = describe(place, pair, change)
        lines.append(f"{number:4d}  {ra:9.4f} {dec:+9.4f}  {what:44s}{values}")
    if not sure:
        lines.append(f"  nothing changed by more than {CERTAIN:.0f} σ.")
    alone = len(listed) - len(sure)
    if alone:
        left_out, them = ("1 change is", "it") if alone == 1 else (f"{alone} changes are", "them")
        lines.append(
            f"  {left_out} left out, because only one detector shows {them}. "
            f"Most such changes are errors of the detector."
        )
    steady = np.abs(np.concatenate([c.difference.steady for c in comparisons]))
    if len(steady) >= FEWEST_STARS:
        lines.append(
            f"Half of the {len(steady)} bright stars changed by less than "
            f"{100 * np.median(steady):.1f} %, nine of ten by less than "
            f"{100 * np.quantile(steady, 0.9):.1f} %."
        )
    return "\n".join(lines)


def describe(place: Watched, pair: tuple[Visit, Visit], change: Change) -> str:
    """Return in a few words what a change is."""
    if change.stars:
        g = place.painters[0].sky.stars.g[change.stars[0]]
        what = (
            f"star, G {g:.1f}"
            if len(change.stars) == 1
            else f"{len(change.stars)} stars, G {g:.1f}"
        )
        if change.kind == "motion":
            what += f", moved {change.distance:.1f}″"
        else:
            what += ", brighter" if change.looks[0].signal > 0 else ", fainter"
    elif change.kind == "moved":
        what = f"unknown, moved {change.distance:.0f}″"
    else:
        what = "unknown, brighter" if change.kind == "new" else "unknown, fainter"
    here, spots = np.array([change.north, change.west]), [place.target_place(v) for v in pair]
    was, now = (float(np.hypot(*(here - spot))) if spot else np.inf for spot in spots)
    if min(was, now) < NEAR:
        what += f" (the target {'is' if now <= was else 'was'} here)"
    return what


def depths(deep: Sequence[DeepImage]) -> str:
    """Return how faint a point can be in all images together, as text."""
    lines, crowded = ["All images together show points down to:"], False
    for image in deep:
        count, enough = len(image.painting.images), max(image.useful, 1)
        text = f"  D{image.painting.detector}  {magnitude(image.depth):.1f} mag with {count} images"
        if enough < count:
            crowded = True
            text += f", more than {enough:.0f} hardly help"
        lines.append(text)
    if crowded:
        lines.append(
            "  They show the same crowd again: faint stars and galaxies that nobody has listed, or "
            "the halo of a bright star."
        )
    return "\n".join(lines)


def compared(
    place: Watched,
    pair: tuple[Visit, Visit],
    comparisons: Sequence[Comparison],
    listed: Sequence[Change],
    deep: Sequence[DeepImage],
) -> str:
    """Return the drawing for a paper."""
    units = {
        painter.sky.stack.detector: unit
        for painter, unit in zip(place.painters, place.units, strict=True)
    }
    together = {image.painting.detector: image for image in deep}
    rows = []
    for comparison in comparisons:
        detector = comparison.earlier.detector
        image = together[detector]
        rows.append(
            Compared(
                detector,
                comparison.earlier.light / units[detector],
                comparison.later.light / units[detector],
                comparison.difference.signal,
                image.painting.light / np.nanmedian(image.painting.noise),
                len(image.painting.images),
                magnitude(image.depth),
            )
        )
    first, last = (place.drawn(visit) for visit in pair)
    marks = [(change.north, change.west) for change in listed if change.confirmed]
    name = place.found.target.name
    return sheet(name, (first.dates, last.dates), rows, marks, (first.place, last.place))


def to_fits(
    place: Watched,
    pair: tuple[Visit, Visit],
    comparisons: Sequence[Comparison],
    listed: Sequence[Change],
    deep: Sequence[DeepImage],
) -> fits.HDUList:
    """Return a FITS file with all pictures, their uncertainties, and two tables."""
    field = place.field
    first = fits.PrimaryHDU()
    first.header["ORIGIN"] = "faintpath"
    first.header["OBJECT"] = place.found.target.name
    first.header["RA"] = field.ra, "[deg] centre of the field"
    first.header["DEC"] = field.dec, "[deg] centre of the field"
    first.header["SIZE"] = field.size, "[arcsec] side length of the field"
    first.header["EARLIER"] = pair[0].number, "visit that is subtracted in CHANGE"
    first.header["LATER"] = pair[1].number, "visit from which it is subtracted"
    file = fits.HDUList([first])

    def add(name: str, detector: int, values: NDArray, unit: str, visit: int = 0) -> None:
        header = field.coordinates(STEP, len(values))
        layer = fits.ImageHDU(
            values.astype(np.int16 if values.dtype.kind == "i" else np.float32),
            header,
            name=name,
            ver=10 * visit + detector,
        )
        layer.header["DETECTOR"] = detector
        if visit:
            layer.header["VISIT"] = visit
        if unit:
            layer.header["BUNIT"] = unit
        file.append(layer)

    for visit in place.shown:
        for painting in place.paintings[visit.number]:
            add("LIGHT", painting.detector, painting.light, "MJy/sr", visit.number)
            add("NOISE", painting.detector, painting.noise, "MJy/sr", visit.number)
            add("IMAGES", painting.detector, painting.count, "", visit.number)
    for comparison in comparisons:
        detector, change = comparison.earlier.detector, comparison.difference
        add("CHANGE", detector, change.light, "MJy/sr")
        add("CHANGE_NOISE", detector, change.noise, "MJy/sr")
    for image in deep:
        add("ALL", image.painting.detector, image.painting.light, "MJy/sr")
        add("DEPTH", image.painting.detector, CERTAIN * image.noise, "uJy")
    file.append(fits.BinTableHDU(_visit_table(place), name="VISITS"))
    file.append(fits.BinTableHDU(_change_table(place, listed), name="CHANGES"))
    return file


def _visit_table(place: Watched) -> Table:
    spots = [place.target_place(visit) or (np.nan, np.nan) for visit in place.shown]
    ra, dec = place.field.places(*np.array(spots).T)
    return Table(
        {
            "VISIT": [visit.number for visit in place.shown],
            "FIRST": [visit.times[0] for visit in place.shown],
            "LAST": [visit.times[-1] for visit in place.shown],
            "TARGET_RA": ra,
            "TARGET_DEC": dec,
        },
        units={"FIRST": "d", "LAST": "d", "TARGET_RA": "deg", "TARGET_DEC": "deg"},
    )


def _change_table(place: Watched, listed: Sequence[Change]) -> Table:
    """Return a row for each change, also for those that only one detector shows."""
    names = ("RA", "DEC", "KIND", "CONFIRMED", "GAIA", "MOVED", "DETECTOR", "CHANGE", "NOISE")
    kinds = ("f8", "f8", "U6", "?", "i8", "f8", "i2", "f8", "f8")
    table = Table(
        names=names,
        dtype=kinds,
        units={"RA": "deg", "DEC": "deg", "MOVED": "arcsec", "CHANGE": "uJy", "NOISE": "uJy"},
    )
    stars = place.painters[0].sky.stars.number
    for change in listed:
        ra, dec = place.field.places(np.array(change.north), np.array(change.west))
        known = int(stars[change.stars[0]]) if change.stars else 0
        about = float(ra), float(dec), change.kind, change.confirmed, known, change.distance
        for look in change.looks:
            table.add_row((*about, look.detector, look.after - look.before, look.noise))
        if not change.looks:
            table.add_row((*about, 0, np.nan, np.nan))
    return table
