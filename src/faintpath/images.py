"""The ``faintpath images`` command: what SPHEREx has seen at a place, ready to be used."""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time

from faintpath.archive import DETECTORS, ArchiveError, ImageEntry, find_images
from faintpath.calibration import exact_wavelengths
from faintpath.field import FieldImages, Piece, load_field
from faintpath.marks import star_tables, whereabouts, world_table
from faintpath.motion import dynamical_time
from faintpath.square import SquareField
from faintpath.stars import DEPTHS, field_stars
from faintpath.worlds import UnknownWorldError, known_world

NEW_VISIT = 30.0
"""Days without an image after which a new visit begins. SPHEREx returns after half a year."""
MOST_IMAGES = 2000
"""More do not fit into one file. Only the poles of the ecliptic have so many."""


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    images = commands.add_parser(
        "images",
        help="show which images exist of a place, and load that place from all of them",
        description="Show which SPHEREx images exist of a place. With --save, load this place "
        "from all of them and store it with the glow of the sky removed.",
    )
    images.add_argument("ra", type=_number(0, 360), help="right ascension in degrees")
    images.add_argument("dec", type=_number(-90, 90), help="declination in degrees")
    images.add_argument(
        "--size", type=_number(1, 60), default=10.0, help="side length in arcminutes (default: 10)"
    )
    images.add_argument(
        "--detectors",
        type=_detectors,
        default=DETECTORS,
        help="for example 123 (default: all six, from short to long wavelengths)",
    )
    images.add_argument("--from", dest="first", type=_day, help="first day, like 2026-01-31")
    images.add_argument("--to", dest="last", type=_day, help="last day")
    images.add_argument("--save", type=Path, metavar="FILE", help="FITS file for the pieces")
    images.add_argument(
        "--wavelengths",
        action="store_true",
        help="also store the exact wavelength of every pixel (needs 33 MB for each detector, once)",
    )
    images.add_argument(
        "--stars",
        type=_number(5, DEPTHS[-1]),
        nargs="?",
        const=DEPTHS[0],
        metavar="FAINTEST",
        help="also store where the stars of Gaia are in every image, down to a G magnitude "
        f"(default: {DEPTHS[0]:g})",
    )
    images.add_argument(
        "--worlds",
        type=_names,
        default=(),
        metavar="NAMES",
        help="also store where known worlds are in every image, for example Eris,2060,2018 VG18",
    )


def _number(low: float, high: float) -> Callable[[str], float]:
    def number(text: str) -> float:
        value = float(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{text} is not between {low} and {high}")
        return value

    return number


def _detectors(text: str) -> tuple[int, ...]:
    chosen = tuple(sorted({int(digit) for digit in text}))
    if not chosen or not set(chosen) <= set(DETECTORS):
        raise argparse.ArgumentTypeError("the detectors have the numbers 1 to 6")
    return chosen


def _names(text: str) -> tuple[str, ...]:
    return tuple(name.strip() for name in text.split(",") if name.strip())


def _day(text: str) -> float:
    return float(Time(text, scale="utc").mjd)


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    field = SquareField(options.ra, options.dec, options.size * 60)
    if (options.stars or options.worlds) and not options.save:
        _say("--stars and --worlds are stored in a file. Choose its name with --save.")
        return 2
    last = None if options.last is None else options.last + 1  # to the end of that day
    try:
        entries = find_images(field, detectors=options.detectors, first=options.first, last=last)
    except ArchiveError as problem:
        _say(str(problem))
        return 1
    print(visits_table(entries))
    if not options.save or not entries:
        return 0
    if len(entries) > MOST_IMAGES:
        _say(f"These are too many for one file (at most {MOST_IMAGES}). Use --from and --to.")
        return 2

    try:  # first, because a wrong name should not cost a minute
        moments = dynamical_time([entry.mjd for entry in entries])
        worlds = [known_world(name, moments) for name in options.worlds]
        stars, releases = field_stars(field, options.stars) if options.stars else (None, set())
    except (ArchiveError, UnknownWorldError) as problem:
        _say(str(problem))
        return 1

    started = time.monotonic()
    names = [entry.name for entry in entries]
    images = load_field(names, field, lambda n: _say(f"\r{n} of {len(names)}", end=""))
    seconds = time.monotonic() - started
    _say("")
    for name, reason in images.failed.items():
        _say(f"not loaded: {name}: {reason}")
    try:
        file = to_fits(images, wavelengths=options.wavelengths)
        exposures = [piece.exposure for piece in images.pieces]
        if stars is not None:
            file.extend(star_tables(exposures, stars, releases))
        if worlds:
            file.append(world_table(exposures, worlds))
        file.writeto(options.save, overwrite=True)
    except ArchiveError as problem:
        _say(str(problem))
        return 1
    print(
        f"\n{options.save}: {len(images.pieces)} pieces, loaded in {seconds:.0f} s. "
        f"Left out, because they show too little of the field, or have bad pixels or positions: "
        f"{len(images.unusable)}. Could not be read: {len(images.failed)}."
    )
    if stars is not None:
        seen = len(set(file["STAR_PLACES"].data["ID"]))
        print(f"{seen} stars marked, from Gaia {' and '.join(sorted(releases))}.")
    for world in worlds:
        print(whereabouts(world, exposures))
    return 1 if images.failed else 0


def visits_table(entries: Sequence[ImageEntry]) -> str:
    """Return a table with the number of images in each visit and detector."""
    if not entries:
        return "No image shows this place."
    times = np.array([entry.mjd for entry in entries])
    starts = np.flatnonzero(np.diff(times, prepend=-np.inf) > NEW_VISIT)
    lines = [f"{'Visit':26s}" + "".join(f"{f'D{d}':>6s}" for d in DETECTORS)]
    for part in np.split(np.arange(len(entries)), starts[1:]):
        first, last = Time(times[part[[0, -1]]], format="mjd").strftime("%Y-%m-%d")
        detectors = [entry.detector for entry in entries[part[0] : part[-1] + 1]]
        lines.append(
            f"{first} to {last}  " + "".join(f"{detectors.count(d):6d}" for d in DETECTORS)
        )
    return "\n".join([*lines, f"{len(entries)} images"])


def to_fits(images: FieldImages, *, wavelengths: bool = False) -> fits.HDUList:
    """Return a FITS file with a list of all pieces, and three or five layers for each of them."""
    first = fits.PrimaryHDU()
    first.header["ORIGIN"] = "faintpath"
    first.header["RA"] = images.field.ra, "[deg] centre of the field"
    first.header["DEC"] = images.field.dec, "[deg] centre of the field"
    first.header["SIZE"] = images.field.size, "[arcsec] side length of the field"
    file = fits.HDUList([first, _list(images.pieces)])
    for number, piece in enumerate(images.pieces, 1):
        file.extend(_layers(piece, number, wavelengths=wavelengths))
    return file


def _list(pieces: Sequence[Piece]) -> fits.BinTableHDU:
    middle = [np.median(p.exposure.approximate_wavelengths()[..., 0]) for p in pieces]
    columns = [
        fits.Column("NUMBER", "J", array=np.arange(1, len(pieces) + 1)),
        fits.Column("NAME", "A160", array=[p.exposure.name for p in pieces]),
        fits.Column("DETECTOR", "J", array=[p.exposure.detector for p in pieces]),
        fits.Column("MJD", "D", unit="d", array=[p.exposure.mjd for p in pieces]),
        fits.Column("WAVELENGTH", "E", unit="um", array=middle),
        fits.Column("USABLE", "E", array=[np.isfinite(p.clean).mean() for p in pieces]),
        fits.Column("UNEVEN", "E", array=[p.unevenness for p in pieces]),
    ]
    return fits.BinTableHDU.from_columns(columns, name="LIST")


def _layers(piece: Piece, number: int, *, wavelengths: bool) -> list[fits.ImageHDU]:
    exposure = piece.exposure
    height, width = exposure.image.shape
    area = (
        slice(exposure.row, exposure.row + height),
        slice(exposure.column, exposure.column + width),
    )
    sky = exposure.wcs.slice(area).to_header(relax=True)
    layers = {
        "IMAGE": (piece.clean, "MJy/sr"),
        "NOISE": (np.sqrt(exposure.variance), "MJy/sr"),
        "FLAGS": (exposure.flags, ""),
    }
    if wavelengths:
        exact = exact_wavelengths(exposure)
        layers["WAVELENGTH"] = exact[..., 0], "um"
        layers["BANDWIDTH"] = exact[..., 1], "um"
    found = []
    for name, (values, unit) in layers.items():
        layer = fits.ImageHDU(values, sky, name=name, ver=number)
        layer.header["MJD-AVG"] = exposure.mjd, "[d] middle of the exposure, UTC"
        layer.header["DETECTOR"] = exposure.detector
        if unit:
            layer.header["BUNIT"] = unit
        found.append(layer)
    return found


def _say(text: str, end: str = "\n") -> None:
    print(text, file=sys.stderr, flush=True, end=end)
