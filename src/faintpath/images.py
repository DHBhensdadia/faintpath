"""The ``faintpath images`` command: what SPHEREx has seen at a place, ready to be used."""

import argparse
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from astropy.io import fits

from faintpath.archive import DETECTORS, ArchiveError, ImageEntry
from faintpath.calibration import exact_wavelengths
from faintpath.field import FieldImages, Piece, load_field
from faintpath.marks import star_tables, whereabouts, world_table
from faintpath.motion import dynamical_time
from faintpath.options import add_place, between, find, say, where
from faintpath.pace import Progress
from faintpath.stars import DEPTHS, USUAL, field_stars
from faintpath.visits import days, visits
from faintpath.worlds import UnknownWorldError, known_world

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
    add_place(images)
    images.add_argument(
        "--visit",
        type=int,
        metavar="NUMBER",
        help="store only the images of this visit. The first one has the number 1 (default: all, "
        "or for a target that leaves the field, the visit with the most images)",
    )
    images.add_argument("--save", type=Path, metavar="FILE", help="FITS file for the pieces")
    images.add_argument(
        "--wavelengths",
        action="store_true",
        help="also store the exact wavelength of every pixel (needs 33 MB for each detector, once)",
    )
    images.add_argument(
        "--stars",
        type=between(5, DEPTHS[-1]),
        nargs="?",
        const=USUAL,
        metavar="FAINTEST",
        help="also store where the stars of Gaia are in every image, down to a G magnitude "
        f"(default: {USUAL:g})",
    )
    images.add_argument(
        "--worlds",
        type=_names,
        default=(),
        metavar="NAMES",
        help="also store where known worlds are in every image, for example Eris,2060,2018 VG18",
    )


def _names(text: str) -> tuple[str, ...]:
    return tuple(name.strip() for name in text.split(",") if name.strip())


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    if (options.stars or options.worlds) and not options.save:
        say("--stars and --worlds are stored in a file. Choose its name with --save.")
        return 2
    try:
        found = find(options)
    except (ArchiveError, ValueError) as problem:
        say(str(problem))
        return 1
    field, entries = found.field, found.entries
    print(visits_table(found.shown))
    if not options.save or not entries:
        return 0
    if options.visit or not found.stays:
        entries = [entries[k] for k in found.chosen]
        print(f"Visit {found.number} of {found.count}: {found.when}")
    if found.target.moves:
        print(where(found))
    if len(entries) > MOST_IMAGES:
        say(f"These are too many for one file (at most {MOST_IMAGES}). Use --from and --to.")
        return 2

    try:  # first, because a wrong name should not cost a minute
        moments = dynamical_time([entry.mjd for entry in entries])
        worlds = [known_world(name, moments) for name in options.worlds]
        stars, releases = field_stars(field, options.stars) if options.stars else (None, set())
    except (ArchiveError, UnknownWorldError) as problem:
        say(str(problem))
        return 1

    names = [entry.name for entry in entries]
    started = time.monotonic()
    images = load_field(names, field, Progress(len(names), field.size, say))
    seconds = time.monotonic() - started
    for name, reason in images.failed.items():
        say(f"not loaded: {name}: {reason}")
    try:
        file = to_fits(images, wavelengths=options.wavelengths)
        exposures = [piece.exposure for piece in images.pieces]
        if stars is not None:
            file.extend(star_tables(exposures, stars, releases))
        if worlds:
            file.append(world_table(exposures, worlds))
        file.writeto(options.save, overwrite=True)
    except ArchiveError as problem:
        say(str(problem))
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
    lines = [f"{'Visit':26s}" + "".join(f"{f'D{d}':>6s}" for d in DETECTORS)]
    for part in visits(times):
        detectors = [entry.detector for entry in entries[part[0] : part[-1] + 1]]
        lines.append(
            f"{days(*times[part[[0, -1]]])}  "
            + "".join(f"{detectors.count(d):6d}" for d in DETECTORS)
        )
    return "\n".join([*lines, f"{len(entries)} images"])


def to_fits(images: FieldImages, *, wavelengths: bool = False) -> fits.HDUList:
    """Return a FITS file with a list of all pieces, and three or five layers for each of them."""
    first = fits.PrimaryHDU()
    first.header["ORIGIN"] = "faintpath"
    first.header["DATE"] = datetime.now(UTC).isoformat(timespec="seconds")[:19]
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
        fits.Column("VERSION", "A48", array=[p.exposure.version.strip('"') for p in pieces]),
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
