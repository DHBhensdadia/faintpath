"""The ``faintpath stars`` command: how well the brightness of known stars is measured.

It is the proof for the brightness scale of a search: the stars are in the same images.
"""

import argparse
import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from faintpath.archive import ArchiveError
from faintpath.catalogues import BANDS, Band, in_band, known_brightness
from faintpath.field import FieldImages, load_field
from faintpath.light import Light, measure
from faintpath.motion import Viewpoints
from faintpath.options import add_place, find, say
from faintpath.pace import Progress
from faintpath.shapes import StarShapes
from faintpath.stars import Stars, field_stars, isolated

BRIGHTEST, FAINTEST = 10.5, 14.5
"""G magnitudes. Brighter stars overload the detectors. Fainter ones could have a neighbour that is
missing in our list of stars, which ends at magnitude 18."""
MOST_SEEN = 0.95
"""Share of the light that must fall on good pixels."""
LARGEST_ERROR = 0.05
"""Larger uncertainties say nothing about the scale."""
SHOWN = 12
"""Stars in the printed table."""
COLUMNS = (
    *("gaia", "ra", "dec", "g", "band", "catalogue"),
    *("catalogue_ujy", "measured_ujy", "error_ujy"),
)
"""Values in the stored file."""


@dataclass(frozen=True)
class Comparison:
    """The brightness of stars in one band, measured and from a catalogue."""

    band: Band
    known: NDArray[np.float64]
    """In µJy, one value for each star. NaN if the catalogue has none."""
    measured: NDArray[np.float64]
    """In µJy. NaN if the images do not cover the band."""
    error: NDArray[np.float64]

    @property
    def difference(self) -> NDArray[np.float64]:
        """How much brighter the stars are measured, as a share of the catalogue value."""
        sure = self.error < LARGEST_ERROR * self.known
        return np.where(sure, self.measured / self.known - 1, np.nan)

    @property
    def middle(self) -> tuple[float, float, int]:
        """Difference of the typical star, how much single stars differ from it, their number."""
        found = self.difference[np.isfinite(self.difference)]
        if not len(found):
            return np.nan, np.nan, 0
        middle = np.median(found)
        return float(middle), float(1.4826 * np.median(np.abs(found - middle))), len(found)


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    stars = commands.add_parser(
        "stars",
        help="measure known stars at a place and compare them with catalogues",
        description="Measure the brightness of isolated stars at a place in all SPHEREx images, "
        "and compare it with 2MASS, WISE and Gaia. This shows how exact the brightness scale is.",
    )
    add_place(stars, detectors=(1, 2, 3, 4))
    stars.add_argument("--save", type=Path, metavar="FILE", help="CSV file for all values")


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    try:
        found = find(options)
        field, entries = found.field, found.entries
        stars = isolated(field_stars(field)[0], BRIGHTEST, FAINTEST)
        if not entries or not len(stars):
            print("No image shows this place." if not entries else "There is no isolated star.")
            return 0
        names = [entry.name for entry in entries]
        images = load_field(names, field, Progress(len(names), field.size, say))
        compared, missing = compare(images, stars)
    except (ArchiveError, ValueError) as problem:
        say(str(problem))
        return 1
    for name, reason in images.failed.items():
        say(f"not loaded: {name}: {reason}")
    for name, reason in missing.items():
        say(f"No comparison with {name}: {reason}")
    print(table(stars, compared))
    if options.save:
        _write(options.save, stars, compared)
    return 1 if images.failed or missing else 0


def compare(images: FieldImages, stars: Stars) -> tuple[list[Comparison], Mapping[str, str]]:
    """Measure stars in all images and compare them with the catalogues.

    Returns a comparison for each band, and the reasons why catalogues are missing.
    """
    found: dict[int, list[tuple[NDArray[np.int64], Light]]] = {}
    shapes: dict[int, StarShapes] = {}
    for piece in images.pieces:
        here = piece.exposure
        if here.detector not in shapes:
            shapes[here.detector] = StarShapes.of(here)
        ra, dec = stars.seen_from(Viewpoints.of([here]))
        chosen, places = here.inside(ra[:, 0], dec[:, 0])
        light = measure(piece, places, shapes[here.detector])
        good = (light.seen > MOST_SEEN) & np.isfinite(light.brightness)
        found.setdefault(here.detector, []).append((chosen[good], light[good]))
    bands = [band for band in BANDS if set(band.detectors) <= set(found)]
    known, missing = known_brightness(stars.ra, stars.dec, bands) if bands else ({}, {})
    compared = []
    for band in bands:
        if band.name not in known:
            continue
        parts = [part for detector in band.detectors for part in found[detector]]
        star = np.concatenate([chosen for chosen, _ in parts])
        waves, brightness, error = (
            np.concatenate([getattr(light, name) for _, light in parts])
            for name in ("wavelength", "brightness", "error")
        )
        values = []
        for k in range(len(stars)):
            here = star == k
            values.append(in_band(band, waves[here], brightness[here], error[here]))
        measured, uncertain = np.array(values).T
        compared.append(Comparison(band, known[band.name], measured, uncertain))
    return compared, missing


def table(stars: Stars, compared: Sequence[Comparison]) -> str:
    """Return a table with the difference of the brightest stars and of the typical star."""

    def percent(value: float, sign: str = "+") -> str:
        return f"{f'{100 * value:{sign}.1f} %' if np.isfinite(value) else '-':>9s}"

    if not compared:
        return "No band of a catalogue is covered by these images."
    lines = [
        "Measured brightness compared with the catalogues",
        f"{'':>26s}" + "".join(f"{c.band.catalogue.name:>9s}" for c in compared),
        f"{'Gaia number':>19s}{'G':>7s}" + "".join(f"{c.band.name:>9s}" for c in compared),
    ]
    any_known = np.any([np.isfinite(c.difference) for c in compared], axis=0)
    order = [k for k in np.argsort(stars.g) if any_known[k]]
    for k in order[:SHOWN]:
        values = "".join(percent(c.difference[k]) for c in compared)
        lines.append(f"{stars.number[k]:19d}{stars.g[k]:7.2f}{values}")
    if len(order) > SHOWN:
        lines.append(f"{f'and {len(order) - SHOWN} more':>19s}")
    middle = [c.middle for c in compared]
    lines += [
        f"{'typical star':>26s}" + "".join(percent(m[0]) for m in middle),
        f"{'single stars differ by':>26s}" + "".join(percent(m[1], "") for m in middle),
        f"{'number of stars':>26s}" + "".join(f"{m[2]:>9d}" for m in middle),
    ]
    return "\n".join(lines)


def _write(path: Path, stars: Stars, compared: Sequence[Comparison]) -> None:
    """Store all values, one line for each star and band."""
    with path.open("w", newline="") as file:
        lines = csv.writer(file)
        lines.writerow(COLUMNS)
        for c in compared:
            for k in np.flatnonzero(np.isfinite(c.measured) & np.isfinite(c.known)):
                values = [f"{v[k]:.1f}" for v in (c.known, c.measured, c.error)]
                place = [stars.number[k], stars.ra[k], stars.dec[k], f"{stars.g[k]:.3f}"]
                lines.writerow([*place, c.band.name, c.band.catalogue.name, *values])
