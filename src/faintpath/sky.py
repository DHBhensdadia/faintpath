"""The ``faintpath sky`` command: subtract everything that does not move, and show what remains."""

import argparse
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from numpy.typing import NDArray

from faintpath.bench.planets import draw, observer, star_image
from faintpath.exposure import Exposure
from faintpath.fixedsky import FixedSky, SkyPicture
from faintpath.options import add_place, say
from faintpath.pictures import shades, write_png
from faintpath.square import SquareField
from faintpath.stack import STEP
from faintpath.study import LARGEST, add_visit, study

BADLY_EXPLAINED = 1.0
"""If more than this share of the places (in percent) is beyond 5 σ, the model does not work."""
WEAKER, MUCH_WEAKER = 0.5, 2.0
"""Magnitudes that are lost at a place."""
BLIND = 3.0
"""Magnitudes from which on the map of the weaker places is white."""
PLANETS = 20
"""Planets for the test of how much of their light the model swallows."""

LEGEND = """noise:  uncertainty of the light of a point in the whole visit
rest:   68 % of all places in single images are below this value. 1.00 σ means pure noise
> 5σ:   places in the whole visit where more than noise remains
weaker: places where a planet must be more than 0.5 mag brighter than in empty sky"""


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    sky = commands.add_parser(
        "sky",
        help="subtract everything that does not move at a place, and show what remains",
        description="Explain all images of a place with a sky in which nothing moves, subtract "
        "it from the images of one visit, and show how well only noise remains.",
    )
    add_place(sky, detectors=(1, 2, 3), largest=LARGEST)
    add_visit(sky, "from which the fixed sky is subtracted")
    sky.add_argument(
        "--picture",
        type=Path,
        metavar="FILE",
        help="PNG file with the visit before (left) and after (middle), and where the search is "
        "weaker (right). A row for each detector",
    )
    sky.add_argument(
        "--save",
        type=Path,
        metavar="FILE",
        help="FITS file with before, after and noise in µJy, and the weaker places in magnitudes",
    )


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    place = study(options)
    if isinstance(place, int):
        return place
    field, sky, when = place.field, place.sky, place.when
    kept = kept_light(sky, field, place.searched)
    say(f"calculated in {time.monotonic() - place.started:.0f} s")
    pictures = sky.pictures()
    print(table(sky, pictures))
    bad = [picture.detector for picture in pictures if beyond(picture) > BADLY_EXPLAINED]
    for detector in bad:
        print(
            f"Detector {detector} does not work well here: too many places have more than noise. "
            f"This happens around very bright stars and in bright nebulae."
        )
    if len(bad) < len(pictures):
        print(
            f"A faint planet loses {100 * (1 - np.median(kept)):.0f} % of its light, because the "
            f"model explains it as a fixed one. One in ten loses more than "
            f"{100 * (1 - np.quantile(kept, 0.1)):.0f} % ({PLANETS} planets tested)."
        )
    lost = weaker(pictures)
    print(
        f"With all detectors together, a planet must be more than {WEAKER} mag brighter than in "
        f"empty sky in {share(lost > WEAKER)} of the field, and more than {MUCH_WEAKER:.0f} mag in "
        f"{share(lost > MUCH_WEAKER)}."
    )
    if options.picture:
        write_picture(options.picture, pictures)
        print(
            f"{options.picture}: before (left), after (middle), and where the search is weaker "
            f"(right, white is {BLIND:.0f} mag or more). A row for each detector"
        )
    if options.save:
        to_fits(field, pictures, when).writeto(options.save, overwrite=True)
        print(f"{options.save}: before, after and noise in µJy, and the weaker places in mag")
    return 0 if place.complete else 1


def kept_light(sky: FixedSky, field: SquareField, searched: Sequence[Exposure]) -> list[float]:
    """Return the share of the light that remains of planets with random orbits."""
    observers = [observer(exposure) for exposure in searched]
    planets = draw(
        "any-orbit",
        PLANETS,
        seed=1,
        ra=field.ra,
        dec=field.dec,
        size=field.size / 2,
        mjd=float(np.mean([exposure.mjd for exposure in searched])),
        together=1,
    )
    kept = []
    for k in range(PLANETS):
        planet = planets[k : k + 1]
        places = [
            planet.seen_from(place, exposure.mjd)
            for place, exposure in zip(observers, searched, strict=True)
        ]
        ra, dec = np.array(places)[..., 0].T
        shown = [
            _with_a_point(exposure, *place)
            for exposure, place in zip(searched, zip(ra, dec, strict=True), strict=True)
        ]
        kept.append(sky.kept_light(shown, ra, dec))
    return kept


def _with_a_point(exposure: Exposure, ra: float, dec: float) -> Exposure:
    """Return an image with one more point that has as much light as a pixel has noise.

    A planet that is this faint in every image can just be found with all images together.
    """
    image = exposure.image.copy()
    ((row, column),) = exposure.pixel(np.array([ra]), np.array([dec])).tolist()
    pixels, shares = star_image(exposure, row, column)
    image[pixels] += np.sqrt(np.nanmedian(exposure.variance)) * shares
    return replace(exposure, image=image)


def beyond(picture: SkyPicture) -> float:
    """Return the share of the places in percent that are beyond 5 σ in the whole visit."""
    signal = np.abs(picture.after / picture.noise)
    return 100 * float(np.mean(signal[np.isfinite(signal)] > 5))


def weaker(pictures: Sequence[SkyPicture]) -> NDArray[np.float64]:
    """Return by how many magnitudes a planet must be brighter at each place than in empty sky.

    Several detectors count as in the search: all of their light is added. A place that no image
    shows gets infinity.
    """
    weight = np.sum([np.nan_to_num(1 / picture.noise**2) for picture in pictures], axis=0)
    empty = sum(1 / picture.quiet**2 for picture in pictures)
    with np.errstate(divide="ignore"):
        return 1.25 * np.log10(empty / weight)


def share(places: NDArray[np.bool_]) -> str:
    """Return the share of places as text."""
    percent = 100 * float(np.mean(places))
    return f"{percent:.{0 if percent >= 10 or percent == 0 else 1}f} %"


def table(sky: FixedSky, pictures: Sequence[SkyPicture]) -> str:
    """Return a table that says how well the model explains the images."""
    head = f"{'Detector':>8s}{'images':>8s}{'stars':>7s}{'noise':>12s}{'rest':>9s}{'> 5σ':>10s}"
    lines = [f"{head}{'weaker':>10s}"]
    for part, picture in zip(sky.parts, pictures, strict=True):
        light, weight = part.remaining({})
        size = np.abs(light[weight > 0]) / np.sqrt(weight[weight > 0])
        noise = float(np.nanmedian(picture.noise))
        lines.append(
            f"{picture.detector:8d}{len(part.stack):8d}{len(part.stars):7d}"
            f"{noise:8.{0 if noise >= 100 else 2}f} µJy"
            f"{np.quantile(size, 0.683):7.2f} σ{beyond(picture):8.2f} %"
            f"{share(weaker([picture]) > WEAKER):>10s}"
        )
    return "\n".join([*lines, LEGEND])


def write_picture(path: Path, pictures: Sequence[SkyPicture]) -> None:
    """Write the visit before, after, and the map of the weaker places as a PNG file."""
    rows = []
    for picture in pictures:
        noise = float(np.nanmedian(picture.noise))
        lost = np.clip(weaker([picture]) / BLIND, 0, 1)
        rows.append([shades(picture.before, noise), shades(picture.after, noise), lost])
    write_png(path, rows)


def to_fits(field: SquareField, pictures: Sequence[SkyPicture], when: str) -> fits.HDUList:
    """Return a FITS file with four layers for each detector."""
    first = fits.PrimaryHDU()
    first.header["ORIGIN"] = "faintpath"
    first.header["RA"] = field.ra, "[deg] centre of the field"
    first.header["DEC"] = field.dec, "[deg] centre of the field"
    first.header["SIZE"] = field.size, "[arcsec] side length of the field"
    first.header["VISIT"] = when, "first and last day"
    file = fits.HDUList([first])
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [field.ra, field.dec]
    wcs.wcs.cdelt = [-STEP / 3600, STEP / 3600]
    for picture in pictures:
        middle = len(picture.noise) // 2 + 1
        wcs.wcs.crpix = [middle, middle]
        light = "uJy", "light of a point at this place"
        lost = "mag", "what a planet needs beyond empty sky"
        for name, values, unit in (
            ("BEFORE", picture.before, light),
            ("AFTER", picture.after, light),
            ("NOISE", picture.noise, light),
            ("WEAKER", weaker([picture]), lost),
        ):
            layer = fits.ImageHDU(
                values.astype(np.float32), wcs.to_header(), name=name, ver=picture.detector
            )
            layer.header["DETECTOR"] = picture.detector
            layer.header["BUNIT"] = unit
            file.append(layer)
    return file
