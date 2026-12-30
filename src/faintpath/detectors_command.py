"""The ``faintpath detectors`` command: a place in all six detectors at once."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray

from faintpath.archive import DETECTORS
from faintpath.deep import DeepImage, magnitude
from faintpath.detectors_drawing import Look, draw_detectors
from faintpath.disturbances import TOO_BRIGHT, Cause
from faintpath.fixedsky import DetectorSky
from faintpath.gather import earlier
from faintpath.options import Found, add_place, add_visit
from faintpath.painting import Painter
from faintpath.quality import listed, why_hidden
from faintpath.sky_window import Place
from faintpath.spectrum import CHANNELS, RANGES
from faintpath.square import SquareField
from faintpath.stack import STEP
from faintpath.study import LARGEST, NoStudyError, StarLists, arrange, look_up, studies
from faintpath.target import from_earth
from faintpath.watch import evenly

SMALLEST = 3.0
"""Side length in arcminutes. In a smaller field there are too few stars to compare images."""
SEEN = 5.0
"""The target is seen if its light has this many σ."""
SAME = 4.0
"""A known star this close to the target, in arcseconds, is the target."""
APART = 0.03
"""Error of the light of close neighbours that is taken away, as a share of it. Measured with a pair
of stars 6 arcseconds apart: 0 to 2 % in five detectors, compared with its spectrum."""
SMEARED = 6.0
"""A target that moves by more arcseconds has no sharp picture."""


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    detectors = commands.add_parser(
        "detectors",
        help="see a place in all six detectors, from 0.75 to 5 µm",
        description="Paint a place in each detector from all its images, arranged as in the "
        "telescope. Say how many colours were seen, how faint a point can be, and how bright the "
        "target is.",
    )
    add_place(detectors, detectors=DETECTORS, largest=LARGEST, smallest=SMALLEST)
    add_visit(detectors, "in which a moving target is shown")
    detectors.add_argument(
        "--picture",
        type=Path,
        metavar="FILE",
        help="SVG file with the six pictures. Any browser shows it",
    )
    detectors.add_argument(
        "--save",
        type=Path,
        metavar="FILE",
        help="FITS file with the pictures in MJy/sr and their uncertainties",
    )


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    try:
        found = look_up(options)
        study = next(studies(arrange(found, choose=evenly, together=True)))
    except NoStudyError as reason:
        return reason.code
    views = [Seen.of(found, part) for part in study.sky.parts]
    if not views:
        return 1
    print(table(found, views))
    if options.picture:
        options.picture.write_text(drawing(found, views), encoding="utf-8")
        print(f"{options.picture}: the place in {len(views)} detectors. Any browser shows it")
    if options.save:
        to_fits(found, views).writeto(options.save, overwrite=True)
        print(f"{options.save}: the pictures in MJy/sr, with their uncertainties")
    return 0 if study.complete else 1


@dataclass(frozen=True)
class Seen:
    """A place in one detector."""

    painter: Painter
    deep: DeepImage
    wavelengths: NDArray[np.float64]
    """Of each image, in the middle of the field, in µm."""
    place: Place | None
    """Where the target is, in arcseconds to the north and west, if it is in the field."""
    light: float
    """Of the target in µJy. NaN if it was not measured."""
    error: float
    moved: float
    """Arcseconds that the target moves in these images."""
    hidden: Cause | None = None
    """Why the target was not measured although it is in the field."""

    @classmethod
    def of(cls, found: Found, sky: DetectorSky) -> Self:
        """Paint the images of a detector. Of a target that moves away, only those of one visit."""
        frames = sky.stack.frames
        times = np.array([frame.exposure.mjd for frame in frames])
        images = np.arange(len(frames))
        if not found.stays:
            own = [found.entries[k].mjd for k in found.chosen]
            images = np.flatnonzero((times >= min(own)) & (times <= max(own)))
        painter = Painter(sky)
        deep = DeepImage.of(painter, images)
        waves = np.array([np.median(frames[k].wavelength) for k in images.tolist()])
        places = np.stack(found.field.offsets(*found.target.places(times[images])))
        moved = float(np.max(np.ptp(places, axis=1), initial=0)) if places.size else np.nan
        north, west = places.mean(axis=1).tolist()
        inside = max(abs(north), abs(west)) <= found.field.size / 2  # false for NaN
        place = (north, west) if inside else None
        light = cls._light(painter, deep, place) if place else (np.nan, np.nan)
        hidden = None
        if place and not np.isfinite(light[0]):
            own = [frames[k].exposure for k in images.tolist()]
            hidden = why_hidden(own, *found.target.places(times[images]))
        return cls(painter, deep, waves, place, *light, moved, hidden)

    @staticmethod
    def _light(painter: Painter, deep: DeepImage, place: Place) -> tuple[float, float]:
        """Return the light of the target and its error: that of a known star, or of a point.

        The images show close stars together. The model of the sky knows the share of each of them.
        """
        painting = deep.painting
        for k, group in enumerate(painter.groups):
            places = [painter.place(star, painting.images) - place for star in group.tolist()]
            away = np.hypot(*np.transpose(places))
            if away.min() < SAME:
                usual = painter.star_light[group]
                share = usual[np.argmin(away)] / usual.sum()
                light = float(painting.group_light[k])
                error = np.hypot(share * painting.group_noise[k], APART * (1 - share) * light)
                return share * light, float(error)
        row, column = np.rint(np.array(place) / STEP).astype(int) + len(deep.light) // 2
        noise = float(np.hypot(deep.noise[row, column], np.nan_to_num(deep.crowd)))
        return float(deep.light[row, column]), noise

    @property
    def detector(self) -> int:
        """Its number."""
        return self.painter.sky.stack.detector


def table(found: Found, views: list[Seen]) -> str:
    """Return what each detector sees, as text."""
    lines = [
        f"Detector  Wavelengths      Images  Channels  Points down to         {found.target.name}"
    ]
    for seen in views:
        first, last = RANGES[seen.detector - 1]
        depth = f"{magnitude(seen.deep.depth):.1f} mag ({seen.deep.depth:,.0f} µJy)"
        if not np.isfinite(seen.light):
            light = "not measured" if seen.place else "not in the field"
        elif seen.light > SEEN * seen.error:
            light = f"{seen.light:,.0f} ± {seen.error:,.0f} µJy"
        else:
            light = f"not seen, {seen.light:,.0f} ± {seen.error:,.0f} µJy"
        lines.append(
            f"D{seen.detector}        {first:.2f} to {last:.2f} µm  {len(seen.wavelengths):6d}  "
            f"{f'{seen.painter.channels} of {CHANNELS}':<8}  {depth:<21}  {light}"
        )
    if any(np.isfinite(seen.light) for seen in views):
        lines.append(
            "The light is the average of the images, and its scale can be wrong by 3%. faintpath "
            "spectrum measures each wavelength."
        )
    lines += _left(found)
    missing = sorted(set(found.limits["detectors"]) - {seen.detector for seen in views})
    if missing:
        have = "have" if missing[1:] else "has"
        lines.append(f"Note: {listed(missing)} {have} not seen this place in enough images.")
    for cause in dict.fromkeys(seen.hidden for seen in views if seen.hidden):
        hidden = listed([seen.detector for seen in views if seen.hidden == cause])
        more = " faintpath spectrum can use a part of them." if cause == TOO_BRIGHT else ""
        lines.append(
            f"Note: in {hidden}, no pixel of {found.target.name} is good in enough images. "
            f"The usual reason: {cause.name}.{more}"
        )
    moved = max(seen.moved for seen in views)
    if moved > SMEARED:
        lines.append(
            f"Note: {found.target.name} moves by {moved:.0f}″ in these images, so its picture is "
            f"smeared. faintpath spectrum follows it and measures its light."
        )
    return "\n".join(lines)


def _left(found: Found) -> list[str]:
    """Return a note if a star was at a typed position some years ago, but is not there today."""
    stars = StarLists.around(found.field).field
    if found.target.kind != "position" or not len(stars):
        return []
    now = float(np.median([entry.mjd for entry in found.entries]))
    ra, dec = (float(part[0]) for part in found.target.places(now))
    number, year = earlier(stars, ra, dec)
    places = stars[number : number + 1].seen_from(from_earth(now))
    away = np.hypot(*SquareField(ra, dec, 0).offsets(*(part.ravel() for part in places)))[0]
    if year is None or away < SAME:
        return []
    note = (
        f"Note: Gaia {stars.number[number]} was at this place in {year}. Now it is {away:.0f}″ away. "
        f"faintpath spectrum measures its light."
    )
    return [note]


def drawing(found: Found, views: list[Seen]) -> str:
    """Return the pictures of all detectors as an SVG drawing."""
    looks = []
    for seen in views:
        picture = seen.painter.point_light(seen.deep.painting.light)
        noise = seen.painter.point_light(seen.deep.painting.noise)
        looks.append(
            Look(
                seen.detector,
                picture,
                float(np.nanmedian(noise)),
                seen.wavelengths.tolist(),
                f"points to {magnitude(seen.deep.depth):.1f} mag",
            )
        )
    count = sum(len(seen.wavelengths) for seen in views)
    when = found.when if not found.stays else "all visits"
    about = f"{found.field.size / 60:g}′ of sky in {count} images, {when}"
    return draw_detectors(found.target.name, about, looks, views[0].place)


def to_fits(found: Found, views: list[Seen]) -> fits.HDUList:
    """Return a FITS file with a picture and its uncertainty for each detector."""
    first = fits.PrimaryHDU()
    first.header["ORIGIN"] = "faintpath"
    first.header["OBJECT"] = found.target.name
    parts: list[fits.PrimaryHDU | fits.ImageHDU] = [first]
    for seen in views:
        painting = seen.deep.painting
        header = found.field.coordinates(STEP, len(painting.light))
        header["BUNIT"] = "MJy/sr"
        header["DETECTOR"] = seen.detector
        header["IMAGES"] = len(painting.images)
        header["CHANNELS"] = seen.painter.channels, "of 17, all count the same"
        header["DEPTH"] = seen.deep.depth, "[uJy] faintest point that can be seen"
        for name, picture in (("LIGHT", painting.light), ("NOISE", painting.noise)):
            data = picture.astype(np.float32)
            parts.append(fits.ImageHDU(data, header, name=f"{name}{seen.detector}"))
    return fits.HDUList(parts)
