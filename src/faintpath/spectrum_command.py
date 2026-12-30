"""The ``faintpath spectrum`` command: the spectrum of one object from all its images."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from numpy.typing import NDArray

from faintpath.apart import MOST, Measurements
from faintpath.archive import ArchiveError
from faintpath.catalogues import BANDS, Band, known_brightness, sensitivity
from faintpath.environment import software_versions
from faintpath.gather import CROWD, Gathered, gather, stretches
from faintpath.molecules import GASES, ICES, Missing, missing_light, without_contradictions
from faintpath.options import Found, QuestionError, add_limits, add_target, find, say
from faintpath.quality import (
    HEAD,
    Disturbed,
    codes,
    disturbed,
    explained,
    listed,
    refusal,
    too_bright,
    why_middle,
    why_too_bright,
)
from faintpath.reflection import sunlight
from faintpath.spectrum import (
    CHANNELS,
    FEWEST,
    RANGES,
    SHARPNESS,
    Spectrum,
    detector_at,
    shown,
)
from faintpath.spectrum_drawing import Reference, draw
from faintpath.visits import days, visits
from faintpath.worlds import World

SCALE_ERROR = 0.03
"""All points together can be wrong by this share. It is the error of the brightness scale."""
AT_LIMIT = 0.1
"""If an object is too bright for this share of the images of a detector, ..."""
LIMIT_ERROR = 0.06
"""... its light there can be wrong by this share. For 43 such values of 37 standard stars, 68 % are
closer to the truth than 0.057, and for the 103 others closer than 0.024."""
SEEN = 3.0
"""An object is seen by a detector if its average light there has this many σ."""
SURE = 1.645
"""95 % of all values are below the average and this many σ."""
DEEP = 0.5
"""With a band this deep, the light in J, Ks and W1 depends strongly on the exact edges of the filters.
Compared with H, the published spectrum of Gliese 570 D (SpeX) has 24 % more light in J than 2MASS and
17 % less in Ks. That of SIMP J0136 (Webb) has 14 % more in W1 than WISE. Ours show the same."""
WARM = 4.0
"""No ice is looked for on a world that is closer to the Sun than this many AU. Rock has bands at the
same wavelengths, and beyond 2.5 µm the world shines by its own heat."""


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    spectrum = commands.add_parser(
        "spectrum",
        help="measure the spectrum of one object, and the molecules in it",
        description="Measure one object in all SPHEREx images, apart from its neighbours, and "
        "join everything to a spectrum from 0.75 to 5 µm. Say how much light is missing where "
        "water, methane and other molecules absorb, and whether the object changes.",
    )
    add_target(spectrum)
    add_limits(spectrum)
    spectrum.add_argument(
        "--visit",
        type=int,
        metavar="NUMBER",
        help="use only this visit (default: all). The first one has the number 1",
    )
    spectrum.add_argument(
        "--save",
        type=Path,
        metavar="FILE",
        help="FITS file with the spectrum, its covariance, and every single measurement",
    )
    spectrum.add_argument(
        "--picture",
        type=Path,
        metavar="FILE",
        help="SVG file with the light spread out by wavelength, and the exact values below it",
    )
    spectrum.set_defaults(size=0.0)


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    wanted, options.visit = options.visit, None
    try:
        found = find(options)
        count = len(visits([entry.mjd for entry in found.shown]))
        if wanted is not None and not 1 <= wanted <= count:
            there = "is only 1 visit" if count == 1 else f"are {count} visits"
            raise QuestionError(f"There {there}.")
        parts = stretches(found, wanted)
        if not parts:
            print("No image shows this object.")
            return 0
        gathered = gather(found.target, parts)
        if gathered.measured is not None and np.sum(shown(gathered.measured)) < FEWEST:
            print(refusal(found.target.name, gathered.measured))
            unwritten = [str(path) for path in (options.save, options.picture) if path]
            if unwritten:
                say(f"There is no spectrum, so this was not written: {', '.join(unwritten)}")
            return 1 if gathered.failed else 0
        result = Result.of(found, gathered)
    except (ArchiveError, ValueError) as problem:
        say(str(problem))
        return 1
    print(result.report())
    if options.save:
        result.to_fits().writeto(options.save, overwrite=True)
        print(f"{options.save}: the spectrum and every measurement in µJy")
    if options.picture:
        options.picture.write_text(result.drawing(), encoding="utf-8")
        print(f"{options.picture}: the light spread out by wavelength, and the exact values")
    return 1 if result.gathered.failed else 0


@dataclass(frozen=True)
class Known:
    """The brightness in the band of another telescope."""

    band: Band
    light: float
    """In µJy, from the catalogue."""
    measured: float
    error: float


@dataclass(frozen=True)
class Average:
    """The average light in one detector, over its channels."""

    detector: int
    images: int
    light: float
    """In µJy."""
    error: float

    @property
    def seen(self) -> bool:
        """Whether the object is seen at all."""
        return self.light > SEEN * self.error


@dataclass(frozen=True)
class Result:
    """The spectrum of an object, and everything that is said about it."""

    found: Found
    gathered: Gathered
    every: Measurements
    """All measurements, also those that cannot be used."""
    spectrum: Spectrum
    missing: list[Missing]
    known: list[Known]
    not_answered: dict[str, str]
    """Catalogues that gave no answer, with the reason."""

    @classmethod
    def of(cls, found: Found, gathered: Gathered) -> "Result":
        """Join the measurements, and compare them with what is known."""
        world = isinstance(found.target.body, World)
        every = gathered.measured
        if every is None:
            raise ArchiveError("The object is in none of the images.")
        spectrum = Spectrum(every, world=world)
        if world:
            if gathered.from_sun is not None and gathered.from_sun < WARM:
                reason = "so close to the Sun, rock absorbs at the same wavelengths as ice"
                missing = [Missing(ice, np.nan, np.nan, reason) for ice in ICES]
            else:
                missing = without_contradictions(missing_light(spectrum, ICES, _sunlight))
            return cls(found, gathered, every, spectrum, missing, [], {})
        # Catalogues measure a galaxy in larger circles than we do.
        galaxy = found.target.kind.startswith("galaxy")
        known, not_answered = ([], {}) if galaxy else _compared(found, gathered, spectrum)
        return cls(
            found, gathered, every, spectrum, missing_light(spectrum, GASES), known, not_answered
        )

    @cached_property
    def averages(self) -> list[Average]:
        """The average light in each detector that has seen the object."""
        channels, result = self.spectrum.channels, []
        for detector in range(1, len(RANGES) + 1):
            own = np.flatnonzero((channels.detector == detector) & np.isfinite(channels.light))
            if not len(own):
                continue
            places = channels.wavelength[own], channels.detector[own]
            light, covariance = self.spectrum.at(*places)
            images = int(np.sum(self.spectrum.measured.detector == detector))
            error = float(np.sqrt(covariance.mean()))
            result.append(Average(detector, images, float(light.mean()), error))
        return result

    @cached_property
    def disturbed(self) -> list[Disturbed]:
        """What disturbed the images, and whether it changed the light."""
        return disturbed(self.every, self.spectrum)

    @cached_property
    def blind(self) -> list[int]:
        """Detectors for which the object is too bright."""
        seen = {average.detector for average in self.averages if average.images >= FEWEST}
        return [d for d in range(1, len(RANGES) + 1) if self.every.at_least(d) and d not in seen]

    @cached_property
    def at_limit(self) -> list[int]:
        """Detectors for which the object is nearly too bright."""
        spoiled = np.isinf(self.every.full)
        seen = [average.detector for average in self.averages if average.detector not in self.blind]
        return [d for d in seen if np.mean(spoiled[self.every.detector == d]) >= AT_LIMIT]

    @property
    def name(self) -> str:
        """Name of the object."""
        return self.found.target.name

    def report(self) -> str:
        """Return the result in words and tables."""
        parts = [self._introduction(), *self._table()]
        if any(average.seen for average in self.averages):
            parts += ["", *self._visits(), self._changes(), "", *self._molecules()]
            if self.known:
                parts += ["", *self._comparison()]
            parts += ["", *explained(self.disturbed, len(self.every))]
            parts += ["", f"All points together can be too high or too low by {SCALE_ERROR:.0%}."]
            if self.at_limit:
                parts.append(
                    f"In {listed(self.at_limit)} by {LIMIT_ERROR:.0%}, because many images there "
                    f"cannot be used: it is too bright."
                )
        else:
            what = "Nothing is" if self.found.target.kind == "position" else f"{self.name} is not"
            parts += ["", f"{what} seen in these images. The limits above are the result."]
        return "\n".join([*parts, *(f"Note: {note}" for note in self.notes())])

    def _introduction(self) -> str:
        times = self.spectrum.measured.mjd
        count = len(self.spectrum.visits)
        visit = "1 visit" if count == 1 else f"{count} visits"
        return (
            f"{len(times)} measurements from {visit}, {days(times.min(), times.max())}. "
            f"{int(np.isfinite(self.spectrum.channels.light).sum())} of "
            f"{len(RANGES) * CHANNELS} channels are measured."
        )

    def _table(self) -> list[str]:
        lines, averages = ["", HEAD], {average.detector: average for average in self.averages}
        for detector, (first, last) in enumerate(RANGES, 1):
            average = averages.get(detector)
            if average is None or average.images < FEWEST:
                refused = too_bright(self.every, detector)
                if refused:
                    lines.append(refused)
                if refused or average is None:
                    continue
            value = (
                f"{average.light:,.{_digits(average.error)}f} ± "
                f"{average.error:,.{_digits(average.error)}f}"
                if average.seen
                else f"not seen, below {_most(average.light, average.error):,.0f}"
            )
            lines.append(
                f"D{average.detector}        {first:.2f} to {last:.2f} µm  {average.images:6d}  {value}"
            )
        return lines

    def _visits(self) -> list[str]:
        found = self.spectrum.visits
        if len(found) == 1:
            return ["Only one visit, so it is not known whether the object changes over months."]
        lines = ["Visit                       Images  Light, compared with all visits"]
        for visit in found:
            dates = days(visit.first, visit.last)
            lines.append(
                f"{dates:<26}  {visit.images:6d}  {visit.brightness:.1%} ± {visit.error:.1%}"
            )
        differ = "differ clearly" if self.spectrum.visits_differ else "do not differ clearly"
        coloured = self.spectrum.recoloured
        if not coloured:
            return [*lines, f"The visits {differ}."]
        lines.append(f"In all detectors together, the visits {differ}. But its colour changes.")
        lines.append("Compared with the other detectors:")
        for detector, visit in coloured:
            word = "brighter" if visit.brightness > 1 else "fainter"
            lines.append(
                f"  D{detector} is {abs(visit.brightness - 1):.0%} ± {visit.error:.0%} {word} from "
                f"{days(visit.first, visit.last)} than in the other visits."
            )
        lines.append("So the spectrum is an average of different ones, and can look wavy.")
        return lines

    def _changes(self) -> str:
        change = self.spectrum.change
        if change is None:
            return (
                "Whether it changes within hours cannot be said: too few images of two detectors "
                "were taken together."
            )
        if change.certain:
            return (
                f"It changes from image to image, typically by {change.typical:.1%} "
                f"({change.least:.1%} to {change.most:.1%}). Two detectors see it at the same time."
            )
        return f"No sure change from image to image. A typical one is below {change.most:.1%}."

    def _molecules(self) -> list[str]:
        reasons = {missing.why_not for missing in self.missing}
        if len(reasons) == 1 and "" not in reasons:
            return [f"Nothing can be said about molecules: {reasons.pop()}."]
        lines = ["Light that is missing where a molecule absorbs"]
        for missing in self.missing:
            if missing.why_not:
                value = f"cannot be said: {missing.why_not}"
            elif missing.there:
                value = f"{missing.depth:.0%} ± {max(missing.error, 0.01):.0%}"
            elif missing.perhaps:
                value = f"perhaps {missing.depth:.0%} ± {max(missing.error, 0.01):.0%}"
            elif missing.against > 0:
                value = (
                    f"{missing.depth:.0%} ± {max(missing.error, 0.01):.0%}, but no {missing.band.molecule}: "
                    f"nothing is missing at {missing.against:.2f} µm"
                )
            else:
                value = f"nothing clear, below {missing.most:.0%}"
            lines.append(f"  {missing.band.molecule:<15} {missing.band.middle:.2f} µm   {value}")
        return lines

    def _comparison(self) -> list[str]:
        lines = ["Compared with other telescopes, in µJy", "        Here            Catalogue"]
        for known in self.known:
            here = f"{known.measured:,.0f} ± {known.error:,.0f}"
            lines.append(
                f"  {known.band.name:<4}  {here:<14}  {known.light:,.0f} in {known.band.catalogue.name}, "
                f"{known.measured / known.light - 1:+.1%} here"
            )
        return lines

    def notes(self) -> list[str]:
        """Return what the user has to know about this result, one sentence each."""
        gathered, notes = self.gathered, []
        if gathered.star is not None and gathered.year is not None:
            notes.append(
                f"Gaia {gathered.star.number[0]} was at this place in {gathered.year}. Now it is "
                f"{gathered.away:.1f} arcseconds away, and this is its light."
            )
        elif gathered.star is not None and self.found.target.kind == "position":
            notes.append(
                f"the star that is meant is Gaia {gathered.star.number[0]}, "
                f"{gathered.away:.1f} arcseconds beside this position."
            )
        if gathered.together is not None:
            notes.append(
                f"known stars that cannot be told from it, because they are closer than 2 arcseconds or "
                f"much fainter and in the same pixel: {len(gathered.together)}. The light is that of "
                f"all together."
            )
        if self.found.target.kind.startswith("galaxy"):
            notes.append(
                "only light that looks like a point is measured. Of a galaxy that is larger than "
                "6 arcseconds, a part is missing."
            )
        if self.known and max((m.depth for m in self.missing if m.there), default=0) > DEEP:
            notes.append(
                "with bands this deep, J, Ks and W1 of the catalogues can differ by 10 to 25 %. "
                "Spectra from other telescopes show the same difference."
            )
        if gathered.crowd > MOST:
            notes.append(
                f"{gathered.crowd:,} known stars are closer than {CROWD:.0f} arcseconds, and many more "
                f"are on no list. In such a crowd the light can be wrong by 3 times its error."
            )
        if gathered.from_sun is not None:
            notes.append(
                f"the light is the one at the usual distance, {gathered.from_sun:.1f} AU from the Sun."
            )
        middle = why_middle(self.every)
        if middle:
            notes.append(middle)
        if self.blind:
            notes.append(why_too_bright(self.name, self.blind))
        notes += [f"no comparison with {name}: {why}" for name, why in self.not_answered.items()]
        if gathered.failed:
            notes.append(
                f"images that could not be loaded: {len(gathered.failed)}. Try again later."
            )
        return notes

    def drawing(self) -> str:
        """Return the spectrum as an SVG drawing."""
        references = []
        for known in self.known:
            wavelength, response = sensitivity(known.band)
            inside = wavelength[response > response.max() / 2]
            ends = float(inside.min()), float(inside.max())
            references.append(Reference(known.band.name, ends, known.light))
        about = f"{self.found.target.kind}. {self._introduction()}"
        if self.gathered.crowd > MOST:
            about += " Very crowded place: errors can be 3 times larger."
        return draw(
            self.name,
            about[0].upper() + about[1:],
            self.spectrum,
            self.gathered.near,
            self.missing,
            references,
            SCALE_ERROR,
            {d: self.every.at_least(d) for d in self.blind},
            dict.fromkeys(self.at_limit, LIMIT_ERROR),
        )

    def to_fits(self) -> fits.HDUList:
        """Return a FITS file with the spectrum, its covariance, and every measurement."""
        first = fits.PrimaryHDU()
        first.header["ORIGIN"] = "faintpath"
        first.header["CREATOR"] = f"faintpath {software_versions()['faintpath']}"
        first.header["OBJECT"] = self.name
        first.header["SCALERR"] = SCALE_ERROR, "error of all values together, as a share"
        for detector in self.at_limit:
            first.header[f"SCALERR{detector}"] = LIMIT_ERROR, f"the same in detector {detector}"
        if self.gathered.star is not None:
            first.header["GAIA"] = str(self.gathered.star.number[0]), "number of the star in Gaia"
        first.header["CROWD"] = (
            self.gathered.crowd,
            f"known stars closer than {CROWD:.0f} arcseconds",
        )
        if self.gathered.from_sun is not None:
            first.header["SUNDIST"] = self.gathered.from_sun, "[AU] distance the light is given for"
        channels, spectrum = self.spectrum.channels, self.spectrum
        table = Table(
            {
                "WAVELENGTH": channels.wavelength,
                "DETECTOR": channels.detector,
                "LIGHT": channels.light,
                "ERROR": channels.error,
            },
            units={"WAVELENGTH": "um", "LIGHT": "uJy", "ERROR": "uJy"},
        )
        _, covariance = spectrum.at(channels.wavelength, channels.detector)
        blind = np.isnan(channels.light)
        covariance[blind] = covariance[:, blind] = np.nan
        own = spectrum.measured
        every = Table(
            {
                "IMAGE": own.image,
                "DETECTOR": own.detector,
                "MJD": own.mjd,
                "WAVELENGTH": own.wavelength,
                "BANDWIDTH": own.band,
                "LIGHT": own.light,
                "ERROR": own.error,
                "NEIGHBOURS": own.beside,
                "SEEN": own.seen,
                "HALF_FULL": own.full,
                "CAUSES": codes(own.causes),
                "USED": spectrum.used,
            },
            units={
                "MJD": "d",
                "WAVELENGTH": "um",
                "BANDWIDTH": "um",
                "LIGHT": "uJy",
                "ERROR": "uJy",
                "NEIGHBOURS": "uJy",
            },
        )
        lost = self.every[~shown(self.every)]
        left_out = Table(
            {
                "IMAGE": lost.image,
                "DETECTOR": lost.detector,
                "MJD": lost.mjd,
                "WAVELENGTH": lost.wavelength,
                "SEEN": lost.seen,
                "AT_LEAST": lost.least,
                "CAUSES": codes(lost.causes),
            },
            units={"MJD": "d", "WAVELENGTH": "um", "AT_LEAST": "uJy"},
        )
        bands = Table(
            {
                "MOLECULE": [missing.band.molecule for missing in self.missing],
                "WAVELENGTH": [missing.band.middle for missing in self.missing],
                "MISSING": [missing.depth for missing in self.missing],
                "ERROR": [missing.error for missing in self.missing],
                "WHY_NOT": [missing.why_not for missing in self.missing],
            },
            units={"WAVELENGTH": "um"},
        )
        matrix = fits.ImageHDU(covariance.astype(np.float32), name="COVARIANCE")
        matrix.header["BUNIT"] = "uJy2"
        return fits.HDUList(
            [
                first,
                fits.BinTableHDU(table, name="SPECTRUM"),
                matrix,
                fits.BinTableHDU(every, name="MEASUREMENTS"),
                fits.BinTableHDU(left_out, name="LEFT_OUT"),
                fits.BinTableHDU(bands, name="MOLECULES"),
            ]
        )


def _sunlight(wavelength: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the light of the Sun as each channel of SPHEREx sees it, in any unit."""
    return sunlight(wavelength, wavelength / SHARPNESS[detector_at(wavelength) - 1])


def _digits(error: float) -> int:
    """Return how many digits after the point a value with this error needs."""
    return max(0, 1 - int(np.floor(np.log10(error)))) if error < 10 else 0


def _most(light: float, error: float) -> float:
    """Return the light that an object has at most, with 95 % probability."""
    return max(light, 0) + SURE * error


def _compared(
    found: Found, gathered: Gathered, spectrum: Spectrum
) -> tuple[list[Known], dict[str, str]]:
    """Compare a spectrum with catalogues. A star is looked up where it was in their year."""
    here = {band.name: spectrum.in_band(band) for band in BANDS}
    useful = [band for band in BANDS if here[band.name][0] > SEEN * here[band.name][1]]
    # A name from another list can lead to a star that Gaia knows better.
    target = (
        replace(found.target, body=gathered.star) if gathered.star is not None else found.target
    )

    def ask(catalogue: str) -> tuple[dict[str, float], dict[str, str]]:
        bands = [band for band in useful if band.catalogue.name == catalogue]
        ra, dec = target.places(Time(bands[0].catalogue.year, format="jyear").mjd)
        light, why = known_brightness(ra, dec, bands)
        return {name: float(values[0]) for name, values in light.items()}, dict(why)

    names = list(dict.fromkeys(band.catalogue.name for band in useful))
    light: dict[str, float] = {}
    not_answered: dict[str, str] = {}
    with ThreadPoolExecutor() as pool:
        for values, why in pool.map(ask, names):
            light |= values
            not_answered |= why
    known = [
        Known(band, light[band.name], *here[band.name])
        for band in useful
        if np.isfinite(light.get(band.name, np.nan))
    ]
    return known, not_answered
