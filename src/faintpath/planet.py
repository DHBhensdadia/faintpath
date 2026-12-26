"""The ``faintpath planet`` command: how bright a planet would look to SPHEREx.

Nobody knows what an undiscovered planet is made of. So the answer is always a range for each kind
of planet: from the smallest and darkest one to the largest and brightest one.
"""

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from faintpath.drawing import Panel, draw_ranges
from faintpath.interiors import LARGEST, SMALLEST_BARE, most_heat, size, temperature
from faintpath.light import AB_ZERO
from faintpath.options import between, say
from faintpath.reflection import KINDS, Kind, reflected, sunlight, wavelengths

VISUAL = 0.551, 0.088
"""Centre and width of the visual band V in µm."""
RANGES = np.array(
    [(0.75, 1.11), (1.11, 1.64), (1.64, 2.42), (2.42, 3.82), (3.82, 4.42), (4.42, 5.00)]
)
"""Wavelengths of the six detectors in µm."""
DETECTORS = RANGES.mean(axis=1), np.diff(RANGES)[:, 0]
"""Centres and widths of the detectors."""
SEARCHED = 3
"""Number of detectors that the search uses, beginning with the shortest wavelengths."""
NOISE = np.array([42.0, 39.0, 32.0])
"""Usual noise of the light of a point in one image of these detectors, in µJy."""
WIDTH = 1 / 40
"""Width of the bands for pictures and stored files, as a share of the wavelength."""
FAINTEST = 35.0
"""Fainter magnitudes are not written out."""
NEAREST, FARTHEST = 20.0, 5000.0
"""Distances in AU. Nearer planets do not always show us their full disc."""


@dataclass(frozen=True)
class Planet:
    """A planet of one kind, with everything that we do not know about it as a range."""

    kind: Kind
    radius: tuple[float, float]
    """Smallest and largest, in radii of the Earth."""
    distance: float
    """From the Sun in AU. SPHEREx looks at right angles to the Sun, so it is as far from us."""
    warmth: float | None = None
    """Highest temperature in K. Without it, the own heat is left out."""

    def light(
        self, wavelength: ArrayLike, band: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the least and the most light in µJy, averaged over bands given in µm."""
        low, high = reflected(
            self.kind, self.radius, self.distance, self.distance, wavelength, band
        )
        if self.has_heat and self.warmth is not None:
            high = high + most_heat(self.warmth, self.radius[1], self.distance, wavelength, band)
        return low, high

    @property
    def has_heat(self) -> bool:
        """Tell whether the own heat could be seen: only through a clear sky."""
        return self.kind.name == "clear" and self.warmth is not None

    def like_grey(self) -> tuple[float, float]:
        """Return the faintest and the brightest visual magnitude for a search.

        A search states its limits for planets that reflect all colours equally. With the usual
        noise, such a planet of this magnitude gives the same signal as this one.
        """
        middle, width = DETECTORS[0][:SEARCHED], DETECTORS[1][:SEARCHED]
        grey = sunlight(middle, width) / sunlight(*VISUAL)
        low, high = (
            np.sum(light / NOISE**2) / np.sum(grey / NOISE**2)
            for light in self.light(middle, width)
        )
        return float(magnitude(low)), float(magnitude(high))


def magnitude(light: ArrayLike) -> NDArray[np.float64]:
    """Return AB magnitudes for light in µJy."""
    with np.errstate(divide="ignore"):
        return AB_ZERO - 2.5 * np.log10(np.asarray(light, float))


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    planet = commands.add_parser(
        "planet",
        help="calculate how bright a distant planet would look",
        description="Calculate how bright a planet of a given mass or size would look to SPHEREx, "
        "for five kinds of planet. The answer is a range, because nobody knows what an "
        "undiscovered planet is made of.",
    )
    large = planet.add_mutually_exclusive_group(required=True)
    large.add_argument(
        "--mass", type=between(SMALLEST_BARE, LARGEST), help="in masses of the Earth, 0.1 to 50"
    )
    large.add_argument("--radius", type=between(0.01, 12), help="in radii of the Earth")
    planet.add_argument(
        "--distance",
        type=between(NEAREST, FARTHEST),
        required=True,
        help="from the Sun in AU, 20 to 5000",
    )
    planet.add_argument(
        "--surface",
        choices=KINDS,
        action="append",
        help="only this kind of planet (can be used several times)",
    )
    planet.add_argument(
        "--temperature",
        type=between(10, 65),
        help="highest temperature in K (default: from the mass)",
    )
    planet.add_argument("--picture", type=Path, metavar="FILE", help="SVG drawing of the ranges")
    planet.add_argument(
        "--save", type=Path, metavar="FILE", help="CSV file with the light at every wavelength"
    )


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    planets, problems = [], []
    for name in options.surface or KINDS:
        try:
            planets.append(_planet(KINDS[name], options))
        except ValueError as problem:
            problems.append(f"{name}: {problem}")
    title = (
        f"A planet of {options.mass:g} Earth masses"
        if options.mass
        else f"A planet with {options.radius:g} times the radius of the Earth"
    )
    title += f", {options.distance:g} AU from the Sun"
    for problem in problems:
        say(problem)
    if not planets:
        return 1
    print(table(title, planets))
    if options.save:
        _write(options.save, planets)
    if options.picture:
        options.picture.write_text(picture(title, planets), encoding="utf-8")
    return 0


def _planet(kind: Kind, options: argparse.Namespace) -> Planet:
    warmth = options.temperature
    if options.radius:
        return Planet(kind, (options.radius, options.radius), options.distance, warmth)
    radius = size(options.mass, kind.gas, rocky=kind.name == "rock")
    if kind.gas and warmth is None:
        warmth = temperature(options.mass)[1]
    return Planet(kind, radius, options.distance, warmth)


def table(title: str, planets: Sequence[Planet]) -> str:
    """Return the ranges in the visual band and in the six detectors, with their assumptions."""
    names = [f"{low:.2f}-{high:.2f}" for low, high in RANGES]
    lines = [
        title,
        f"{'':12s}{'radius':>10s}{'visual':>12s}" + "".join(f"{name:>12s}" for name in names),
    ]
    for planet in planets:
        middle, width = (np.append(v, d) for v, d in zip(VISUAL, DETECTORS, strict=True))
        low, high = (magnitude(light) for light in planet.light(middle, width))
        radius = _range(*planet.radius, 1)
        both = zip(high.tolist(), low.tolist(), strict=True)
        values = "".join(f"{_range(*ends):>12s}" for ends in both)
        lines.append(f"{planet.kind.name:12s}{radius:>10s}{values}")
    lines += ["", "For a search, as hard to find as a grey planet of visual magnitude"]
    for planet in planets:
        faintest, brightest = planet.like_grey()
        lines.append(f"{planet.kind.name:12s}{_range(brightest, faintest):>10s}")
    lines += ["", *(f"{planet.kind.name}: {planet.kind.meaning}" for planet in planets)]
    lines += [
        "radius: in radii of the Earth",
        "visual and wavelengths in µm: AB magnitudes from the brightest to the faintest planet",
    ]
    for planet in planets:
        if planet.has_heat:
            lines.append(
                f"The brightest clear planet has {planet.warmth:.0f} K and no cloud at all. "
                "Its own heat can be anything from this to nothing."
            )
    lines.append("A planet unlike all worlds that we know can be outside of these ranges.")
    return "\n".join(lines)


def picture(title: str, planets: Sequence[Planet]) -> str:
    """Return an SVG drawing with one panel for each kind of planet."""
    middle = wavelengths()
    panels = []
    for planet in planets:
        low, high = planet.light(middle, WIDTH * middle)
        panels.append(Panel(planet.kind.name, planet.kind.meaning, magnitude(high), magnitude(low)))
    return draw_ranges(title, middle, panels, RANGES)


def _range(first: float, last: float, digits: int = 1) -> str:
    """Return two numbers as a range, or a dash if they are not known."""
    if not np.isfinite(first):
        return "-"
    one = f"{first:.{digits}f}"
    if last > FAINTEST:
        return f">{one}"
    two = f"{last:.{digits}f}"
    return one if one == two else f"{one}-{two}"


def _write(path: Path, planets: Sequence[Planet]) -> None:
    """Store the light at every wavelength, one line for each wavelength and kind of planet."""
    middle = wavelengths()
    width = WIDTH * middle
    with path.open("w", newline="") as file:
        lines = csv.writer(file)
        lines.writerow(["kind", "wavelength_um", "band_um", "least_ujy", "most_ujy"])
        for planet in planets:
            for wave, band, *light in zip(middle, width, *planet.light(middle, width), strict=True):
                if np.isfinite(light).all():
                    values = (f"{value:.4g}" for value in (wave, band, *light))
                    lines.writerow([planet.kind.name, *values])
