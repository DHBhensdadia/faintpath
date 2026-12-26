"""Which planets a search would have found, as brightness, and as size and distance."""

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from faintpath.interiors import size
from faintpath.light import AB_ZERO
from faintpath.planting import Places
from faintpath.reflection import KINDS, Kind, reflected, sunlight

type Table = NDArray[np.float64]

VISUAL = 0.551, 0.088
"""Centre and width of the visual band V in µm."""
COLOURS = ("grey", *(f"{name}, {end}" for name in KINDS for end in ("darkest", "brightest")))
"""A planet that reflects all colours equally, and the darkest and brightest one of each kind."""
HALF, MOST = 0.5, 0.9
"""Shares of the planets for which limits are stated."""
SIMILAR = 0.35
"""Planets whose distances differ by this factor (as natural logarithm) count for each other."""
TRIED = 80
"""Distances for which a limit is calculated."""
REPEATS = 300
"""New samples of the planets that show how uncertain a limit is."""
MASSES = 1.0, 5.0, 10.0, 20.0
"""Of the planets in the table, in masses of the Earth."""


def light_of_a_unit(places: Sequence[Places], distance: Table) -> Table:
    """Return the light of planets in µJy, with the axes colour, image and planet.

    A unit of the grey planet has 1 µJy in the band V. A unit of the others is a planet with the
    radius of the Earth, at its own distance in AU. The light grows with the square of the radius.
    """
    light = np.zeros((len(COLOURS), len(places), len(distance)))
    white = sunlight(*VISUAL)
    for image, place in enumerate(places):
        light[0, image] = sunlight(place.wavelength, place.band) / white
        waves = place.wavelength, place.band
        for k, kind in enumerate(KINDS.values()):
            both = reflected(kind, (1.0, 1.0), distance, distance, *waves)
            light[2 * k + 1 : 2 * k + 3, image] = both
    return np.nan_to_num(light)


@dataclass(frozen=True)
class Limits:
    """How much light synthetic planets need to be found by one search."""

    distance: Table
    """Of each planet in AU."""
    places: Table
    """Where each planet was, in arcseconds to the north and to the west of the middle."""
    needed: Table
    """Units of light that each planet needs, a row for each of `COLOURS`. Infinite if it is never
    found, and NaN if a real candidate is beside it or if it is outside of the searched area."""
    searched: tuple[float, float]
    """Nearest and farthest distance of the search in AU."""
    predicted: NDArray[np.bool_]
    """Whether planets with some other light should be found,"""
    found: NDArray[np.bool_]
    """and whether the complete search found them."""

    @property
    def count(self) -> int:
        """How many planets say something about the limits."""
        return int(np.count_nonzero(~np.isnan(self.needed[0])))

    def magnitude(self, share: float) -> tuple[float, float]:
        """Return the visual magnitude up to which this share of grey planets is found.

        The second number is its uncertainty. If so many planets are never found, the magnitude is
        minus infinity, and an uncertainty that is not known is NaN.
        """
        needed = self.needed[0][~np.isnan(self.needed[0])]
        samples = np.random.default_rng(0).choice(needed, (REPEATS, len(needed)))
        many = np.quantile(samples, share, axis=1, method="higher")
        low, high = np.quantile(many, [0.16, 0.84], method="higher")
        spread = np.nan
        if np.isfinite(high):
            # Single planets make the limits of the samples jump, and one measure alone is too small.
            usual = np.std(np.log10(many[np.isfinite(many)]))
            spread = 2.5 * max(np.log10(high / low) / 2, usual)
        limit = np.quantile(needed, share, method="higher")
        return float(AB_ZERO - 2.5 * np.log10(limit)), float(spread)

    def smallest(self, colour: str, distance: Table, share: float) -> Table:
        """Return the radius from which this share of the planets is found, at some distances.

        In radii of the Earth. Planets at similar distances count most.
        """
        needed = self.needed[COLOURS.index(colour)]
        known = ~np.isnan(needed)
        own, needed = self.distance[known], needed[known]
        order = np.argsort(needed / own**4)
        near = np.log(distance)[:, None] - np.log(own[order])
        weight = np.exp(-0.5 * (near / SIMILAR) ** 2)
        reached = np.cumsum(weight, axis=1) >= share * weight.sum(axis=1, keepdims=True)
        light = (needed / own**4)[order][np.argmax(reached, axis=1)]
        return np.sqrt(light) * distance**2

    def reach(self, colour: str, radius: float, share: float) -> float:
        """Return the distance in AU up to which this share of planets of some size is found.

        It is NaN if this share is not even found at the nearest distance, and never larger than the
        farthest distance of the search.
        """
        distance = np.geomspace(*self.searched, TRIED)
        missed = self.smallest(colour, distance, share) > radius
        if missed[0]:
            return np.nan
        return float(distance[np.argmax(missed) - 1] if missed.any() else distance[-1])

    def reaches(self, kind: Kind, mass: float, share: float) -> tuple[float, float] | None:
        """Return this distance for the darkest and for the brightest planet of a kind and mass.

        There is no answer if no planet of this kind can have such a mass.
        """
        try:
            small, large = size(mass, kind.gas, kind.name == "rock")
        except ValueError:
            return None
        return (
            self.reach(f"{kind.name}, darkest", small, share),
            self.reach(f"{kind.name}, brightest", large, share),
        )

    def text(self) -> str:
        """Return the limits in words, and as a table."""
        masses = [f"{mass:g} Earth mass{'' if mass == 1 else 'es'}" for mass in MASSES]
        lines = [
            f"What this search would have found, measured with {self.count} synthetic planets:",
            f"- {self._brightness()},",
            "  if they reflect all colours equally",
            "- nine of ten planets with the colours of known worlds, up to these distances",
            "  (from the darkest to the brightest planet):",
            f"{'':12s}" + "".join(f"{mass:>18s}" for mass in masses),
        ]
        for name, kind in KINDS.items():
            cells = [self._cell(self.reaches(kind, mass, MOST)) for mass in MASSES]
            lines.append(f"{name:12s}" + "".join(f"{cell:>18s}" for cell in cells))
        right = np.count_nonzero(self.predicted == self.found)
        seen, every = np.count_nonzero(self.predicted), len(self.found)
        lines.append(
            f"Check: the complete search ran again with {every} planets close to their limit. {seen} "
            f"should be"
        )
        lines.append(f"found and {every - seen} missed. {right} of {every} had this result.")
        return "\n".join(lines)

    def _brightness(self) -> str:
        """Return up to which magnitude half and nine of ten of the planets are found, as text."""
        half, most = (
            f"V {limit:.2f}" + (f" ± {spread:.2f}" if np.isfinite(spread) else "")
            if np.isfinite(limit)
            else ""
            for limit, spread in map(self.magnitude, (HALF, MOST))
        )
        if not half:
            return "not even half of the planets, however bright they are"
        if not most:
            return (
                f"half of the planets with {half}, but never nine of ten, however bright they are"
            )
        return f"half of the planets with {half}, and nine of ten with {most}"

    def _cell(self, reach: tuple[float, float] | None) -> str:
        """Return the distances of the darkest and the brightest planet as text."""
        if reach is None:
            return "-"
        # More than two digits would say more than we know.
        names = [
            "none" if np.isnan(d) else f"{'>' * (d >= self.searched[1])}{float(f'{d:.2g}'):.0f}"
            for d in reach
        ]
        if names == ["none", "none"]:
            return "none"
        return names[0] + (" AU" if names[0] == names[1] else f" to {names[1]} AU")

    def save(self, path: Path) -> None:
        """Write the smallest planets that are found at each distance to a CSV file."""
        distance = np.geomspace(*self.searched, TRIED)
        with path.open("w", newline="", encoding="utf-8") as file:
            lines = csv.writer(file)
            lines.writerow(["kind", "planet", "share_found", "distance_au", "radius_earth"])
            for colour in COLOURS[1:]:
                for share in (HALF, MOST):
                    radius = self.smallest(colour, distance, share)
                    for d, r in zip(distance.tolist(), radius.tolist(), strict=True):
                        lines.writerow([*colour.split(", "), share, f"{d:.2f}", f"{r:.3f}"])
