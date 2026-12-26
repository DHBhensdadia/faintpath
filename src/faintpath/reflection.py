"""Sunlight that a distant planet sends back: from the darkest to the brightest of its kind.

A planet that nobody has seen can only be compared with worlds that we know. The table
`reflectivity.csv` says which share of the sunlight they reflect at each wavelength, from
published spectra and from our own measurements in SPHEREx images. Planets with methane gas are
almost black in the infrared, so one reflectivity for all colours would be wrong by up to 500
times.
"""

import csv
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

import numpy as np
from numpy.typing import ArrayLike, NDArray

AU = 149_597_870.7
"""Astronomical unit in km."""
EARTH = 6371.0
"""Radius of the Earth in km."""
STEP = 1 / 160
"""Distance of the wavelengths in the table, as a share of the wavelength."""
KNOWN = 0.99
"""Share of a band that the table has to cover."""


@dataclass(frozen=True)
class Kind:
    """Planets that reflect the light in a similar way."""

    name: str
    meaning: str
    worlds: tuple[str, ...]
    """Names of the columns in the table: real worlds, or calculated ones."""
    gas: bool
    """Planets with a thick atmosphere of hydrogen are larger than bare ones of the same mass."""
    wider: float = 0.1
    """Share by which the range is wider than the known worlds, because each of them has brighter
    and darker sides."""
    clouds: float = 0.0
    """What high clouds can add to the reflectivity, equally at all wavelengths."""

    def reflectivity(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the lowest and the highest reflectivity at the wavelengths of the table."""
        known = np.array([_table()[world] for world in self.worlds])
        lowest = np.fmin.reduce(known) * (1 - self.wider)
        return lowest, np.fmax.reduce(known) * (1 + self.wider) + self.clouds


KINDS = {
    kind.name: kind
    for kind in (
        # On Neptune SPHEREx saw high clouds add up to 0.003 within half a year.
        Kind(
            "neptune",
            "gas with methane, like Uranus and Neptune",
            ("Uranus", "Uranus 2025", "Neptune", "Neptune July 2025", "Neptune December 2025"),
            gas=True,
            clouds=0.003,
        ),
        Kind(
            "clear",
            "clear hydrogen, so cold that the methane is frozen (calculated, never seen)",
            ("clear, 0.1 methane", "clear, 1e-6 methane"),
            gas=True,
            wider=0,
        ),
        Kind(
            "methane-ice",
            "bare, with frozen methane, like Pluto, Triton, Eris and Makemake",
            ("Pluto", "Pluto 2026", "Triton", "Eris", "Makemake"),
            gas=False,
        ),
        Kind(
            "water-ice",
            "bare, with water ice, like Haumea, Enceladus and the moons of Uranus",
            ("Haumea", "Ariel", "Umbriel", "Titania", "Oberon", "Enceladus"),
            gas=False,
        ),
        Kind(
            "rock",
            "bare rock, like Mercury, Mars, Ceres and the Moon",
            ("Mercury", "Mars", "Moon", "Ceres"),
            gas=False,
        ),
    )
}


def wavelengths() -> NDArray[np.float64]:
    """Return the wavelengths of the table in µm."""
    return _table()["wavelength"]


def sunlight(wavelength: ArrayLike, band: ArrayLike) -> NDArray[np.float64]:
    """Return the light of the Sun at a distance of 1 AU, in µJy, averaged over bands."""
    return average(_table()["sunlight"], wavelength, band)


def reflected(
    kind: Kind,
    radius: tuple[float, float],
    from_sun: ArrayLike,
    from_earth: ArrayLike,
    wavelength: ArrayLike,
    band: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the least and the most sunlight in µJy that a planet sends to us.

    Parameters
    ----------
    kind
        What its surface or its air is like.
    radius
        Smallest and largest radius, in radii of the Earth.
    from_sun, from_earth
        Distances in AU. Beyond 20 AU we always see the full disc.
    wavelength, band
        Centre and width of the bands in µm. Where the reflectivity is not known, the light is NaN.
    """
    arriving, distance = _table()["sunlight"], np.asarray(from_sun) * np.asarray(from_earth)
    low, high = (
        average(arriving * share, wavelength, band) * (size * EARTH / AU / distance) ** 2
        for share, size in zip(kind.reflectivity(), radius, strict=True)
    )
    return low, high


def average(
    values: NDArray[np.float64], wavelength: ArrayLike, band: ArrayLike
) -> NDArray[np.float64]:
    """Return the mean over bands of something that is known at the wavelengths of the table.

    It is NaN if the table covers less than almost all of a band.
    """
    middle = wavelengths()
    edges = np.append(middle * np.exp(-STEP / 2), middle[-1] * np.exp(STEP / 2))
    known = np.isfinite(values)
    centre, half = np.asarray(wavelength, float), np.asarray(band, float) / 2

    def total(parts: NDArray[np.float64]) -> NDArray[np.float64]:
        sums = np.append(0, np.cumsum(parts * np.diff(edges)))
        return np.interp(centre + half, edges, sums) - np.interp(centre - half, edges, sums)

    width = total(known.astype(float))
    enough = width > KNOWN * 2 * half
    return np.where(enough, total(np.where(known, values, 0)) / np.where(enough, width, 1), np.nan)


@cache
def _table() -> dict[str, NDArray[np.float64]]:
    text = files("faintpath").joinpath("reflectivity.csv").read_text()
    names, *lines = csv.reader(text.splitlines())
    values = np.array([[float(value or "nan") for value in line] for line in lines])
    return dict(zip(names, values.T, strict=True))
