"""What follows from the mass of a cold planet: its size, its temperature and its own heat.

The numbers come from models of cold planets far from any star. Laws from planets of other stars
are not used, because almost all of those are hot, and heat makes them larger.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from faintpath.reflection import average, wavelengths

SMALLEST_GAS, SMALLEST_BARE, LARGEST = 3.0, 0.1, 50.0
"""Range of masses in masses of the Earth. The models with gas begin at 5, and we continue their
lines a little."""

THIN = 5.0, 2.71, 0.266
"""Mass, radius and exponent for 10 % of hydrogen and helium around a rocky planet, from the
planets with 5 and 15 Earth masses in table 1 of Fortney et al. (2016, arXiv 1604.07424)."""
THICK = np.array(
    [
        (3, 3.80),  # the line from 8 to 5 Earth masses continued
        (5, 4.12),
        (8, 4.44),
        (10, 5.22),  # Linder & Mordasini (2016, arXiv 1602.07465), with 50 % of gas
        (12, 5.57),
        (15, 6.16),
        (20, 6.74),
        (35, 7.76),
        (50, 8.33),
    ]
)
"""Mass and radius with 40 to 90 % of hydrogen and helium. Same table."""

GROWTH = 1 / 3.7
"""Exponent of the mass in the radius of a planet without gas."""
IRON, ROCK, ICE = 0.92, 1.07, 1.41
"""Radius of one Earth mass with an iron core of 70 % as in Mercury, without iron, and of pure ice.
From Zeng et al. (2016, arXiv 1512.08827) and Zeng et al. (2019, arXiv 1906.04253). The first law
was made for iron cores up to 40 %, and we continue it."""

WARMEST = np.array(
    [(3, 38.0), (5, 42.2), (8, 46.2), (10, 48.3), (20, 50.6), (35, 57.5), (50, 63.3)]
)
"""Mass and highest temperature in K of the models, from the same table of Fortney et al."""
COLDEST = 0.6
"""The coldest planet has this share of it. Uranus is much colder than such models say, and with
its poor flow of heat a planet of 10 Earth masses has 27 to 33 K instead of 47 K."""

HEAT = np.array(
    [  # wavelength in µm, Vega's light in Jy, magnitudes for 40, 50 and 60 K
        (3.35, 309.5, 20.5, 16.1, 11.7),
        (3.77, 249.0, 20.5, 15.8, 11.1),
        (4.60, 171.8, 22.8, 17.2, 13.3),
        (4.68, 163.0, 23.9, 17.7, 13.5),
    ]
)
"""Own light of a planet without clouds and almost without methane, with the size of Neptune at
622 AU: table 2 of Fortney et al. (2016). At 60 K the first three values are continued from 40 and
50 K, because the table has only a planet with methane there."""
HEAT_BEGINS = 3.0
"""Below this wavelength in µm, hydrogen lets no heat through."""
NEPTUNE, MODEL_DISTANCE = 3.865, 622.0
"""Radius (in radii of the Earth) and distance (in AU) in that table."""
HOTTEST = 65.0
"""The table ends at 60 K."""


def size(mass: float, gas: bool, rocky: bool = False) -> tuple[float, float]:
    """Return the smallest and the largest radius for a mass, in units of the Earth.

    Parameters
    ----------
    mass
        In masses of the Earth.
    gas
        Whether the planet has a thick atmosphere of hydrogen and helium.
    rocky
        Whether a planet without gas also has no ice.
    """
    least = SMALLEST_GAS if gas else SMALLEST_BARE
    if not least <= mass <= LARGEST:
        kind = "with gas" if gas else "without gas"
        raise ValueError(f"sizes are known for {least:g} to {LARGEST:g} Earth masses {kind}")
    if gas:
        start, radius, exponent = THIN
        return radius * (mass / start) ** exponent, _between(THICK, mass)
    return IRON * mass**GROWTH, (ROCK if rocky else ICE) * mass**GROWTH


def temperature(mass: float) -> tuple[float, float]:
    """Return the lowest and the highest temperature in K of a planet with gas.

    The planet is as old as the Sun and far away from it.
    """
    warmest = _between(WARMEST, mass)
    return COLDEST * warmest, warmest


def most_heat(
    warmth: float, radius: float, distance: ArrayLike, wavelength: ArrayLike, band: ArrayLike
) -> NDArray[np.float64]:
    """Return the most light in µJy that a planet sends out by its own heat.

    It is an upper limit. Clouds or methane can hide all of it: at 4.7 µm the real Neptune shows 50
    times less than this model.

    Parameters
    ----------
    warmth
        Temperature in K.
    radius
        In radii of the Earth.
    distance
        From us, in AU.
    wavelength, band
        Centre and width of the bands in µm.
    """
    if warmth > HOTTEST:
        raise ValueError(f"the models of the own heat end at {HOTTEST:g} K")
    steps = np.array([40.0, 50, 60])
    k = 0 if warmth < steps[1] else 1  # the magnitudes follow straight lines, also outside
    share = (warmth - steps[k]) / 10
    magnitudes = HEAT[:, 2 + k] * (1 - share) + HEAT[:, 3 + k] * share
    light = np.log(HEAT[:, 1] * 1e6) - 0.4 * np.log(10) * magnitudes
    grid = wavelengths()
    spectrum = np.where(grid < HEAT_BEGINS, 0, np.exp(np.interp(grid, HEAT[:, 0], light)))
    nearer = radius / NEPTUNE * MODEL_DISTANCE / np.asarray(distance)
    return average(spectrum, wavelength, band) * nearer**2


def _between(table: NDArray[np.float64], mass: float) -> float:
    """Return a value between those of the table, along straight lines of the logarithms."""
    masses, values = np.log(table.T)
    return float(np.exp(np.interp(np.log(mass), masses, values)))
