"""Measure how much light molecules and ices take out of a spectrum.

A molecule absorbs light in bands: ranges of wavelengths where the spectrum has a dip. The depth of
a dip says more than a label like "methane dwarf". It is the share of the light that is missing,
compared with a line from one side of the band to the other. A line in the logarithms of
wavelength and light is right for every star without the molecule, within a few percent.

This is a measurement, not an identification. Other matter can absorb at the same wavelengths.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from faintpath.spectrum import Spectrum

Range = tuple[float, float]


@dataclass(frozen=True)
class Band:
    """A band of a molecule, and the light beside it, in µm."""

    molecule: str
    inside: Range
    left: Range
    right: Range

    @property
    def middle(self) -> float:
        """The middle of the band in µm."""
        return float(np.sqrt(self.inside[0] * self.inside[1]))


GASES = (
    Band("water", (1.12, 1.17), (1.05, 1.09), (1.24, 1.30)),
    Band("water", (1.35, 1.45), (1.24, 1.30), (1.54, 1.62)),
    Band("methane", (1.65, 1.75), (1.54, 1.62), (2.03, 2.12)),
    Band("water", (1.82, 1.95), (1.54, 1.62), (2.03, 2.12)),
    Band("methane", (2.22, 2.36), (2.03, 2.12), (2.90, 3.02)),
    Band("water", (2.60, 2.80), (2.03, 2.12), (2.90, 3.02)),
    Band("methane", (3.22, 3.42), (2.90, 3.02), (3.95, 4.10)),
    Band("carbon dioxide", (4.22, 4.30), (4.02, 4.12), (4.36, 4.40)),
    Band("carbon monoxide", (4.52, 4.70), (4.02, 4.12), (4.90, 4.98)),
)
"""In the air of cool stars, brown dwarfs and planets."""
ICES = (
    Band("water ice", (1.48, 1.58), (1.22, 1.30), (1.73, 1.80)),
    Band("methane ice", (1.65, 1.75), (1.50, 1.58), (1.92, 2.10)),
    Band("water ice", (1.97, 2.08), (1.73, 1.85), (2.20, 2.26)),
    Band("methane ice", (2.27, 2.40), (2.03, 2.14), (2.46, 2.56)),
    Band("water ice", (2.95, 3.15), (2.20, 2.30), (3.70, 3.90)),
    Band("methane ice", (3.20, 3.42), (2.46, 2.56), (3.70, 3.90)),
)
"""On the surface of cold worlds. Their light is sunlight, so the spectrum of the Sun is taken out
before."""

POINTS = 9
"""Wavelengths at which each range is read."""
BRIGHT_ENOUGH = 5.0
"""The light on both sides of a band needs this many σ. Otherwise nothing can be said."""
ONE_DETECTOR = 0.01
"""Error between two detectors, from standard stars of the Hubble telescope."""
CERTAIN, LEAST = 5.0, 0.1
"""A band is there if it has this many σ and this depth. Ordinary stars have dips up to a few
percent at these wavelengths, for other reasons."""
PERHAPS = 3.0
CONTRADICTS = 0.5
"""The bands of an ice get stronger towards longer wavelengths. If a longer one is measured and has
less than this share of the depth, the dip is no ice."""


@dataclass(frozen=True)
class Missing:
    """The light that is missing in a band."""

    band: Band
    depth: float
    """Share of the light. NaN if nothing can be said. Below 0 if there is more light."""
    error: float
    why_not: str = ""
    """Why nothing can be said."""
    against: float = np.nan
    """Wavelength in µm of a stronger band of the same ice that is not there. Then this one belongs to
    something else."""

    @property
    def there(self) -> bool:
        """Whether the band is clearly there."""
        return np.isnan(self.against) and self.depth > max(LEAST, CERTAIN * self.error)

    @property
    def perhaps(self) -> bool:
        """Whether there is a hint of the band."""
        clear = max(LEAST, PERHAPS * self.error)
        return np.isnan(self.against) and not self.there and self.depth > clear

    @property
    def most(self) -> float:
        """The depth is not larger than this, with 95 % probability."""
        return max(self.depth, 0) + 1.645 * self.error


def missing_light(
    spectrum: Spectrum,
    bands: Sequence[Band],
    source: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
) -> list[Missing]:
    """Return how much light is missing in each band.

    Parameters
    ----------
    spectrum
        A measured spectrum.
    bands
        The bands to look at, like `GASES`.
    source
        Returns the light that a world reflects, in any unit, for wavelengths in µm. Without it,
        the object shines by itself.
    """
    return [_missing(spectrum, band, source) for band in bands]


def without_contradictions(ices: Sequence[Missing]) -> list[Missing]:
    """Mark the dips that cannot belong to their ice, because its stronger bands are not there."""
    found = []
    for ice in ices:
        against = [
            other.band.middle
            for other in ices
            if other.band.molecule == ice.band.molecule
            and other.band.middle > ice.band.middle
            and other.most < CONTRADICTS * ice.depth
        ]
        found.append(replace(ice, against=against[-1]) if against else ice)
    return found


def _missing(
    spectrum: Spectrum,
    band: Band,
    source: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
) -> Missing:
    ranges = band.inside, band.left, band.right
    wavelength = np.concatenate([np.geomspace(*part, POINTS) for part in ranges])
    if not spectrum.covered(wavelength).all():
        return Missing(band, np.nan, np.nan, "not measured at all these wavelengths")
    light, covariance = spectrum.at(wavelength)
    scale = 1 if source is None else 1 / source(wavelength)
    mean = np.repeat(np.eye(3), POINTS, axis=1) / POINTS * scale
    inside, *sides = mean @ light
    errors = mean @ covariance @ mean.T
    if any(side < BRIGHT_ENOUGH * np.sqrt(errors[k, k]) for k, side in enumerate(sides, 1)):
        return Missing(band, np.nan, np.nan, "not measured well enough")
    left, middle, right = (
        np.log(first * last) / 2 for first, last in (ranges[k] for k in (1, 0, 2))
    )
    way = (middle - left) / (right - left)
    without = float(np.exp((1 - way) * np.log(sides[0]) + way * np.log(sides[1])))
    share = inside / without
    slopes = np.array([-1 / without, share * (1 - way) / sides[0], share * way / sides[1]])
    error = np.sqrt(slopes @ errors @ slopes + (ONE_DETECTOR * share) ** 2)
    return Missing(band, float(1 - share), float(error))
