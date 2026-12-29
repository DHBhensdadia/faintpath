"""Measure the light of a point at a known place in an image, and how sure the result is."""

from dataclasses import dataclass, fields
from typing import Self

import numpy as np
from numpy.typing import NDArray

from faintpath.calibration import exact_wavelengths
from faintpath.field import Piece
from faintpath.shapes import REACH, WINDOW, StarShapes

TO_MICROJANSKY = 1e12 * np.radians(1 / 3600) ** 2
"""One MJy/sr on one square arcsecond."""
AB_ZERO = 23.9
"""AB magnitude of 1 µJy."""

GROWTH = {1: 0.00121, 2: 0.00114, 3: 0.00111, 4: 0.00092, 5: 0.00350, 6: 0.00474}
"""How much the variance of a pixel grows with its brightness in MJy/sr, by detector."""
NOISE_FACTOR = {1: 1.04, 2: 1.05, 3: 1.03, 4: 1.07, 5: 1.04, 6: 1.05}
"""How much more faint light scatters than NASA's noise explains."""
SCATTER = {1: 0.015, 2: 0.025, 3: 0.022, 4: 0.011, 5: 0.020, 6: 0.020}
"""How much bright stars scatter in addition, as a share of their light. Measured with pairs of
images of the same star at the same wavelength."""

LEAST_SEEN = 0.6
"""Share of the light that has to fall on usable pixels."""
CERTAIN = 3.0
"""Signal-to-noise ratio above which a light counts as real when its own noise is calculated."""
ROUNDS = 3


@dataclass(frozen=True)
class Light:
    """The measured light at some places, each one an entry in every list.

    Where it cannot be measured, because the middle pixel is bad or too much light is lost, the
    values are NaN.
    """

    brightness: NDArray[np.float64]
    """In µJy."""
    noise: NDArray[np.float64]
    """Uncertainty from the noise alone. It decides whether something is there."""
    error: NDArray[np.float64]
    """Uncertainty of the brightness, with the scatter that also bright stars have."""
    sky: NDArray[np.float64]
    """Light around the point that the model of the glow has missed, in MJy/sr."""
    quality: NDArray[np.float64]
    """Mean square of what is left, in units of the noise. About 1 for a single point."""
    seen: NDArray[np.float64]
    """Share of the light that fell on usable pixels."""
    wavelength: NDArray[np.float64]
    """In µm."""
    band: NDArray[np.float64]
    """Width of the band in µm."""

    def __len__(self) -> int:
        """Return the number of places."""
        return len(self.brightness)

    def __getitem__(self, chosen: NDArray | slice) -> Self:
        """Return some of the places."""
        return type(self)(*(getattr(self, f.name)[chosen] for f in fields(self)))

    @property
    def magnitude(self) -> NDArray[np.float64]:
        """The brightness as an AB magnitude, and NaN where there is no light."""
        return AB_ZERO - 2.5 * np.log10(np.where(self.brightness > 0, self.brightness, np.nan))


def measure(piece: Piece, places: NDArray[np.float64], shapes: StarShapes | None = None) -> Light:
    """Return the light of a single point at each of these places.

    The place is taken as known. The light and a constant sky around it are fitted together to the
    7 x 7 pixels around the place, and each pixel counts by its noise.

    Parameters
    ----------
    piece
        A part of an image, with the glow of the sky.
    places
        Row and column inside the piece, one pair for each point.
    shapes
        The star shapes of this detector, if they are already loaded.
    """
    exposure = piece.exposure
    shapes = shapes or StarShapes.of(exposure)
    places = np.asarray(places, float).reshape(-1, 2)
    middle = np.rint(places).astype(int)
    height, width = exposure.image.shape
    rows = middle[:, 0, None, None] + WINDOW[:, None]
    columns = middle[:, 1, None, None] + WINDOW
    inside = (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
    pixels = np.clip(rows, 0, height - 1), np.clip(columns, 0, width - 1)

    light = piece.clean[pixels].astype(float)
    good = inside & np.isfinite(light)
    light[~good] = 0
    corner = np.array([exposure.row, exposure.column])
    shares = shapes.shares(places + corner)
    seen = np.sum(shares * good, axis=(1, 2)) / shares.sum(axis=(1, 2))
    growth = GROWTH[exposure.detector]
    quiet = without_stars(exposure.variance[pixels] - growth * light, good)

    amount, sky, noise, quality = _fit(light, shares, good / quiet)
    for _ in range(ROUNDS - 1):
        # The noise of a pixel depends on the light we expect there. With the measured light, as
        # in NASA's noise layer, pixels that are too bright by chance would count less. For the
        # same reason, a light that may be only noise must not change its own weights.
        ratio = np.maximum(amount / noise, 0) ** 4
        surely = amount * ratio / (ratio + CERTAIN**4)
        expected = surely[:, None, None] * shares + sky[:, None, None]
        variance = quiet + growth * np.maximum(expected, 0)
        amount, sky, noise, quality = _fit(light, shares, good / variance)

    possible = good[:, REACH, REACH] & (seen >= LEAST_SEEN)
    nearest = tuple(np.clip(middle, 0, [height - 1, width - 1]).T)
    unit = np.where(possible, exposure.pixel_areas()[nearest] * TO_MICROJANSKY, np.nan)
    noise = noise * unit * NOISE_FACTOR[exposure.detector]
    waves = exact_wavelengths(exposure)[nearest].astype(float)
    return Light(
        brightness=amount * unit,
        noise=noise,
        error=np.hypot(noise, SCATTER[exposure.detector] * amount * unit),
        sky=np.where(possible, sky, np.nan),
        quality=np.where(possible, quality, np.nan),
        seen=seen,
        wavelength=waves[:, 0],
        band=waves[:, 1],
    )


def without_stars(variance: NDArray[np.float64], good: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Return the variance without any light from stars, at least half of what is usual nearby."""
    known = np.where(good, variance, np.nan)
    usual = np.ones(len(known))
    some = good.any(axis=(1, 2))
    usual[some] = np.nanmedian(known[some], axis=(1, 2))
    usual = np.maximum(usual, np.finfo(np.float32).tiny)
    return np.where(good, np.maximum(variance, usual[:, None, None] / 2), 1.0)


def _fit(
    light: NDArray[np.float64], shares: NDArray[np.float64], weights: NDArray[np.float64]
) -> tuple[NDArray[np.float64], ...]:
    """Return the light of a point and the sky around it, the noise of the light, and the quality."""

    def total(values: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.sum(weights * values, axis=(1, 2))

    one, point, square = total(np.ones_like(shares)), total(shares), total(shares**2)
    both, sum_of_light = total(shares * light), total(light)
    size = square * one - point**2
    with np.errstate(divide="ignore", invalid="ignore"):  # places without any usable pixel
        amount = (one * both - point * sum_of_light) / size
        sky = (square * sum_of_light - point * both) / size
        noise = np.sqrt(one / size)
    known = np.isfinite(amount) & np.isfinite(sky) & np.isfinite(noise)
    amount, sky = np.where(known, amount, 0), np.where(known, sky, 0)
    noise = np.where(known, noise, np.inf)
    rest = light - amount[:, None, None] * shares - sky[:, None, None]
    free = np.maximum(np.count_nonzero(weights, axis=(1, 2)) - 2, 1)
    return amount, sky, noise, total(rest**2) / free
