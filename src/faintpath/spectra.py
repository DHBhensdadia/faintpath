"""Smooth curves along the wavelength, described by a few numbers.

The curve is a sum of bumps. Its numbers are never free: a spectrum bends little over a short
range of wavelengths, and `stiffness` tells a fit how unlikely a rough one is. So a star that is
seen only a few times still gets a sensible spectrum.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import BSpline

DEGREE = 3
BROAD, BROAD_LENGTH = 0.4, 0.15
"""Typical size of the broad waves in a spectrum as a share of its height, and their length as a
difference in ln(wavelength)."""
FINE, FINE_LENGTH = 0.06, 0.025


class Curves:
    """Curves between two wavelengths."""

    def __init__(self, shortest: float, longest: float, numbers: int) -> None:
        """Prepare curves that are described by some numbers, at least four."""
        self.numbers = numbers
        self.low, self.high = np.log(shortest), np.log(longest)
        inner = np.linspace(self.low, self.high, numbers - DEGREE + 1)
        self._knots = np.concatenate([[self.low] * DEGREE, inner, [self.high] * DEGREE])

    def bumps(self, wavelength: NDArray[np.floating]) -> NDArray[np.float32]:
        """Return how much each number counts at a wavelength, in the last axis."""
        if not wavelength.size:  # a field without a single known star
            return np.zeros((*wavelength.shape, self.numbers), np.float32)
        place = np.clip(np.log(wavelength), self.low, self.high)
        matrix = BSpline.design_matrix(place.ravel(), self._knots, DEGREE).toarray()
        return matrix.reshape(*wavelength.shape, self.numbers).astype(np.float32)

    def stiffness(self, broad: float = BROAD, fine: float = FINE) -> NDArray[np.float64]:
        """Return the inverse covariance of the numbers for spectra with a typical height of 1."""
        middle = np.linspace(self.low, self.high, self.numbers)
        away = middle[:, None] - middle
        covariance = (
            1
            + broad**2 * np.exp(-0.5 * (away / BROAD_LENGTH) ** 2)
            + fine**2 * np.exp(-0.5 * (away / FINE_LENGTH) ** 2)
        )
        return np.linalg.inv(covariance + 1e-6 * np.eye(self.numbers))
