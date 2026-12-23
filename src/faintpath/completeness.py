"""The share of objects that a search finds, by brightness.

Synthetic objects are found or missed. Between "all of them" and "none" the share falls along a
smooth curve. The curve is fitted to every single object, without sorting them into groups, as in
the DEEP survey (Bernardinelli et al. 2024, arXiv:2310.03671).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit, logit, ndtr, ndtri

type Found = NDArray[np.bool_]
type Magnitudes = NDArray[np.float64]

USUAL = math.log(0.2)
"""Logarithm of the usual noise and scatter."""


@dataclass(frozen=True)
class Curve:
    """The share of objects found, by magnitude.

    An object is found if its light plus noise exceeds a level. On its way through the images it
    can lose light, for example on bad pixels, so objects of the same brightness differ a little.
    """

    middle: float
    """Magnitude at which the share has fallen to half of its highest value."""
    noise: float
    """Noise, in units of the light of an object at the middle."""
    scatter: float
    """How much objects of the same brightness differ, as a share of their light."""
    highest: float
    """Share of objects that can be found at all."""
    chance: float
    """Share of objects that only seem to be found, because something else is at their place."""

    def share(self, magnitude: ArrayLike) -> NDArray[np.float64]:
        """Return the share that is really found, without chance matches."""
        light = 10 ** (0.4 * (self.middle - np.asarray(magnitude)))
        # Where noise and scatter act together, this function of the light always varies by 1.
        ratio = self.scatter / self.noise
        return self.highest * ndtr((np.arcsinh(ratio * light) - math.asinh(ratio)) / self.scatter)

    def magnitude(self, share: float) -> float:
        """Return the magnitude at which a share is found, or NaN if it is never reached."""
        if not 0 < share < self.highest:
            return float("nan")
        ratio = self.scatter / self.noise
        z = float(ndtri(share / self.highest))
        light = math.sinh(z * self.scatter + math.asinh(ratio)) / ratio
        return self.middle - 2.5 * math.log10(light) if light > 0 else float("nan")


def fit_curve(magnitude: Magnitudes, found: Found, start: Curve | None = None) -> Curve:
    """Fit the curve with the highest likelihood.

    Weak assumptions keep the fit stable where the objects say little: noise and scatter near a
    fifth of the light, within a factor of three, and Jeffreys priors for the two shares, because
    300 of 300 found does not mean 100 % for ever.

    Parameters
    ----------
    magnitude, found
        One entry for every synthetic object.
    start
        A curve that is already close, to save time.
    """
    if found.all() or not found.any():
        raise ValueError("the curve needs objects that are found and objects that are missed")
    if start:
        highest = float(np.clip(start.highest, 0.5, 1 - 1e-3))
        chance = float(np.clip(start.chance, 1e-4, 0.5))
        shares = [logit(highest), logit(chance)]
        starts = [[start.middle, math.log(start.noise), math.log(start.scatter), *shares]]
    else:
        middles = np.quantile(magnitude, [0.3, 0.45, 0.6, 0.75])
        starts = [[middle, USUAL, USUAL, 4.0, -5.0] for middle in middles]
    fits = [_climb(magnitude, found, np.array(s, float)) for s in starts]
    middle, noise, scatter, highest, chance = min(fits, key=lambda fit: fit[0])[1].tolist()
    return Curve(middle, math.exp(noise), math.exp(scatter), expit(highest), expit(chance))


def _climb(
    magnitude: Magnitudes, found: Found, p: NDArray[np.float64]
) -> tuple[float, NDArray[np.float64]]:
    """Improve the parameters with Fisher scoring until nothing changes any more."""
    cost, slope, bend = _cost(magnitude, found, p)
    caution = 1e-3
    for _ in range(200):
        # What is left to gain. A gain of 0.5 is worth one standard deviation.
        if slope @ np.linalg.solve(bend, slope) / 2 < 1e-3:
            break
        step = np.linalg.solve(bend + caution * np.diag(bend.diagonal()), -slope)
        step *= min(1.0, 1.0 / float(np.abs(step).max()))
        new = _cost(magnitude, found, p + step)
        if new[0] < cost:
            p, (cost, slope, bend) = p + step, new
            caution = max(caution / 10, 1e-9)
        elif caution > 1e8:
            break
        else:
            caution = max(caution * 10, 1e-6)
    return cost, p


def _cost(
    magnitude: Magnitudes, found: Found, p: NDArray[np.float64]
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Return the negative logarithm of the likelihood, its slope and its expected curvature."""
    middle, noise, scatter = p[0], math.exp(p[1]), math.exp(p[2])
    highest, chance = expit(p[3]), expit(p[4])
    light = 10 ** (0.4 * (middle - magnitude))
    wide, wide_middle = np.hypot(noise, scatter * light), math.hypot(noise, scatter)
    above = (np.arcsinh(scatter * light / noise) - math.asinh(scatter / noise)) / scatter
    share = highest * ndtr(above)
    seen = np.clip(chance + (1 - chance) * share, 1e-9, 1 - 1e-9)

    bell = (1 - chance) * highest * np.exp(-(above**2) / 2) / math.sqrt(2 * math.pi)
    by_noise = 1 / wide_middle - light / wide
    changes = np.array(
        [
            bell * light / wide * 0.4 * math.log(10),
            bell * by_noise,
            -bell * (by_noise + above),
            (1 - chance) * share * (1 - highest),
            (1 - share) * chance * (1 - chance),
        ]
    )
    cost = -float(np.log(np.where(found, seen, 1 - seen)).sum())
    slope = -changes @ np.where(found, 1 / seen, -1 / (1 - seen))
    bend = (changes / (seen * (1 - seen))) @ changes.T

    away = p[1:3] - USUAL
    cost += float((away**2).sum() / 2 + np.logaddexp(0, [-p[3], p[3], -p[4], p[4]]).sum() / 2)
    slope += [0, *away, highest - 0.5, chance - 0.5]
    bend[np.diag_indices(5)] += [0, 1, 1, highest * (1 - highest), chance * (1 - chance)]
    return cost, slope, bend


def resample[T](
    statistic: Callable[[NDArray[np.intp]], T], count: int, repeats: int, seed: int
) -> list[T]:
    """Repeat a calculation on random selections of the trials, to see how much it varies.

    Objects that were planted together share the same noise, so whole trials are drawn, never
    single objects.
    """
    rng = np.random.default_rng(seed)
    return [statistic(rng.integers(0, count, count)) for _ in range(repeats)]
