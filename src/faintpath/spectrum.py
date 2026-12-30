"""Join all measurements of an object to its spectrum.

Every image measures the light at one wavelength only, at another moment and with its own error. So
a difference between two measurements can be a feature of the spectrum, a change of the object, or a
mistake. They are told apart like this:

- The spectrum of each detector is one smooth curve. How smooth, the measurements decide.
- In each visit the object may be brighter or fainter as a whole.
- Two detectors look through the same telescope at the same moment. A change that both of them see
  is a real change. One that only one of them sees is counted as scatter.

The result has 102 channels like NASA's map of the whole sky, with honest errors. All of them
together can be wrong by a few percent, because no measurement of brightness is more certain than
its standard stars. This is not a part of the errors here.
"""

from dataclasses import dataclass, replace
from functools import cached_property
from itertools import combinations, pairwise
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_triangular

from faintpath.apart import LEFT_OVER, Measurements
from faintpath.catalogues import GAP, LEAST_COVERED, Band, sensitivity
from faintpath.spectra import Curves
from faintpath.visits import visits

CHANNELS = 17
"""In each detector."""
RANGES = (
    (0.753, 1.102),
    (1.113, 1.631),
    (1.656, 2.399),
    (2.439, 3.768),
    (3.833, 4.405),
    (4.435, 4.988),
)
"""Middle of the first and the last channel of each detector in µm. They have equal steps in
ln(wavelength), and agree with the channels of NASA's map within 0.3 %."""
SHARPNESS = np.array([41, 41, 41, 35, 110, 130])
"""Wavelength divided by the range of wavelengths that a pixel sees, for each detector."""
BORDERS = np.sqrt([a[1] * b[0] for a, b in pairwise(RANGES)])

LEAST_SEEN = 0.7
"""Share of the light that has to fall on usable pixels."""
FEWEST = 5
"""Measurements that are needed."""
NUMBERS = 34
"""Numbers that describe the curve of a detector: two for each channel."""
BENDS = 0.03, 0.1, 0.3, 1.0, 3.0
"""How much the curve can bend from one number to the next, as a share of its height. The most
likely one is taken."""
CHANGES = 0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.13, 0.2, 0.3, 0.5
"""Typical change of the object from moment to moment, as a share. All are tried."""
UNEXPLAINED = 0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.3
"""Scatter of single images beyond what is usual, as a share. All are tried."""
LASTING = 0.0, 0.02, 0.05, 0.1, 0.2
"""How long a change lasts, in days. All are tried. 0 means that each moment is different."""
VISIT_CHANGE, WORLD_CHANGE = 0.1, 0.5
"""Typical change from visit to visit that is expected of a star, and of a world."""
MOMENT = 2e-4
"""Days between two images that were not taken together."""
FEWEST_PAIRS = 10
"""Moments with two detectors that are needed to recognise a change."""
CERTAIN = 5.0
"""A measurement that differs by this many σ is left out."""
SURE = 4.5
"""How much more likely a change must be than none, as a logarithm. This is 3 σ."""
VISIT_ERROR = 0.006
"""Error of the brightness of a visit beyond the stated one. With it, 68 % of 198 differences between
visits of 61 stars in our test fields are within 1 σ."""
MOST_CHECKS = 4
"""How often it is checked at most which measurements fit."""
ROUNDING = 1e-6
"""A smaller share of a sum is only a rounding error."""
ROUNDS = 6, 2
"""How often a fit is improved: the first one, and all others, which begin where it ended."""
ROUNDS_TOGETHER = 5
"""How often curves and a difference between images are improved together."""


def shown(measured: Measurements) -> NDArray[np.bool_]:
    """Return which measurements show the object on enough good pixels.

    A star that spills is only right in its middle. There, a part of its light is enough.
    """
    enough = (measured.seen > LEAST_SEEN) | (measured.spilled & (measured.seen > 0))
    return enough & np.isfinite(measured.light)


def centres() -> NDArray[np.float64]:
    """Return the middle of all channels in µm."""
    return np.concatenate([np.geomspace(first, last, CHANNELS) for first, last in RANGES])


def detector_at(wavelength: ArrayLike) -> NDArray[np.intp]:
    """Return the detector that sees a wavelength."""
    return np.searchsorted(BORDERS, wavelength) + 1


@dataclass(frozen=True)
class Visit:
    """One visit of the telescope."""

    first: float
    last: float
    images: int
    brightness: float
    """Compared with the mean of all visits."""
    error: float


@dataclass(frozen=True)
class Change:
    """How much the object changes from moment to moment, seen by two detectors together."""

    pairs: int
    """Moments with two detectors."""
    typical: float
    """Most likely size, as a share of the light (1 σ)."""
    least: float
    most: float
    """The size is between them with 90 % probability."""
    advantage: float
    """How much more likely this change is than none, as a logarithm."""
    faked: float = 0.0
    """Change that the light of neighbours can fake (2 σ)."""

    @property
    def certain(self) -> bool:
        """Return whether the object really changes."""
        return self.advantage > SURE and self.least > self.faked


@dataclass(frozen=True)
class Channels:
    """The spectrum in steps like those of NASA's map of the sky."""

    wavelength: NDArray[np.float64]
    detector: NDArray[np.intp]
    light: NDArray[np.float64]
    """In µJy. NaN where nothing was measured."""
    error: NDArray[np.float64]


class Spectrum:
    """The spectrum of one object."""

    def __init__(self, measured: Measurements, *, world: bool = False) -> None:
        """Join measurements.

        Parameters
        ----------
        measured
            At least `FEWEST` good ones.
        world
            Whether it is a world that goes around the Sun. It turns, and its distance changes.
        """
        good = shown(measured)
        self.measured = measured[good]
        """The good measurements."""
        self.not_seen = int(np.sum(~good))
        """How many others were left out, because the object was not on enough good pixels."""
        if len(self.measured) < FEWEST:
            raise ValueError(f"{len(self.measured)} good measurements are too few for a spectrum")
        self.usual_change = WORLD_CHANGE if world else VISIT_CHANGE
        self._visit = np.empty(len(self.measured), np.intp)
        order = np.argsort(self.measured.mjd)
        for k, part in enumerate(visits(self.measured.mjd[order])):
            self._visit[order[part]] = k
        self._moment = _groups(self.measured.mjd, MOMENT)
        self._detectors = np.unique(self.measured.detector)
        self._curves = {d: self._curve(d) for d in self._detectors.tolist()}
        self._bumps = self._matrix(self.measured.wavelength, self.measured.detector)
        self.used = np.ones(len(self.measured), bool)
        """Whether each good measurement fits to the others."""
        self._fit = _Fit(self, _Guess(BENDS[1], CHANGES[1], 0.0))
        for _ in range(MOST_CHECKS):
            self._improve()
            before, self.used = self.used, np.abs(self._fit.away) < CERTAIN
            if np.array_equal(before, self.used):
                break

    def _curve(self, detector: int) -> Curves:
        own = self.measured.wavelength[self.measured.detector == detector]
        first, last = RANGES[detector - 1]
        return Curves(min(first, own.min()), max(last, own.max()), NUMBERS)

    def _matrix(
        self, wavelength: NDArray[np.float64], detector: NDArray[np.intp]
    ) -> NDArray[np.float64]:
        """Return how much each number of the curves counts at these wavelengths."""
        bumps = np.zeros((len(wavelength), NUMBERS * len(self._detectors)))
        for k, own in enumerate(self._detectors.tolist()):
            here = np.flatnonzero(detector == own)
            columns = slice(k * NUMBERS, (k + 1) * NUMBERS)
            bumps[here, columns] = self._curves[own].bumps(wavelength[here])
        return bumps

    def _improve(self) -> None:
        """Take the most likely value of everything that is guessed, one after the other."""
        for name, values in (
            ("bend", BENDS),
            ("unexplained", UNEXPLAINED),
            ("change", CHANGES),
            ("lasting", LASTING),
            ("change", CHANGES),
            ("unexplained", UNEXPLAINED),
        ):
            guesses = [replace(self._fit.guess, **{name: value}) for value in values]
            fits = [_Fit(self, guess, self._fit) for guess in guesses]
            self._fit = max(fits, key=lambda fit: fit.likelihood)

    def at(
        self, wavelength: NDArray[np.float64], detector: NDArray[np.intp] | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the light in µJy at some wavelengths, and its covariance.

        It is NaN where a detector has seen nothing. Use `covered` to know where the curve is
        supported by measurements.
        """
        detector = detector_at(wavelength) if detector is None else detector
        bumps = self._matrix(wavelength, detector)
        count = bumps.shape[1]
        light = bumps @ self._fit.numbers[:count]
        light[~np.isin(detector, self._detectors)] = np.nan
        return light, bumps @ self._fit.covariance[:count, :count] @ bumps.T

    def covered(
        self, wavelength: NDArray[np.float64], detector: NDArray[np.intp] | None = None
    ) -> NDArray[np.bool_]:
        """Return whether there is a measurement close to each wavelength."""
        detector = detector_at(wavelength) if detector is None else detector
        own = self.measured[self.used]
        away = np.abs(np.log(own.wavelength / wavelength[:, None]))
        away[own.detector != detector[:, None]] = np.inf
        return away.min(axis=1, initial=np.inf) < 1 / SHARPNESS[detector - 1]

    @cached_property
    def channels(self) -> Channels:
        """The spectrum in 102 channels."""
        wavelength, detector = centres(), np.repeat(np.arange(1, 7), CHANNELS)
        light, covariance = self.at(wavelength, detector)
        covered = self.covered(wavelength, detector)
        light, error = (
            np.where(covered, values, np.nan) for values in (light, np.sqrt(np.diag(covariance)))
        )
        return Channels(wavelength, detector, light, error)

    @cached_property
    def expected(self) -> NDArray[np.float64]:
        """The light in µJy that the curve gives for each good measurement."""
        return self._fit.expected

    @cached_property
    def visits(self) -> list[Visit]:
        """The brightness in each visit."""
        start, found = len(self._detectors) * NUMBERS, []
        for k in range(self._visit.max() + 1):
            own = self._visit == k
            days = self.measured.mjd[own]
            error = float(
                np.hypot(np.sqrt(self._fit.covariance[start + k, start + k]), self._left(own))
            )
            factor = 1 + float(self._fit.numbers[start + k])
            found.append(Visit(days.min(), days.max(), len(days), factor, error))
        return found

    def compared(self, chosen: NDArray[np.bool_]) -> tuple[float, float]:
        """Return how much more light there is in some images than in the others, and the error.

        Both are shares of the light. They are NaN if there are not enough images to compare. The
        curve is fitted again together with the difference. Otherwise it would hide a part of it.

        Parameters
        ----------
        chosen
            Whether each good measurement belongs to these images.
        """
        if min(np.sum(self.used & chosen), np.sum(self.used & ~chosen)) < FEWEST:
            return np.nan, np.nan
        return self._fit.more(chosen)

    @property
    def visits_differ(self) -> bool:
        """Whether two of the visits clearly have another brightness."""
        return any(
            abs(one.brightness - other.brightness)
            > CERTAIN * np.sqrt(one.error**2 + other.error**2 + 2 * VISIT_ERROR**2)
            for one, other in combinations(self.visits, 2)
        )

    @cached_property
    def recoloured(self) -> list[tuple[int, Visit]]:
        """The visits in which one detector sees clearly more or less light than usual.

        Each comes with its detector. This is not a change of the whole light, which `visits` shows,
        but one of the colour: other detectors do not see it, or see the opposite. A brightness of
        1.2 means 20 % more light than in the other visits, apart from what all detectors see.
        """
        found = []
        for detector in self._detectors.tolist():
            here = self.measured.detector == detector
            for k, visit in enumerate(self.visits):
                own, others = (here & self.used & (self._visit == k), here & (self._visit != k))
                if min(np.sum(own), np.sum(others & self.used)) < FEWEST:
                    continue
                more, error = self._fit.more(own)
                if not more > -1:
                    continue  # nothing is left of the light
                # The images of a visit are alike, so a part of their scatter is the same in all.
                alike = float(np.median(self.measured.scatter[own]))
                error = float(np.hypot(error, (1 + more) * np.hypot(VISIT_ERROR, alike)))
                # Half of the light is as clear a change as twice the light.
                if abs(np.log1p(more)) * (1 + more) > CERTAIN * error:
                    found.append(
                        (
                            detector,
                            replace(
                                visit,
                                images=int(own.sum()),
                                brightness=1 + more,
                                error=error,
                            ),
                        )
                    )
        return found

    @cached_property
    def change(self) -> Change | None:
        """The change from moment to moment, or None if too few images were taken together."""
        moments = self._moment[self.used]
        detectors = self.measured.detector[self.used]
        pairs = sum(len(np.unique(detectors[moments == k])) > 1 for k in np.unique(moments))
        if pairs < FEWEST_PAIRS:
            return None
        # Scatter that only one detector sees must not count as a change. So for each change, the
        # most likely scatter of this kind is taken.
        likely = np.array(
            [
                max(
                    _Fit(self, _Guess(self._fit.guess.bend, change, own), self._fit).likelihood
                    for own in UNEXPLAINED
                )
                for change in CHANGES
            ]
        )
        fine = np.linspace(0, CHANGES[-1], 1001)
        chance = np.exp(np.interp(fine, CHANGES, likely) - likely.max())
        reached = np.cumsum(chance) / chance.sum()
        least, typical, most = (float(np.interp(p, reached, fine)) for p in (0.05, 0.5, 0.95))
        advantage = float(likely.max() - likely[0])
        return Change(pairs, typical, least, most, advantage, 2 * self._left(self.used))

    def _left(self, own: NDArray[np.bool_]) -> float:
        """Return what neighbours usually leave behind, as a share of the light of the object."""
        usual = max(np.median(self.expected[own]), np.median(self.measured.noise[own]))
        return float(LEFT_OVER * np.median(self.measured.beside[own]) / usual)

    def scatter(self, detector: int) -> tuple[float, float] | None:
        """Return the scatter of the measurements around the curve, and what is usual.

        Both are shares of the light. None if the detector has too few measurements.
        """
        own = self.used & (self.measured.detector == detector) & (self.expected > 0)
        if own.sum() < 2 * FEWEST:
            return None
        away = np.abs(self.measured.light - self.expected)[own]
        height = np.median(self.expected[own])
        free = own.sum() / max(own.sum() - self._fit.freedom(own), 1)
        usual = np.sqrt(np.median(self._fit.usual[own]))
        return float(np.quantile(away, 0.683) * np.sqrt(free) / height), float(usual / height)

    def in_band(self, band: Band) -> tuple[float, float]:
        """Return the light in the band of another telescope in µJy, and its error.

        Both are NaN if the measurements leave a part of the band open.
        """
        wavelength, response = sensitivity(band)
        share = response / wavelength  # a photon of a short wave has more energy
        own = self.measured.wavelength[self.used & np.isin(self.measured.detector, band.detectors)]
        away = np.abs(own - wavelength[:, None]).min(axis=1, initial=np.inf)
        covered = (away < GAP * wavelength) & np.isin(detector_at(wavelength), self._detectors)
        if share[covered].sum() < LEAST_COVERED * share.sum():
            return np.nan, np.nan
        light, covariance = self.at(wavelength[covered])
        weight = share[covered] / share[covered].sum()
        return float(weight @ light), float(np.sqrt(weight @ covariance @ weight))


@dataclass(frozen=True)
class _Guess:
    """What has to be known before curves can be fitted."""

    bend: float
    change: float
    unexplained: float
    lasting: float = 0.0


class _Fit:
    """The most likely curves for a guess."""

    def __init__(self, spectrum: Spectrum, guess: _Guess, before: Self | None = None) -> None:
        self.guess = guess
        measured, used = spectrum.measured, spectrum.used
        light, bumps = measured.light, spectrum._bumps
        visits = np.eye(spectrum._visit.max() + 1)[spectrum._visit]
        count = bumps.shape[1]
        together = spectrum._moment[:, None] == spectrum._moment
        alike = together * 1.0
        if guess.lasting:
            alike = np.exp(-np.abs(measured.mjd[:, None] - measured.mjd) / guess.lasting)
        noise = measured.shared + np.diag(measured.noise**2)
        # Two detectors look through the same telescope. So what a neighbour leaves behind can be
        # the same in both, and must not be taken for a change of the object.
        noise += LEFT_OVER**2 * np.outer(measured.beside, measured.beside) * together
        heights = self._heights(spectrum, np.sqrt(np.diag(noise)))
        limits = self._limits(heights, guess.bend, spectrum.usual_change, visits.shape[1])
        if before is None:
            numbers = np.concatenate([np.repeat(heights, NUMBERS), np.zeros(visits.shape[1])])
        else:
            numbers = before.numbers
        height = np.maximum(bumps @ numbers[:count], 0)
        for _ in range(ROUNDS[before is not None]):
            factor = 1 + visits @ numbers[count:]
            bright = height * factor
            usual = noise + np.diag((measured.scatter * bright) ** 2)
            uncertainty = usual + np.diag((guess.unexplained * bright) ** 2)
            uncertainty += guess.change**2 * np.outer(bright, bright) * alike
            root = np.linalg.cholesky(uncertainty[np.ix_(used, used)])
            matrix = np.concatenate([bumps * factor[:, None], visits * height[:, None]], axis=1)
            # The light is the curve times the factor of the visit. So this is a step of Newton.
            wanted = light + height * (factor - 1)
            both = np.column_stack([matrix, wanted])[used]
            both = solve_triangular(root, both, lower=True, check_finite=False)
            whole = both[:, :-1].T @ both[:, :-1] + limits
            self.covariance = np.linalg.inv(whole)
            numbers = self.covariance @ (both[:, :-1].T @ both[:, -1])
            height = np.maximum(bumps @ numbers[:count], 0)
        self.numbers = numbers
        self._used, self._root = used, root
        self._parts = light, bumps, visits, limits
        self.usual = np.diag(usual)
        """Variance of each measurement without any change."""
        self.expected = (bumps @ numbers[:count]) * (1 + visits @ numbers[count:])
        rest = light - self.expected
        self.away = rest / np.sqrt(np.diag(uncertainty))
        """Difference of each measurement from the curve, in units of its error."""
        self._counts = np.sum(matrix @ self.covariance * matrix, axis=1) / np.diag(uncertainty)
        costs = np.sum(solve_triangular(root, rest[used], lower=True) ** 2)
        costs += numbers @ limits @ numbers
        sizes = [_log_determinant(part) for part in (whole, limits)]
        root_size = 2 * np.sum(np.log(np.diag(root)))
        self.likelihood = float(-0.5 * (costs + root_size + sizes[0] - sizes[1]))

    def more(self, chosen: NDArray[np.bool_]) -> tuple[float, float]:
        """Return how much more light the chosen measurements have than the others.

        It is a share of the light that they would have without the difference, with its error. The
        curves and the brightness of the visits are fitted again together with it.
        """
        light, bumps, visits, limits = self._parts
        count = bumps.shape[1]
        numbers = np.append(self.numbers, 0.0)
        before = np.zeros((len(numbers), len(numbers)))
        before[:-1, :-1] = limits
        for _ in range(ROUNDS_TOGETHER):
            factor = 1 + visits @ numbers[count:-1]
            height = np.maximum(bumps @ numbers[:count], 0)
            each = 1 + numbers[-1] * chosen
            curve = np.concatenate([bumps * factor[:, None], visits * height[:, None]], axis=1)
            matrix = np.column_stack([curve * each[:, None], height * factor * chosen])
            both = np.column_stack([matrix, light - height * factor * each])[self._used]
            both = solve_triangular(self._root, both, lower=True, check_finite=False)
            matrix, rest = both[:, :-1], both[:, -1]
            whole = matrix.T @ matrix + before
            # What the curves and the visits can explain as well does not count.
            hidden = whole[-1, :-1] @ np.linalg.solve(whole[:-1, :-1], whole[:-1, -1])
            strength = whole[-1, -1] - hidden
            if strength <= ROUNDING * whole[-1, -1]:
                return np.nan, np.nan
            numbers = numbers + np.linalg.solve(whole, matrix.T @ rest - before @ numbers)
        return float(numbers[-1]), float(strength**-0.5)

    def freedom(self, chosen: NDArray[np.bool_]) -> float:
        """Return how many of the numbers these measurements determine."""
        return float(self._counts[chosen].sum())

    @staticmethod
    def _heights(spectrum: Spectrum, noise: NDArray[np.float64]) -> list[float]:
        """Return the typical light of the object in each detector."""
        measured, found = spectrum.measured, []
        for detector in spectrum._detectors:
            own = measured.detector == detector
            bright = np.quantile(np.abs(measured.light[own]), 0.75)
            found.append(float(max(bright, np.median(noise[own]))))
        return found

    @staticmethod
    def _limits(
        heights: list[float], bend: float, change: float, visits: int
    ) -> NDArray[np.float64]:
        """Return what is known before: curves bend little, and the mean of all visits is 1."""
        bending = np.diff(np.eye(NUMBERS), 2, axis=0)
        count = NUMBERS * len(heights)
        limits = np.zeros((count + visits, count + visits))
        for k, height in enumerate(heights):
            own = slice(k * NUMBERS, (k + 1) * NUMBERS)
            limits[own, own] = bending.T @ bending / (bend * height) ** 2
            limits[own, own] += np.eye(NUMBERS) / (30 * height) ** 2
        limits[count:, count:] = np.eye(visits) / change**2 + 1e8
        return limits


def _log_determinant(matrix: NDArray[np.float64]) -> float:
    """Return the logarithm of the determinant of a covariance or its inverse."""
    return float(2 * np.sum(np.log(np.diag(np.linalg.cholesky(matrix)))))


def _groups(mjd: NDArray[np.float64], gap: float) -> NDArray[np.intp]:
    """Return a number for each moment. A new one begins after a gap of this many days."""
    order = np.argsort(mjd)
    groups = np.empty(len(mjd), np.intp)
    groups[order] = np.append(0, np.cumsum(np.diff(mjd[order]) > gap))
    return groups
