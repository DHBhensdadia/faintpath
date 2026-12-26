"""Tell how often chance alone looks like a moving body.

If the visit is searched with its days in another order, everything that is found is false. Some of
these searches tell how many weak false signals the place has. How much rarer stronger ones are is a
law that was measured once, with thousands of false signals from many places in the sky.

The law has two parts. Without any crowding, the number of false signals above a strength s falls
like exp(-STEEP * s). But a strong signal covers all weaker ones around it. Where there are many, the
weak ones are therefore counted too low, and must not be used without a correction.

In a few places the law is wrong. Around Polaris, 8 to 13 σ are usual, because a star so bright cannot
be subtracted well. There the strongest signals of the searches tell what is usual, and how much it
varies.
"""

from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Self

import numpy as np
from numpy.typing import NDArray

from faintpath.motion import Viewpoints
from faintpath.orbit_search import LOWEST, OWN, STRONG, Found, Maps, OrbitSearch
from faintpath.reorder import in_other_order
from faintpath.tracks import Visit

STEEP = 4.1
"""How fast the number of false signals falls with their strength, per σ. Measured with 1,900 searches
of 102 real visits, from 30 or 80 AU on, in fields of 4 to 10 arcminutes."""
COVERED = 10_000.0
"""The area in which a signal covers weaker ones, in arcsec². From the same searches."""
EACH = 25_000.0
"""The strongest false signals are counted: one for so much area, in arcsec², in each search."""
SEARCHES, MOST_SEARCHES = 10, 40
"""Usual and largest number of searches. Small fields need more, because they have fewer signals."""
ENOUGH = 25
"""False signals that are enough for a good count."""
ALARM = 0.05
"""What chance shows in fewer searches than this is a candidate."""
UNUSUAL = 0.01
"""If the law expects the strongest signal of the searches more seldom than this, it is not used."""
LEAST = 0.001
"""The smallest chance that was tested. Below it we only know that it is smaller."""


@dataclass(frozen=True)
class Chance:
    """How often chance gives a signal in one field."""

    start: float
    """A strength in σ,"""
    count: float
    """and how many false signals a search has above it."""
    covered: float
    """Share of the field in which a signal covers weaker ones."""
    tops: tuple[float, ...] = ()
    """The strongest signal of each search."""

    @classmethod
    def of(cls, searches: Sequence[NDArray[np.float64]], area: float) -> Self:
        """Count the false signals of some searches in which no body can be followed.

        Parameters
        ----------
        searches
            The signals of each search.
        area
            Of the field in arcsec², without its border.
        """
        signals = np.sort(np.concatenate(searches))[::-1]
        used = min(max(1, round(area / EACH * len(searches))), len(signals))
        start = float(signals[used - 1]) if used else LOWEST
        tops = tuple(float(one.max(initial=0)) for one in searches)
        return cls(start, max(used, 1) / len(searches), COVERED / area, tops)

    def expected(self, signal: float) -> float:
        """Return how many false signals of at least this strength a search has on average."""
        free = np.expm1(self.covered * self.count) * np.exp(-STEEP * (signal - self.start))
        return float(np.log1p(free) / self.covered)

    def unusual(self) -> bool:
        """Return whether the searches have a signal that is too strong for the law."""
        return len(self.tops) > 1 and len(self.tops) * self.expected(max(self.tops)) < UNUSUAL

    def __call__(self, signal: float) -> float:
        """Return the share of searches without any body that show a signal of this strength.

        The law knows usual places. If several of the searches here show such a signal, something in
        this place is unusual, and the searches are right. A single one can be an accident.
        """
        shown = sum(top >= signal for top in self.tops)
        seen = shown / len(self.tops) if shown > 1 else 0.0
        expected = self.expected(signal)
        if self.unusual():
            # The highest of many values follows a law of its own (Gumbel): here from mean and width.
            width = max(float(np.std(self.tops, ddof=1)) * np.sqrt(6) / np.pi, 1 / STEEP)
            middle = float(np.mean(self.tops)) - np.euler_gamma * width
            expected = max(expected, float(np.exp((middle - signal) / width)))
        return max(seen, -float(np.expm1(-expected)))

    def level(self, share: float = ALARM) -> float:
        """Return the signal that is only reached in this share of the searches."""
        low, high = 0.0, 50.0
        while high - low > 1e-4:
            middle = (low + high) / 2
            low, high = (middle, high) if self(middle) > share else (low, middle)
        return high


def enough_searches(area: float) -> int:
    """Return how many searches count the false signals of a field well enough."""
    return min(max(SEARCHES, round(ENOUGH * EACH / area)), MOST_SEARCHES)


def false_signals(
    search: OrbitSearch,
    light: Maps,
    weight: Maps,
    views: Viewpoints,
    detectors: NDArray[np.intp],
    found: Found,
    count: int,
) -> Iterator[NDArray[np.float64]]:
    """Search several times with the visit in another order, and return the signals of each search.

    The light of strong candidates is hidden before. It would also shine through on wrong orbits.

    Parameters
    ----------
    search, light, weight, views, detectors
        The search, and what it was used for.
    found
        Its result.
    count
        How many searches.
    """
    strong = found.bodies[found.signal > STRONG]
    paths = Visit(search.field, views, weight.sum(axis=(1, 2))).paths(strong)
    steps = search.step * (np.arange(weight.shape[1]) - weight.shape[1] // 2)
    weight = weight.astype(np.float32)
    for path in paths:
        north, west = np.moveaxis(path, -1, 0)[..., None] - steps
        weight[north[:, :, None] ** 2 + west[:, None] ** 2 < OWN**2] = 0
    light = np.where(weight > 0, light, 0).astype(np.float32)
    alone = replace(search, processes=1)
    jobs = [(alone, light, weight, views, detectors, seed) for seed in range(count)]
    if search.processes == 1:
        yield from map(_false, jobs)
    else:
        with ProcessPoolExecutor(search.processes) as pool:
            yield from pool.map(_false, jobs)


def _false(
    job: tuple[OrbitSearch, Maps, Maps, Viewpoints, NDArray[np.intp], int],
) -> NDArray[np.float64]:
    """Return the signals of a search with the visit in another order."""
    search, light, weight, views, detectors, seed = job
    return search(light, weight, in_other_order(views, seed), detectors).signal
