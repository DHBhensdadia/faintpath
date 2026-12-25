"""Tell how often chance alone looks like a moving body.

If the visit is searched with its days in another order, everything that is found is false. A few of
these searches tell how many weak false signals the place has. How much rarer stronger ones
are is a law that was measured once, with thousands of false signals from many places in the sky.
"""

from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Self

import numpy as np
from numpy.typing import NDArray

from faintpath.motion import Viewpoints
from faintpath.orbit_search import OWN, STRONG, Found, Maps, OrbitSearch
from faintpath.reorder import in_other_order
from faintpath.tracks import Visit

WEAK = 5.0
"""False signals are counted from this strength in σ on. There are about ten in every search."""
FALL, BEND, KNEE = 2.8, 1.1, 0.6
"""How the number of false signals N falls above `WEAK`: ln N = -FALL * x - BEND * x² for x σ more,
and from the knee on as a straight line. Measured with 14,000 false signals of 102 real visits."""
ALARM = 0.05
"""What chance shows in fewer searches than this is a candidate."""
LEAST = 0.001
"""The smallest chance that was tested. Below it we only know that it is smaller."""


@dataclass(frozen=True)
class Chance:
    """How often chance gives a signal in one field."""

    weak: float
    """False signals above `WEAK` in a search."""
    tops: tuple[float, ...] = ()
    """The strongest signal of each search."""

    @classmethod
    def of(cls, searches: Iterable[NDArray[np.float64]]) -> Self:
        """Count the false signals of some searches in which no body can be followed."""
        false = list(searches)
        count = sum(np.count_nonzero(signals > WEAK) for signals in false)
        return cls(
            (count + 1) / len(false), tuple(float(signals.max(initial=0)) for signals in false)
        )

    def expected(self, signal: float) -> float:
        """Return how many false signals of at least this strength a search has on average."""
        more = signal - WEAK
        curved = min(more, KNEE)
        slope = FALL + 2 * BEND * KNEE
        return self.weak * float(
            np.exp(-FALL * curved - BEND * curved * abs(curved) - slope * max(more - KNEE, 0))
        )

    def __call__(self, signal: float) -> float:
        """Return the share of searches without any body that show a signal of this strength.

        The law knows usual places. If several of the searches here show such a signal, something in
        this place is unusual, and the searches are right. A single one can be an accident.
        """
        shown = sum(top >= signal for top in self.tops)
        seen = shown / len(self.tops) if shown > 1 else 0.0
        return max(seen, -float(np.expm1(-self.expected(signal))))

    def level(self, share: float = ALARM) -> float:
        """Return the signal that is only reached in this share of the searches."""
        low, high = 0.0, 50.0
        while high - low > 1e-4:
            middle = (low + high) / 2
            low, high = (middle, high) if self(middle) > share else (low, middle)
        return high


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
