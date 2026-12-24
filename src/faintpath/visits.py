"""SPHEREx sees each place for one to three weeks, and returns after half a year."""

from collections.abc import Sequence

import numpy as np
from astropy.time import Time
from numpy.typing import NDArray

NEW_VISIT = 30.0
"""Days without an image after which a new visit begins."""
LONGEST = 40.0
"""Days of a visit close to the poles of the ecliptic, where SPHEREx never leaves."""


def visits(
    times: Sequence[float] | NDArray[np.float64], longest: float = LONGEST
) -> list[NDArray[np.intp]]:
    """Return the numbers of the images of each visit.

    Parameters
    ----------
    times
        When the images were taken, in order (MJD).
    longest
        Longer visits are cut into equal parts that are not longer than this many days.
    """
    times = np.asarray(times, float)
    if not len(times):
        return []
    found = []
    starts = np.flatnonzero(np.diff(times) > NEW_VISIT) + 1
    for visit in np.split(np.arange(len(times)), starts):
        since = times[visit] - times[visit[0]]
        count = max(int(np.ceil(since[-1] / longest)), 1)
        part = np.minimum((since / max(since[-1], 1e-9) * count).astype(int), count - 1)
        found += [visit[part == k] for k in range(count) if np.any(part == k)]
    return found


def days(first: float, last: float) -> str:
    """Return the first and the last day of a visit as text."""
    start, end = Time([first, last], format="mjd").strftime("%Y-%m-%d")
    return f"{start} to {end}"
