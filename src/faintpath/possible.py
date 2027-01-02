"""All orbits that fit a candidate, and where they are at any other time.

The images of one visit tell where a body is and how it moves across the sky. They tell its distance
only roughly, and nothing about how fast it comes nearer or moves away. So half a year later it can be
anywhere in a long strip. Every orbit that fits is followed there: one with the wrong distance alone
would look for the body in the wrong place.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Self

import numpy as np
from numpy.typing import NDArray

from faintpath.engine import Candidate
from faintpath.motion import GRAVITY, Orbits, Viewpoints
from faintpath.orbit_search import PLACES, WIDTH, Ground, inverse_metric
from faintpath.square import SquareField
from faintpath.tracks import ARCSECONDS, Visit

type Table = NDArray[np.float64]

LOOSE = 20.0
"""An orbit fits if it loses at most this much of signal², in σ². Five numbers are free, so the true
orbit loses more in 1 of 800 cases. With 9 it was 1 of 9, and half a year later the body was lost."""
COUNT = 40_000
"""Orbits that are tried in each round."""
ROUNDS = 5
ENOUGH = 50
"""Orbits that tell how the next round has to be spread."""
SEED = 18
TOGETHER = 2000
"""Orbits that are measured at the same time, to save memory."""


@dataclass(frozen=True)
class Possible:
    """Orbits around the Sun that show nearly as much light as the best one."""

    visit: Visit
    """The visit in which the candidate was found."""
    bodies: Table
    """Their five numbers, as in `tracks`."""
    leaving: Table
    """How fast each one moves away from us, in AU per day."""
    signal: Table
    """What each one shows in the visit, in σ."""
    light: float
    """Average light along the best orbit, in the unit of the maps."""

    @classmethod
    def of(
        cls,
        ground: Ground,
        body: Table,
        distances: tuple[float, float],
        count: int = COUNT,
    ) -> Self:
        """Find all orbits that fit a candidate.

        Parameters
        ----------
        ground
            The maps of the visit.
        body
            The orbit with which the search has found it, as five numbers.
        distances
            Nearest and farthest distance of the search in AU.
        count
            How many orbits are tried in each round.
        """
        random = np.random.default_rng(SEED)
        visit, limits = ground.visit, (1 / distances[1], 1 / distances[0])
        top = ground.climb(body[None], limits)
        best = float(ground.measure(top)[0][0])
        paths, ways = visit.paths_and_ways(top)
        width = np.hypot(np.sqrt(2) * WIDTH / max(best, 1), PLACES)
        spread = 4 * width**2 * inverse_metric(ground.along(paths)[2], ways)[0]
        bodies, signal, middle = top, np.array([best]), top[0]
        for _ in range(ROUNDS):
            tried = bound(visit, random.multivariate_normal(middle, spread, count), limits)
            shown = measured(ground, tried)
            bodies, signal = np.vstack([bodies, tried]), np.append(signal, shown)
            fits = signal**2 > signal.max() ** 2 - LOOSE
            bodies, signal = bodies[fits], signal[fits]
            if len(bodies) > ENOUGH:
                middle, spread = bodies.mean(axis=0), 1.5 * np.cov(bodies.T)
        fastest = escape(visit, bodies) * random.uniform(-1, 1, len(bodies))
        light = float(ground.measure(bodies[[np.argmax(signal)]])[1][0])
        return cls(visit, bodies, fastest, signal, light)

    def __len__(self) -> int:
        """Return the number of orbits."""
        return len(self.bodies)

    @cached_property
    def share(self) -> Table:
        """How probable each orbit is. All together are 1."""
        fit = np.exp((self.signal**2 - self.signal.max() ** 2) / 2)
        return fit / fit.sum()

    @property
    def best(self) -> int:
        """The number of the orbit that fits best."""
        return int(np.argmax(self.signal))

    def places(self, field: SquareField, views: Viewpoints) -> Table:
        """Return where the orbits are in a field: orbit, image, and north or west."""
        return followed(self.visit, self.bodies, self.leaving, field, views)


def followed(
    visit: Visit, bodies: Table, leaving: Table, field: SquareField, views: Viewpoints
) -> Table:
    """Return where bodies of one visit are in other images, in arcseconds north and west.

    Parameters
    ----------
    visit, bodies, leaving
        As in `Possible`.
    field
        The places are counted from its middle.
    views
        When and from where the other images were taken.
    """
    parts = [slice(k, k + TOGETHER) for k in range(0, len(bodies), TOGETHER)]
    found = [
        np.stack(field.offsets(*visit.real(bodies[own], leaving[own]).seen_from(views)), axis=-1)
        for own in parts
    ]
    return np.concatenate(found) if found else np.empty((0, len(views.mjd), 2))


def numbers(visit: Visit, candidate: Candidate) -> Table:
    """Return the five numbers of a candidate. Its place is the one seen from the Earth."""
    place = np.array(visit.field.offsets(np.array(candidate.ra), np.array(candidate.dec)))
    east, north = candidate.motion or (0.0, 0.0)
    body = np.array([[*place, north, -east, 1 / candidate.distance]])
    for _ in range(4):
        body[0, :2] += place - visit.from_earth(body)[0]
    return body


def measured(ground: Ground, bodies: Table) -> Table:
    """Return the signals of many bodies."""
    parts = [ground.measure(bodies[k : k + TOGETHER])[0] for k in range(0, len(bodies), TOGETHER)]
    return np.concatenate(parts) if parts else np.empty(0)


def bound(visit: Visit, bodies: Table, limits: tuple[float, float]) -> Table:
    """Return the bodies that the Sun holds and that are between two values of 1 / distance."""
    near = bodies[(bodies[:, 4] > limits[0]) & (bodies[:, 4] < limits[1])]
    return near[np.hypot(*near[:, 2:4].T) < visit.fastest(near[:, 4])]


def escape(visit: Visit, bodies: Table) -> Table:
    """Return how fast each body can move away from us at most and still be held by the Sun."""
    orbits: Orbits = visit.real(bodies, np.zeros(len(bodies)))
    most = 2 * GRAVITY / np.linalg.norm(orbits.place, axis=1)
    across = np.hypot(*bodies[:, 2:4].T) / bodies[:, 4] / ARCSECONDS
    return np.sqrt(np.maximum(most - across**2, 0))
