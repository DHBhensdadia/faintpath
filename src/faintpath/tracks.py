"""How distant bodies move across a field during one visit.

Five numbers describe a body beyond 25 AU for some weeks: its place on the sky in the middle of the
visit (north and west, in arcseconds), its own motion (the same per day), and 1 / distance in 1/AU.
The motion is a straight line. The place seen from Earth also swings, because Earth moves, and this
is what tells the distance.

Two orbits are hard to tell apart if their paths stay close to each other. With

    speed = motion + swing per day / distance

the usual distance of two paths depends in the same way on a step in speed or in 1 / distance,
wherever we are. So an even grid in these numbers covers all orbits with equal loss.
"""

import numpy as np
from numpy.typing import NDArray

from faintpath.motion import GRAVITY, LIGHT, Orbits, Viewpoints, directions, earth
from faintpath.square import SquareField

type Table = NDArray[np.float64]

ARCSECONDS = np.degrees(1) * 3600
"""In one radian."""
TRIED = np.linspace(-1, 1, 65)
"""Changes of 1 / distance that are tried for a body that is too fast."""


class Visit:
    """When and from where a field was seen."""

    def __init__(self, field: SquareField, views: Viewpoints, weights: NDArray) -> None:
        """Prepare the paths.

        Parameters
        ----------
        field
            The area of the sky.
        views
            Moments and places of the images.
        weights
            How much each image counts.
        """
        self.field = field
        share = weights / weights.sum()
        self.mjd, self._middle = views.middle(weights)
        """The middle of the visit, TDB. All places of bodies are for this moment."""
        self.days = views.mjd - self.mjd
        """Time of each image, counted from the middle."""
        self._north, self._west = _across(field)
        self._towards = directions(field.ra, field.dec)
        self._swing, self._nearer = self._moved(views.place)
        spread = float(share @ self.days**2)
        self._drift = (share * self.days) @ self._swing / max(spread, 1e-9)
        bend = self._swing - self.days[:, None] * self._drift
        self._long = np.sqrt(spread)
        self._bend = float(np.sqrt(share @ (bend**2).sum(axis=1)))
        ways = self._ways(self._swing, np.ones(len(share)))
        self.metric = np.einsum("m,mai,maj->ij", share, ways, ways)
        """Mean square of the distance of two paths, for small steps in the five numbers."""

    def _moved(self, places: Table) -> tuple[Table, Table]:
        """Return the shift of a body at 1 AU (north, west) and how much nearer it is, seen there."""
        away = places - self._middle
        across = np.stack([away @ self._north, away @ self._west], axis=-1)
        return -across * ARCSECONDS, away @ self._towards

    def _ways(self, by_distance: Table, scale: Table) -> Table:
        """Return how north and west (second to last axis) change with the five numbers (last)."""
        ways = np.zeros((*scale.shape, 2, 5))
        for axis in (0, 1):
            ways[..., axis, axis] = scale
            ways[..., axis, 2 + axis] = scale * self.days
        ways[..., 4] = by_distance
        return ways

    def paths(self, bodies: Table) -> Table:
        """Return north and west of the bodies, with the axes body, image and direction."""
        return self._seen(bodies, self.days, self._swing, self._nearer)

    @staticmethod
    def _seen(bodies: Table, days: Table, swing: Table, nearer: Table) -> Table:
        close = bodies[:, None, 4:]
        straight = bodies[:, None, :2] + bodies[:, None, 2:4] * days[:, None]
        return (straight + close * swing) / (1 - close * nearer[:, None])

    def paths_and_ways(self, bodies: Table) -> tuple[Table, Table]:
        """Return the paths, and how they change with the five numbers (last axis)."""
        paths, close = self.paths(bodies), bodies[:, None, 4:]
        scale = 1 / (1 - close * self._nearer[:, None])
        by_distance = (self._swing + paths * self._nearer[:, None]) * scale
        return paths, self._ways(by_distance, scale[..., 0])

    def of(self, orbits: Orbits) -> Table:
        """Return the five numbers of bodies on known orbits."""
        late = np.linalg.norm(orbits.place - self._middle, axis=1) / LIGHT
        place, speed = (one[:, 0] for one in orbits.at((self.mjd - late)[:, None]))
        close = 1 / ((place - self._middle) @ self._towards)
        across = np.stack([self._north, self._west], axis=-1)
        numbers = [(place - self._middle) @ across, speed @ across]
        return np.column_stack([ARCSECONDS * close[:, None] * np.hstack(numbers), close])

    def real(self, bodies: Table, leaving: Table) -> Orbits:
        """Return the orbits of bodies in space. The reverse of `of`.

        Parameters
        ----------
        bodies
            Their five numbers.
        leaving
            How fast each one moves away from us, in AU per day. During one visit nobody sees it.
        """
        far = 1 / bodies[:, 4:]
        across = np.stack([self._north, self._west]) / ARCSECONDS
        away = far * (self._towards + bodies[:, :2] @ across)
        speed = far * (bodies[:, 2:4] @ across) + leaving[:, None] * self._towards
        # Everything above is for the moment when the light left the body.
        late = np.linalg.norm(away, axis=1, keepdims=True) / LIGHT
        return Orbits(self.mjd, self._middle + away + late * speed, speed)

    def apart(self, bodies: Table, body: Table) -> Table:
        """Return the usual distance of the paths of bodies from the path of another one.

        Every body is first moved to the place where its path fits best, so only motion and
        distance count.
        """
        way = bodies[:, 2:] - body[2:]
        free, mixed, own = self.metric[:2, :2], self.metric[:2, 2:], self.metric[2:, 2:]
        left = own - mixed.T @ np.linalg.solve(free, mixed)
        return np.sqrt(np.maximum(np.einsum("bi,ij,bj->b", way, left, way), 0))

    def from_earth(self, bodies: Table) -> Table:
        """Return north and west of the bodies in the middle of the visit, seen from Earth."""
        swing, nearer = self._moved(earth(self.mjd)[None])
        return self._seen(bodies, np.zeros(1), swing, nearer)[:, 0]

    def fastest(self, close: Table) -> Table:
        """Return the largest own motion of a body that is bound to the Sun, in arcseconds per day.

        Parameters
        ----------
        close
            1 / distance.
        """
        distance = np.linalg.norm(self._middle + self._towards / close[..., None], axis=-1)
        return np.sqrt(2 * GRAVITY / distance) * close * ARCSECONDS

    def orbits(self, step: float, nearest: float, farthest: float) -> Table:
        """Return an even grid of all orbits that are bound to the Sun, in the middle of the field.

        Parameters
        ----------
        step
            Usual distance of neighbouring paths in arcseconds.
        nearest, farthest
            Distances in AU.
        """
        low, high = 1 / farthest, 1 / nearest
        layers = max(1, int(np.ceil((high - low) * self._bend / step)))
        thick, wide = (high - low) / layers, step / max(self._long, 1e-3)
        found = []
        for close in low + (np.arange(layers) + 0.5) * thick:
            # Bodies on the border of the layer can have a higher speed than those in its middle.
            most = float(self.fastest(np.array(close + thick / 2)))
            most += float(np.linalg.norm(self._drift)) * thick / 2
            steps = wide * np.arange(-np.ceil(most / wide) - 1, np.ceil(most / wide) + 2)
            north, west = (one.ravel() for one in np.meshgrid(steps, steps, indexing="ij"))
            nothing = np.zeros_like(north)
            grid = np.column_stack([nothing, nothing, north, west, nothing + close])
            bodies, away = self.possible(grid, low, high)
            found.append(bodies[away <= step * np.sqrt(0.75)])
        return np.concatenate(found)

    def possible(self, bodies: Table, low: float, high: float) -> tuple[Table, Table]:
        """Return the nearest bodies that are bound to the Sun, and how far their paths are away.

        Parameters
        ----------
        bodies
            Places, motions and 1 / distance.
        low, high
            Limits of 1 / distance.
        """
        bodies = bodies.copy()
        away = self._bend * np.abs(bodies[:, 4] - np.clip(bodies[:, 4], low, high))
        bodies[:, 4] = np.clip(bodies[:, 4], low, high)
        fast = np.hypot(*bodies[:, 2:4].T) > self.fastest(bodies[:, 4])
        motion, close = bodies[fast, None, 2:4], bodies[fast, 4:]
        # A bit closer or farther away, the same path belongs to another motion.
        other = np.clip(close + (high - low) * TRIED * np.abs(TRIED), low, high)
        motion = motion - (other - close)[..., None] * self._drift
        speed = np.linalg.norm(motion, axis=-1)
        slower = np.minimum(1, self.fastest(other) / np.maximum(speed, 1e-12))
        steps = np.hypot(self._bend * (other - close), self._long * speed * (1 - slower))
        best = np.arange(len(steps)), np.argmin(steps, axis=1)
        bodies[fast, 2:4] = motion[best] * slower[best][:, None]
        bodies[fast, 4] = other[best]
        away[fast] = np.hypot(away[fast], steps[best])
        return bodies, away


def _across(field: SquareField) -> tuple[Table, Table]:
    """Return the directions to the north and to the west in the middle of a field."""
    ra, dec = np.radians([field.ra, field.dec])
    north = [-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)]
    return np.array(north), np.array([np.sin(ra), -np.cos(ra), 0.0])
