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

from faintpath.motion import GRAVITY, Viewpoints, directions, earth
from faintpath.square import SquareField

type Table = NDArray[np.float64]

ARCSECONDS = np.degrees(1) * 3600
"""In one radian."""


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
        self.mjd = float(share @ views.mjd)
        """The middle of the visit, TDB. All places of bodies are for this moment."""
        self.days = views.mjd - self.mjd
        """Time of each image, counted from the middle."""
        self._north, self._west = _across(field)
        self._towards = directions(field.ra, field.dec)
        self._middle = share @ views.place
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
        """Return an even grid of all orbits around the Sun, for a body in the middle of the field.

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
            most = float(self.fastest(np.array(close + thick / 2)))
            count = int(np.ceil(most / wide)) + 1
            speeds = wide * np.arange(-count, count + 1.0)
            north, west = np.meshgrid(speeds, speeds, indexing="ij")
            bound = np.hypot(north, west) <= most + wide / 2
            place = np.zeros((np.count_nonzero(bound), 2))
            found.append(
                np.column_stack([place, north[bound], west[bound], np.full(len(place), close)])
            )
        return np.concatenate(found)


def _across(field: SquareField) -> tuple[Table, Table]:
    """Return the directions to the north and to the west in the middle of a field."""
    ra, dec = np.radians([field.ra, field.dec])
    north = [-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)]
    return np.array(north), np.array([np.sin(ra), -np.cos(ra), 0.0])
