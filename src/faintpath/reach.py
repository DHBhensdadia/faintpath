"""How far bodies move during a visit, and which of them stay in a field of a certain size.

A distant body moves on the sky mainly because the Earth moves, and a little because it is on an
orbit itself. Both are smaller the farther away it is.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from faintpath.motion import GRAVITY, Orbits, Viewpoints, directions, dynamical_time, earth
from faintpath.square import SquareField

WAYS = 16
"""Directions in which a body can move."""
RANGE = 5.0, 5000.0
"""Distances in AU between which is searched."""
ROUNDS = 25


def farthest_move(ra: float, dec: float, mjd: ArrayLike, distance: float) -> float:
    """Return the longest way to the north, south, east or west during a visit, in arcseconds.

    It is counted from the place in the middle of the visit, for the fastest orbits that are bound
    to the Sun, and for a body that stands still.

    Parameters
    ----------
    ra, dec
        Place in degrees.
    mjd
        Moments of the images, in UTC.
    distance
        From the Earth, in AU.
    """
    moments = dynamical_time(np.asarray(mjd, float))
    middle = (moments.min() + moments.max()) / 2
    centre = Viewpoints(np.array([middle]), earth(middle)[None])
    towards = directions(ra, dec)
    place = centre.place[0] + distance * towards
    east = np.array([-np.sin(np.radians(ra)), np.cos(np.radians(ra)), 0.0])
    north = np.cross(towards, east)
    turn = np.arange(WAYS)[:, None] * 2 * np.pi / WAYS
    speed = np.sqrt(2 * GRAVITY / np.linalg.norm(place))
    speeds = speed * np.vstack([np.cos(turn) * east + np.sin(turn) * north, np.zeros(3)])
    bodies = Orbits(middle, np.tile(place, (len(speeds), 1)), speeds)

    field = SquareField(ra, dec, 0.0)
    away = np.array(field.offsets(*bodies.seen_from(Viewpoints(moments, earth(moments)))))
    return float(np.abs(away - field.offsets(*bodies.seen_from(centre))).max())


def holds_from(ra: float, dec: float, mjd: ArrayLike, room: float) -> float:
    """Return the distance in AU from which every body stays within `room` arcseconds of its place.

    Nearer bodies can move farther during the visit. The other parameters are those of
    `farthest_move`.
    """
    low, high = np.log(RANGE)
    for _ in range(ROUNDS):
        middle = (low + high) / 2
        if farthest_move(ra, dec, mjd, np.exp(middle)) > room:
            low = middle
        else:
            high = middle
    return float(np.exp(high))


def safe_area(field: SquareField, mjd: NDArray[np.float64], distance: float, edge: float) -> float:
    """Return the side of the inner square whose bodies stay in the searched area, in arcseconds.

    Parameters
    ----------
    field
        The field.
    mjd
        Moments of the images, in UTC.
    distance
        Of the bodies, in AU.
    edge
        Border of the field that is not searched, in arcseconds.
    """
    return max(field.size - 2 * edge - 2 * farthest_move(field.ra, field.dec, mjd, distance), 0.0)
