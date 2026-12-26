"""Where Earth, SPHEREx and bodies on orbits are, and in which direction a body is seen.

Places are in AU from the centre of mass of the Solar System, along the ICRS axes. Moments are
MJD in TDB, the even time of the planets, which is 69 seconds ahead of UTC.

Two effects are left out, because the positions in every image are measured from its stars, and
these are shifted in the same way: the motion of the spacecraft (up to 21 arcseconds) and the
bending of light by the Sun (a few thousandths of an arcsecond at the angles SPHEREx looks at).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import erfa
import numpy as np
from astropy.time import Time
from numpy.typing import ArrayLike, NDArray

from faintpath.exposure import Exposure

AU = 149_597_870.7
"""Astronomical unit in km."""
LIGHT = 299_792.458 * 86400 / AU
"""Speed of light in AU per day."""
SUN_GRAVITY = 2.9591220828559e-4
"""Gravitational constant times the mass of the Sun, AU³/day²."""
PLANETS = (1047.3486, 3497.898, 22902.98, 19412.24, 328900.56, 408523.7)
"""Mass of the Sun divided by Jupiter, Saturn, Uranus, Neptune, Earth with Moon, and Venus."""
GRAVITY = SUN_GRAVITY * (1 + sum(1 / mass for mass in PLANETS))
"""The same for the whole Solar System. Far outside, only the sum counts."""

SAME_MOMENT = 10 / 1440
"""Images less than ten minutes apart show a distant body at the same place. In days."""
ROUNDS = 60
"""Most steps to solve an orbit. Orbits of distant bodies need three."""


def dynamical_time(utc: ArrayLike) -> NDArray[np.float64]:
    """Return moments in TDB for moments in UTC, both as MJD."""
    return np.asarray(Time(utc, format="mjd", scale="utc").tdb.mjd)


def civil_time(tdb: ArrayLike) -> NDArray[np.float64]:
    """Return moments in UTC for moments in TDB, both as MJD."""
    return np.asarray(Time(tdb, format="mjd", scale="tdb").utc.mjd)


def earth(mjd: ArrayLike) -> NDArray[np.float64]:
    """Return the place of the centre of the Earth. Seen from the Sun, it is exact to 11 km."""
    return erfa.epv00(2400000.5, mjd)[1]["p"]


def sun(mjd: ArrayLike) -> NDArray[np.float64]:
    """Return the place of the centre of the Sun."""
    from_sun, from_middle = erfa.epv00(2400000.5, mjd)
    return from_middle["p"] - from_sun["p"]


def sky(towards: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return right ascension and declination in degrees. The last axis holds x, y and z."""
    x, y, z = np.moveaxis(towards, -1, 0)
    return np.degrees(np.arctan2(y, x)) % 360, np.degrees(np.arctan2(z, np.hypot(x, y)))


def directions(ra: ArrayLike, dec: ArrayLike) -> NDArray[np.float64]:
    """Return x, y and z of length 1 for places in the sky in degrees. The reverse of `sky`."""
    a, d = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], axis=-1)


@dataclass(frozen=True)
class Viewpoints:
    """When and from where images were taken."""

    mjd: NDArray[np.float64]
    place: NDArray[np.float64]
    """One row for each image."""

    @classmethod
    def of(cls, exposures: Sequence[Exposure]) -> Self:
        """Return the places of SPHEREx in the middle of these exposures."""
        mjd = dynamical_time([exposure.mjd for exposure in exposures])
        spacecraft = np.array([exposure.spacecraft for exposure in exposures])
        return cls(mjd, earth(mjd) + spacecraft / AU)

    def middle(self, weights: NDArray) -> tuple[float, NDArray[np.float64]]:
        """Return the middle of a visit in which the images have different weights: moment and place.

        It can be days away from the plain average, for example beside a very bright star.
        """
        share = weights / weights.sum()
        return float(share @ self.mjd), share @ self.place


@dataclass(frozen=True)
class Orbits:
    """Bodies that move freely around the centre of mass of the Solar System.

    The masses of all planets count as if they were in this centre. For bodies beyond 35 AU the
    direction stays within 0.01 arcseconds of JPL's for 300 days. It is not made for bodies that
    come near a planet.
    """

    mjd: float
    """Moment at which the places and speeds are given."""
    place: NDArray[np.float64]
    """One row for each body."""
    speed: NDArray[np.float64]
    """AU per day."""

    def __len__(self) -> int:
        """Return the number of bodies."""
        return len(self.place)

    def at(self, mjd: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return places and speeds, one row for each body and one column for each moment.

        The moments are the same for all bodies, or a table with a row for each body.
        """
        days = np.broadcast_to(np.asarray(mjd, float) - self.mjd, (len(self), np.shape(mjd)[-1]))
        root = np.sqrt(GRAVITY)
        r0 = np.linalg.norm(self.place, axis=1)[:, None]
        bound = 2 / r0 - np.sum(self.speed**2, axis=1)[:, None] / GRAVITY
        away = np.sum(self.place * self.speed, axis=1)[:, None] / root

        # Kepler's equation in the form that holds for ellipses, parabolas and hyperbolas.
        x = np.clip(root * days / r0, *_limits(bound, root * days))
        for _ in range(ROUNDS):
            c, s = _stumpff(bound * x**2)
            r = x**2 * c + away * x * (1 - bound * x**2 * s) + r0 * (1 - bound * x**2 * c)
            parts = away * x**2 * c, (1 - bound * r0) * x**3 * s, r0 * x, -root * days
            error = sum(parts)
            bend = away * (1 - bound * x**2 * c) + (1 - bound * r0) * x * (1 - bound * x**2 * s)
            # Laguerre's method. Newton's can jump away on narrow orbits.
            square = np.sqrt(np.abs(16 * r**2 - 20 * error * bend))
            step = 5 * error / (r + square)
            x = x - step
            # Done when the step is nothing, or when the error is only rounding.
            rounding = 1e-15 * sum(np.abs(part) for part in parts)
            if np.all((np.abs(step) <= 1e-13 * (1 + np.abs(x))) | (np.abs(error) <= rounding)):
                break
        else:
            raise ValueError("an orbit could not be solved")

        c, s = _stumpff(bound * x**2)
        r = x**2 * c + away * x * (1 - bound * x**2 * s) + r0 * (1 - bound * x**2 * c)
        f, g = 1 - x**2 * c / r0, days - x**3 * s / root
        df, dg = root / (r * r0) * x * (bound * x**2 * s - 1), 1 - x**2 * c / r
        place, speed = self.place[:, None], self.speed[:, None]
        return (
            f[..., None] * place + g[..., None] * speed,
            df[..., None] * place + dg[..., None] * speed,
        )

    def seen_from(self, views: Viewpoints) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return right ascensions and declinations: a row for each body, a column for each image.

        A body is seen where it was when its light left.
        """
        late = np.linalg.norm(self.place[:, None] - views.place, axis=-1) / LIGHT
        place, speed = self.at(views.mjd - late)
        for _ in range(2):  # what is left of the travel time is short enough for a straight line
            true = np.linalg.norm(place - views.place, axis=-1) / LIGHT
            place, late = place - speed * (true - late)[..., None], true
        return sky(place - views.place)


def _limits(
    bound: NDArray[np.float64], time: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the smallest and the largest possible solution of Kepler's equation.

    On an ellipse, a body is never more than two radians away from its average motion. On a
    hyperbola, it passes the Sun as fast as possible when it nearly touches it.
    """
    size = np.sqrt(np.maximum(np.abs(bound), 1e-12))
    average, half = time * bound, 2 / size
    turn = np.abs(time) * size**3
    most = 2 * np.arcsinh(turn / 2 + np.cbrt(3 * turn)) / size
    ellipse, hyperbola = bound > 1e-12, bound < -1e-12
    kinds = [ellipse, hyperbola]
    return (
        np.select(kinds, [average - half, -most], -np.inf),
        np.select(kinds, [average + half, most], np.inf),
    )


def _stumpff(z: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (1 - cos √z) / z and (√z - sin √z) / √z³, also for zero and negative z."""
    small = np.clip(z, -1, 1)
    c, s = np.zeros_like(z), np.zeros_like(z)
    for k in range(9, 0, -1):
        c = (1 - small * c) / ((2 * k - 1) * (2 * k))
        s = (1 - small * s) / ((2 * k) * (2 * k + 1))
    large = np.abs(z) > 1
    if large.any():
        w = np.sqrt(np.abs(z[large]))
        ellipse = z[large] > 0
        wide = np.where(ellipse, 0, w)
        c[large] = np.where(ellipse, 1 - np.cos(w), np.cosh(wide) - 1) / w**2
        s[large] = np.where(ellipse, w - np.sin(w), np.sinh(wide) - wide) / w**3
    return c, s


def moments(mjd: NDArray[np.float64]) -> NDArray[np.intp]:
    """Return the number of the moment of each image, counted from 0. Times must not be sorted."""
    order = np.argsort(mjd, kind="stable")
    number = np.empty(len(mjd), np.intp)
    number[order] = np.cumsum(np.diff(mjd[order], prepend=mjd.min()) > SAME_MOMENT)
    return number
