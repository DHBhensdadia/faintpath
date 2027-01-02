"""Look for a candidate in images that have not found it, and tell what the answer means.

A real body is there again: on one of the orbits that fit, with about the same light. Chance is not.
So every orbit that fits is followed through the other images, and the one with the most light is
taken. Something always has the most light, also where nothing is. Therefore the same orbits are also
moved to other places of the same images. What they find there is what chance gives.

The answer is one number: how many times more often a body would show this light than chance.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from faintpath.motion import Viewpoints
from faintpath.orbit_search import ENOUGH, FEWEST, MOST, OWN, Ground, Maps, limit
from faintpath.possible import SEED, TOGETHER, Possible, bound, followed, measured
from faintpath.square import SquareField
from faintpath.tracks import Visit

type Table = NDArray[np.float64]

ORBITS = 60_000
"""Most orbits that are followed. With 16,000, none of them was close enough to some bodies."""
PLACES = 24
"""Other places of the same images where the orbits are tried."""
BESIDE = 2.7, 6.7
"""How far these places are away, in units of the distance inside which light belongs to a body."""
KEPT, CHILDREN, CLIMBS = 200, 16, 6
"""The best orbits of each step of a climb, how many new ones each of them gets, and the steps."""
SMALLER = 0.55
"""The new orbits are this much closer after each step."""
LOST = 25.0
"""Most signal² that an orbit may lose in the visit of the candidate. It is a little more than for the
orbits at the beginning, so that the search can climb from there."""
NARROWEST = 0.25
"""Smallest width of the law for chance in σ. A few places can be alike by accident."""
CHANGES = 0.2
"""A body is this much brighter or fainter in another visit (1 σ), because it rotates, comes nearer
and is seen in other colours. For 33 known worlds, two visits differ by 0.07 to 0.17 more than their
noise. But a visit in which a world was too faint to be found is not among these 87 pairs."""
MUCH_BRIGHTER = 0.05, 3.0
"""In this share of all cases it is any amount brighter, up to this factor."""
SURE = 1e4
"""No visit and no other telescope counts more often than this. Nobody knows their mistakes better."""
FACTORS = 60
BORDER = 1.5
"""Places this close to the border of the images are not used for it, in units of `Area.own`."""
VERY_BRIGHT = 2 * MOST
"""From this signal in a usual image, the limit for single images makes the signal around a body flat:
it is the same up to 5 arcseconds away."""
SAMPLES = 100
"""Orbits on which the noise of an area is measured."""


@dataclass(frozen=True)
class Area:
    """Images of one area that were not used to find the candidate."""

    name: str
    field: SquareField
    views: Viewpoints
    """Images of one moment count as one."""
    light: Maps
    """Light of a point times its weight, in the unit of the candidate: image, north, west."""
    weight: Maps
    step: float
    """Distance between two places of the raster in arcseconds."""
    own: float = OWN
    """Light this close to a body belongs to it, in arcseconds."""
    noise: float = 1.0
    """Width of the noise along orbits, in units of the stated noise. The search measures it, too."""
    dimmed: float = 1.0
    """All images are used as if they had this many times more noise, see `dimming`."""
    first: NDArray[np.intp] | None = None
    """The number of the first image of each moment. Without it, each image has its own moment."""

    @property
    def counts(self) -> NDArray[np.intp]:
        """How many images each moment has."""
        every = len(self.light)
        return np.diff(np.arange(every) if self.first is None else self.first, append=every)

    @property
    def most(self) -> Table:
        """Most signal of each moment in σ.

        The limit of the search is for single images, and in units of the stated noise.
        """
        return MOST * np.sqrt(self.counts) / self.noise

    def limited(self) -> Maps:
        """Return the light, without what is too much in single images, as in the search."""
        return limit(self.light, self.weight, MOST * self.dimmed)

    def ground(self, *hidden: Table) -> Ground:
        """Return the maps for a search. The light along the `hidden` paths is taken away.

        Their signals are in units of the real noise.
        """
        unit = (self.noise * self.dimmed) ** 2
        light, weight = self.limited() / unit, self.weight / unit
        if self.first is not None:
            light, weight = (np.add.reduceat(one, self.first) for one in (light, weight))
        visit = Visit(self.field, self.views, weight.sum(axis=(1, 2)))
        if hidden:
            side = self.weight.shape[1]
            steps = self.step * (np.arange(side) - side // 2)
            for path in hidden:
                north, west = np.moveaxis(path, -1, 0)[..., None] - steps
                weight[north[:, :, None] ** 2 + west[:, None] ** 2 < self.own**2] = 0
            light = np.where(weight > 0, light, 0)
        return Ground(light, weight, visit, self.step)

    def measured(self, paths: Table) -> Self:
        """Return the same images with the real noise, measured along paths.

        The same paths are laid over all places of the images. Nearly all of these places are empty,
        so what they show is noise. In a crowd it is less than stated, because there the model of
        the fixed sky explains a part of it and is careful with the rest.

        Parameters
        ----------
        paths
            Of some orbits, in arcseconds: orbit, image, and north or west. Only the first ones
            are used.
        """
        ground = replace(self, noise=1.0, dimmed=1.0).ground()
        side = self.weight.shape[1]
        steps = paths[:SAMPLES] / self.step
        steps = steps - np.nanmedian(steps, axis=1, keepdims=True)
        # An image that cannot show the body, or is a whole field away, adds nothing.
        steps = np.clip(np.nan_to_num(steps, nan=side), -side, side)
        widths, edge = [], round(BORDER * self.own / self.step)
        for path in np.rint(steps).astype(int).tolist():
            light, weight = np.zeros((2, side, side), np.float32)
            for k, (north, west) in enumerate(path):
                rows, columns = _overlap(north, side), _overlap(west, side)
                light[rows[0], columns[0]] += ground.light[k][rows[1], columns[1]]
                weight[rows[0], columns[0]] += ground.weight[k][rows[1], columns[1]]
            shown = weight > ground.least
            shown[:edge] = shown[-edge:] = shown[:, :edge] = shown[:, -edge:] = False
            if np.count_nonzero(shown) > FEWEST:
                middle = np.median(np.abs(light[shown]) / np.sqrt(weight[shown]))
                widths.append(1.4826 * float(middle))
        return replace(self, noise=float(np.median(widths)) if widths else 1.0)


def _overlap(shift: int, side: int) -> tuple[slice, slice]:
    """Return the part of a map that is still inside after a shift, and where it was before."""
    return slice(max(-shift, 0), side - max(shift, 0)), slice(max(shift, 0), side + min(shift, 0))


def dimming(area: Area, path: Table) -> float:
    """Return how many times more noise the images of a very bright body need, usually 1.

    No image counts more than 4 σ in a search. A body that is much brighter in each image shows the
    same signal everywhere around it, so its path seems to be uncertain by many arcseconds. Without
    this limit, its path would seem to be exact to a hundredth of an arcsecond, but the places in the
    images and the shapes of stars are not known that well. With more noise, both is right.

    Parameters
    ----------
    area
        The images in which the body was found.
    path
        Its place in each of them, in arcseconds north and west.
    """
    free = 1e4
    _, light, weight, _ = replace(area, dimmed=free).ground().along(path[None])
    shown = weight[0] > 0
    if not shown.any():
        return 1.0
    # Some images may be damaged, or show a body in a colour in which it is dark.
    each = light[0][shown] / np.sqrt((weight[0] * area.counts)[shown])
    usual = free * float(np.percentile(each, 75))
    return usual / MOST if usual > VERY_BRIGHT else 1.0


@dataclass(frozen=True)
class Again:
    """What images show of a candidate that others have found."""

    found: float
    """Most signal on one of the orbits that fit, in σ."""
    expected: Table
    """What a body shows, in σ: one value for each way in which it can be brighter or fainter."""
    elsewhere: Table
    """Most signal of the same orbits at other places of these images, in σ."""
    covered: float
    """How probable it is that the images show the place of the body at all."""
    body: Table
    """The five numbers of the orbit with the most signal, as in `tracks`,"""
    leaving: float
    """and how fast it moves away from us in AU per day."""
    paths: tuple[Table, ...]
    """Where this orbit is in each area, in arcseconds north and west."""
    visits: int = 1
    """Visits that were looked at. Each of them can count as much as `SURE`."""
    areas: tuple[Area, ...] = ()
    """The images, with their real noise."""

    @property
    def usual(self) -> float:
        """What a body usually shows, in σ."""
        return float(np.median(self.expected))

    @property
    def chance(self) -> tuple[float, float]:
        """Middle and width of the law for the most signal of chance (Gumbel), in σ."""
        width = max(float(np.std(self.elsewhere, ddof=1)) * np.sqrt(6) / np.pi, NARROWEST)
        return float(np.mean(self.elsewhere)) - np.euler_gamma * width, width

    @property
    def times(self) -> float:
        """How many times more often a body shows this than chance does.

        If a body is there, the most signal is either its own or that of chance, whichever is higher.
        """
        middle, width = self.chance
        away = (self.found - middle) / width
        body = float(np.mean(norm.cdf(self.found - self.expected)))
        rise = float(np.mean(norm.pdf(self.found - self.expected)))
        # The density of chance, divided by the share of places with less: exp(-away) / width.
        inside = body + rise * width * np.exp(min(away, 50))
        most = SURE**self.visits
        return float(np.clip(1 - self.covered + self.covered * inside, 1 / most, most))


def look(
    own: Ground,
    possible: Possible,
    distances: tuple[float, float],
    areas: Sequence[Area],
    factors: Table,
) -> Again | None:
    """Look for a candidate in other images, in all areas together.

    Parameters
    ----------
    own
        The maps of the visit in which the candidate was found.
    possible
        The orbits that fit it.
    distances
        Nearest and farthest distance of the search in AU.
    areas
        The other images. One orbit has to fit all of them.
    factors
        How much brighter a body can be there than in its own visit. All values are equally probable.

    Returns
    -------
    again
        Nothing if the images do not show any of the places.
    """
    hunt = _Hunt(own, possible, distances, areas)
    if not hunt.covered:
        return None
    areas = hunt.areas
    random = np.random.default_rng(SEED)
    found, body, leaving = hunt.most(
        [area.ground() for area in areas], [np.zeros(2) for _ in areas]
    )
    paths = [
        followed(possible.visit, body[None], np.array([leaving]), area.field, area.views)[0]
        for area in areas
    ]
    empty = [area.ground(path) for area, path in zip(areas, paths, strict=True)]
    elsewhere = [
        hunt.most(empty, [_beside(random, area.own) for area in areas])[0] for _ in range(PLACES)
    ]
    return Again(
        found,
        hunt.expected(factors, random),
        np.array(elsewhere),
        hunt.covered,
        body,
        leaving,
        tuple(paths),
        len({area.name for area in areas}),
        tuple(areas),
    )


def steady(signal: float) -> Table:
    """Return how much brighter a body can be in another visit of SPHEREx, as factors.

    Parameters
    ----------
    signal
        Of the candidate. If it is weak, its light is not known well.
    """
    share = (np.arange(FACTORS) + 0.5) / FACTORS
    brighter, most = MUCH_BRIGHTER
    usual = norm.ppf(np.minimum(share / (1 - brighter), 1 - 1e-3))
    factors = np.maximum(1 + np.hypot(CHANGES, 1 / signal) * usual, 0.1)
    above = share > 1 - brighter
    factors[above] = np.linspace(factors[~above].max(), most, np.count_nonzero(above))
    return factors


def signal_of(light: Table | float, weight: Table, most: Table | float = MOST) -> Table:
    """Return the signal of steady bodies in σ. No image counts more than it does in the search.

    Parameters
    ----------
    light
        Of each body.
    weight
        On the path of each body (row) in each image (column).
    most
        Most signal of an image, one value or one for each of them.
    """
    root = np.sqrt(weight)
    shown = np.minimum(np.reshape(light, (-1, 1)) * root, most)
    return (shown * root).sum(axis=1) / np.sqrt(np.maximum((root**2).sum(axis=1), 1e-30))


def added(area: Area, path: Table, reach: float, images: NDArray[np.bool_] | None = None) -> Table:
    """Return a small picture with all images added along a path, in σ.

    Parameters
    ----------
    area
        The images.
    path
        North and west of the body at each moment, in arcseconds.
    reach
        From the body to the border of the picture, in arcseconds.
    images
        The moments that are used. Without it, all of them.
    """
    border = round(reach / area.step)
    side = area.weight.shape[1]
    light, weight = np.zeros((2, 2 * border + 1, 2 * border + 1))
    own, moment = area.limited(), np.repeat(np.arange(len(path)), area.counts)
    places = np.rint(np.nan_to_num(path, nan=1e6) / area.step).astype(int) + side // 2
    for k, (row, column) in enumerate(places[moment].tolist()):
        if images is not None and not images[moment[k]]:
            continue
        rows, columns = (np.arange(-border, border + 1) + middle for middle in (row, column))
        here = (rows >= 0) & (rows < side), (columns >= 0) & (columns < side)
        if not (here[0].any() and here[1].any()):
            continue
        to, there = np.ix_(*here), np.ix_(rows[here[0]], columns[here[1]])
        light[to] += own[k][there]
        weight[to] += area.weight[k][there]
    root = np.sqrt(weight) * area.noise * area.dimmed
    return np.divide(light, root, out=np.full_like(light, np.nan), where=weight > 0)


class _Hunt:
    """Follows the orbits of one candidate through other images."""

    def __init__(
        self,
        own: Ground,
        possible: Possible,
        distances: tuple[float, float],
        areas: Sequence[Area],
    ) -> None:
        self.own, self.possible = own, possible
        self.limits = 1 / distances[1], 1 / distances[0]
        random = np.random.default_rng(SEED)
        count = min(len(possible), ORBITS)
        some = random.permutation(len(possible))[:count]
        self.bodies, self.leaving = possible.bodies[some], possible.leaving[some]
        self.signal, self.share = possible.signal[some], possible.share[some]
        self.paths = [possible_places(possible, some, area) for area in areas]
        self.areas = [area.measured(path) for area, path in zip(areas, self.paths, strict=True)]
        """With their real noise."""
        grounds = [area.ground() for area in self.areas]
        reached = np.sum(
            [_along(ground, path)[1] for ground, path in zip(grounds, self.paths, strict=True)],
            axis=0,
        )
        shown = reached > 0
        self.least = ENOUGH * float(np.median(reached[shown])) if shown.any() else np.inf
        """An orbit needs this weight to count."""
        self.seen = reached > self.least
        self.covered = float(self.share[self.seen].sum() / self.share.sum())
        both = np.column_stack([self.bodies, self.leaving])
        self.spread = np.cov(both.T)

    def expected(self, factors: Table, random: np.random.Generator) -> Table:
        """Return the signals that a body shows, one for each factor and an orbit that fits."""
        share = np.where(self.seen, self.share, 0)
        orbits = random.choice(len(share), len(factors), p=share / share.sum())
        weights = [
            area.ground().along(path[orbits])[2]
            for area, path in zip(self.areas, self.paths, strict=True)
        ]
        most = np.concatenate([area.most for area in self.areas])
        return signal_of(self.possible.light * factors, np.hstack(weights), most)

    def most(
        self, grounds: Sequence[Ground], shifts: Sequence[Table]
    ) -> tuple[float, Table, float]:
        """Return the most signal in the other images, and the orbit that has it.

        The orbit may not lose its light in the visit of the candidate.

        Parameters
        ----------
        grounds
            The maps of each area.
        shifts
            All orbits are moved by this much in each area, in arcseconds north and west.
        """
        random = np.random.default_rng(SEED)
        bodies, leaving, own = self.bodies, self.leaving, self.signal
        there = self._together(grounds, [p + s for p, s in zip(self.paths, shifts, strict=True)])
        scale = 0.5 * SMALLER
        for _ in range(CLIMBS):
            good = np.argsort(-_both(own, there))[:KEPT]
            bodies, leaving, own, there = bodies[good], leaving[good], own[good], there[good]
            old: Table = np.repeat(np.column_stack([bodies, leaving]), CHILDREN, axis=0)
            new = old + random.multivariate_normal(np.zeros(6), scale**2 * self.spread, len(old))
            fits = np.isin(new[:, 4], bound(self.possible.visit, new[:, :5], self.limits)[:, 4])
            new = new[fits]
            light = measured(self.own, new[:, :5])
            fits = light**2 > self.signal.max() ** 2 - LOST
            new, light = new[fits], light[fits]
            paths = [
                followed(self.possible.visit, new[:, :5], new[:, 5], area.field, area.views) + shift
                for area, shift in zip(self.areas, shifts, strict=True)
            ]
            bodies, leaving = np.vstack([bodies, new[:, :5]]), np.append(leaving, new[:, 5])
            own = np.append(own, light)
            there = np.append(there, self._together(grounds, paths))
            scale *= SMALLER
        best = int(np.argmax(_both(own, there)))
        return float(there[best]), bodies[best], float(leaving[best])

    def _together(self, grounds: Sequence[Ground], paths: Sequence[Table]) -> Table:
        """Return the signal of all areas together."""
        parts = [_along(ground, path) for ground, path in zip(grounds, paths, strict=True)]
        light, weight = (np.sum([part[k] for part in parts], axis=0) for k in (0, 1))
        return np.asarray(light / np.sqrt(np.maximum(weight, self.least)))


def possible_places(possible: Possible, some: NDArray[np.intp], area: Area) -> Table:
    """Return where some of the orbits are in an area."""
    return followed(
        possible.visit, possible.bodies[some], possible.leaving[some], area.field, area.views
    )


def _along(ground: Ground, paths: Table) -> tuple[Table, Table]:
    """Return light times weight, and weight, of all images along paths."""
    light, weight = np.zeros((2, len(paths)))
    for k in range(0, len(paths), TOGETHER):
        own = slice(k, k + TOGETHER)
        with np.errstate(
            divide="ignore", invalid="ignore"
        ):  # there is no signal where no image shows anything
            _, shown, sure, _ = ground.along(np.nan_to_num(paths[own], nan=1e6))
        light[own], weight[own] = shown.sum(axis=1), sure.sum(axis=1)
    return light, weight


def _both(own: Table, there: Table) -> Table:
    """Return how well orbits explain the light of both sets of images, in σ²."""
    return own**2 + np.sign(there) * there**2


def _beside(random: np.random.Generator, own: float) -> Table:
    """Return a random step to another place of the same images, in arcseconds."""
    least, most = (own * size for size in BESIDE)
    while True:
        step = random.uniform(-most, most, 2)
        if np.abs(step).max() > least:
            return step
