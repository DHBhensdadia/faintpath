"""Find moving bodies in what remains when the fixed sky is subtracted.

1. Images of the same moment are added.
2. All images are added along an even grid of orbits, in whole steps of the raster. This finds the
   places where something may be.
3. From each of these places the search climbs to the exact top: the place, the motion and the
   distance with the most signal, without any grid.
4. What stands still is no candidate. Beside a star or galaxy that is a little brighter than usual,
   the signal must need the motion. The same holds for something that only one detector shows, for
   example a very red star that changes. If it is bright, this is asked once more without a limit for
   single images.
5. A bright body also gives signal on wrong orbits beside it. Only what does not share its light with
   a stronger candidate is kept.
6. The orbit of each candidate is fitted once more, from every orbit nearby, and now each detector
   tells how bright the body is. Signals, and how often chance reaches them, stay those of the search.
"""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import dataclass
from functools import cache
from typing import Self

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter, spline_filter

from faintpath.motion import Viewpoints, moments
from faintpath.square import SquareField
from faintpath.tracks import Visit

type Maps = NDArray[np.floating]
type Table = NDArray[np.float64]

STEP_OF_ORBITS = 4.0
"""Usual distance of neighbouring orbits in arcseconds. A body between them loses at most a third of its
signal in the second step, and nothing after the third one."""
MOST = 4.0
"""Most signal in σ that one image may add at one place. Cosmic rays and streaks go far beyond."""
ENOUGH = 0.3
"""An orbit needs this share of the usual weight to count."""
LITTLE = 0.1
"""The images of one detector need this share of that weight to tell a brightness."""
FIRST_LOOK = 3.5
"""Signal in σ from which a place is studied."""
POSSIBLE = 2.5
"""Signal in σ from which an orbit beside a candidate is studied."""
LOWEST = 4.0
"""Signal in σ of the faintest candidate."""
WORTH = 5.5
"""Signal in σ from which the orbit of a candidate is fitted once more. Chance alone explains less."""
MOVES = 3.0
"""How many σ of the signal must need the motion, beside something that stands still."""
MORE_THAN_ONE = 4.75
"""The same, beside something that shines in one detector only. Each detector sees a place during a
few days of the visit, so an orbit can pass there at the right time, and noise does the rest."""
STILL = 3.5
"""Signal in σ of something that stands still."""
ALIKE = 0.8
"""A bright candidate is compared exactly with something that stands still and has this share of its
signal."""
CHANGES = 0.3
"""The light of a body may change by this share from image to image, because it rotates and has colours.
Few change more: 2001 QG298 reached it, when its brightness changed by 1.14 magnitudes."""
FLICKER = 0.05, 0.1, 0.15, 0.2, CHANGES, 0.45, 0.7, 1.0
"""The same for stars, which may change by any share. These values are tried."""
WIDTH = 2.9
"""Two places see the same noise as if their signal was a bell curve with this width in arcseconds."""
EDGE = 50.0
"""No candidate is reported this close to the border of the field, in arcseconds."""
ROUNDS = 12
"""Steps of a climb."""
BRIGHTER = 4.0
"""A strong candidate is studied with a limit for single images that is this many times higher."""
MORE = 1.1
"""The higher limit is used if it makes the signal of a body grow by this factor."""
OWN = 18.0
"""Light this close to a candidate belongs to it, in arcseconds."""
SAMPLES = 100
"""Orbits on which the noise is measured."""
FEWEST = 100
"""Places that an orbit needs for a measurement of the noise."""
STRONG = 7.0
"""Signal in σ that chance never reaches."""
LONG = 3000
"""Orbits that are worth a process of their own."""
PLACES = 0.2
"""Error of the places inside NASA's images that is the same in many images, in arcseconds."""
TOGETHER = 500
"""Places that climb at the same time, to save memory."""
SAME = 15.4
"""A candidate this close to the place of a body shows this body. 2.5 pixels, in arcseconds."""
BESIDE = 18.0
"""Orbits whose usual distance from a body is smaller can show it, in arcseconds."""
AROUND = 7
"""Places on each side of a body where its search begins."""


class Ground:
    """What remains in all images of a visit, ready to be added along orbits."""

    def __init__(self, light: Maps, weight: Maps, visit: Visit, step: float) -> None:
        """Prepare the maps.

        Parameters
        ----------
        light, weight
            As in `OrbitSearch`.
        visit
            Moments and places of the images.
        step
            Distance between two places of the raster in arcseconds.
        """
        self.light, self.weight = light, weight
        self.detectors: NDArray[np.intp] | None = None
        """Of the images, if a body can have another brightness in each detector. Without them, it
        reflects all colours equally."""
        self.visit, self.step, self.middle = visit, step, weight.shape[1] // 2
        self.least = ENOUGH * float(np.median(weight.sum(axis=0)))
        """An orbit needs this weight to count."""
        self._smooth = np.array([spline_filter(one, 3, output=np.float32) for one in self.light])

    def with_own_light(self, detectors: NDArray[np.intp]) -> Self:
        """Return the same maps for bodies with another brightness in each detector."""
        other = copy(self)
        other.detectors = detectors
        return other

    def look(self, orbits: Table, edge: int) -> tuple[Maps, NDArray[np.intp], list[float]]:
        """Add the images along each orbit in whole steps, for all places at the same time.

        Returns
        -------
        best
            The highest signal of each place, at least `FIRST_LOOK`.
        which
            The number of its orbit, or -1.
        noise
            Width of the signals of all places on some of the orbits. It is not exactly 1, because
            the fixed sky explains a part of the noise.
        """
        images, side, _ = self.light.shape
        shifts = np.rint(self.visit.paths(orbits) / self.step).astype(int)
        best = np.full((side, side), FIRST_LOOK, np.float32)
        which = np.full((side, side), -1)
        inner = np.s_[edge : side - edge, edge : side - edge]
        own, number = best[inner], which[inner]
        noise, every = [], len(orbits) // SAMPLES + 1
        for orbit, path in enumerate(shifts.tolist()):
            light, weight = np.zeros((2, *own.shape), np.float32)
            for k in range(images):
                rows, columns = (_overlap(shift, side, edge) for shift in path[k])
                if rows and columns:
                    to, there = (rows[0], columns[0]), (rows[1], columns[1])
                    light[to] += self.light[k][there]
                    weight[to] += self.weight[k][there]
            np.maximum(weight, self.least, out=weight)
            light /= np.sqrt(weight, out=weight)
            higher = light > own
            own[higher], number[higher] = light[higher], orbit
            if orbit % every == 0:
                # Where a path leaves the field there is little light, and that is not calm sky.
                shown = light[::2, ::2][weight[::2, ::2] > 1.001 * np.sqrt(self.least)]
                if shown.size > FEWEST:
                    noise.append(1.4826 * float(np.median(np.abs(shown))))
        return best, which, noise

    def look_around(self, body: Table, orbits: Table, edge: int) -> Table:
        """Return where a search for one body begins: the highest places near it, with their orbit.

        This finds the same as `look`, if only the orbits and places close to the body count.
        """
        own, places, signal = self._around(body, orbits)
        best = np.max(signal, axis=0, initial=FIRST_LOOK)
        side = self.weight.shape[1]
        inside = [(place >= edge) & (place < side - edge) for place in places]
        best[~(inside[0][:, None] & inside[1])] = FIRST_LOOK
        high = (best > FIRST_LOOK) & (best == maximum_filter(best, 3))
        high[[0, -1]] = high[:, [0, -1]] = False
        row, column = np.nonzero(high)
        starts = own[np.argmax(signal[:, row, column], axis=0)] if len(row) else np.empty((0, 5))
        return self._at(starts, places[0][row], places[1][column])

    def all_around(self, body: Table, orbits: Table) -> Table:
        """Return every orbit that can show a body, each at the place where it has the most signal."""
        own, places, signal = self._around(body, orbits)
        best = signal.reshape(len(own), -1)
        row, column = np.unravel_index(best.argmax(axis=1), signal.shape[1:])
        good = best.max(axis=1, initial=0) > POSSIBLE
        return self._at(own[good], places[0][row[good]], places[1][column[good]])

    def _around(self, body: Table, orbits: Table) -> tuple[Table, NDArray[np.intp], Table]:
        """Return the orbits that can show a body, and their signals at the places close to it.

        The places are rows and columns of the raster. The signals have the axes orbit, row, column.
        """
        own = orbits[self.visit.apart(orbits, body) < BESIDE]
        side = self.weight.shape[1]
        near = np.arange(-AROUND, AROUND + 1)
        places = np.rint(body[:2] / self.step).astype(int)[:, None] + self.middle + near
        shifts = np.rint(self.visit.paths(own) / self.step).astype(int)
        rows, columns = np.moveaxis(places + shifts[..., None], 2, 0)
        shown = ((rows >= 0) & (rows < side))[..., None] & ((columns >= 0) & (columns < side))[
            ..., None, :
        ]
        number = np.clip(rows, 0, side - 1)[..., None] * side
        number = number + np.clip(columns, 0, side - 1)[..., None, :]
        number += (np.arange(len(self.light)) * side**2)[:, None, None]
        light, weight = (
            np.where(shown, one.ravel()[number], 0).sum(axis=1) for one in (self.light, self.weight)
        )
        return own, places, light / np.sqrt(np.maximum(weight, self.least))

    def _at(self, bodies: Table, rows: NDArray[np.intp], columns: NDArray[np.intp]) -> Table:
        """Return bodies at other places of the raster."""
        places = self.step * (np.column_stack([rows, columns]) - self.middle)
        return np.column_stack([places, bodies[:, 2:]])

    def measure(self, bodies: Table) -> tuple[Table, Table]:
        """Return the signal along the exact paths of bodies in σ, and their average light."""
        signal, light, weight, _ = self.along(self.visit.paths(bodies))
        return signal, light.sum(1) / np.maximum(weight.sum(1), self.least)

    def along(self, paths: Table) -> tuple[Table, Table, Table, Table]:
        """Return signal, light, weight, and what each image adds to the slope along paths.

        The slope is the change of the signal per arcsecond, times the root of the whole weight.
        """
        images, side, _ = self.light.shape
        places = paths / self.step + self.middle
        first = np.floor(places).astype(np.intp)
        shown = ((first >= 1) & (first < side - 2)).all(axis=-1)
        first = np.where(shown[..., None], first, 1)
        way = places - first
        near = first[..., None] + np.arange(-1, 3)
        rows, columns = near[..., 0, :, None] * side, near[..., 1, None, :]
        number = (np.arange(images)[:, None, None] * side**2 + rows + columns).astype(np.intp)
        smooth = self._smooth.ravel()[number]
        (down, steep), (right, wide) = (_curve(way[..., axis]) for axis in (0, 1))
        light = np.einsum("bmrc,bmr,bmc->bm", smooth, down, right)
        change = np.stack(
            [
                np.einsum("bmrc,bmr,bmc->bm", smooth, steep, right),
                np.einsum("bmrc,bmr,bmc->bm", smooth, down, wide),
            ],
            axis=-1,
        )
        # Straight lines are enough for the weight.
        around = self.weight.ravel()[number[..., 1:3, 1:3]]
        down, right = (np.stack([1 - way[..., axis], way[..., axis]], axis=-1) for axis in (0, 1))
        weight = np.einsum("bmrc,bmr,bmc->bm", around, down, right)
        growth = np.stack(
            [
                np.einsum("bmc,bmc->bm", around[..., 1, :] - around[..., 0, :], right),
                np.einsum("bmr,bmr->bm", around[..., 1] - around[..., 0], down),
            ],
            axis=-1,
        )
        light, weight = np.where(shown, light, 0), np.where(shown, weight, 0)
        change, growth = (
            np.where(shown[..., None], one, 0) / self.step for one in (change, growth)
        )
        if self.detectors is not None:
            return self._by_detector(self.detectors, light, weight, change, growth)
        whole = np.maximum(weight.sum(1), self.least)
        average = light.sum(1) / whole
        # The same light is less signal where the weight is higher.
        change -= (average * (whole > self.least) / 2)[:, None, None] * growth
        return average * np.sqrt(whole), light, weight, change

    def _by_detector(
        self,
        detectors: NDArray[np.intp],
        light: Table,
        weight: Table,
        change: Table,
        growth: Table,
    ) -> tuple[Table, Table, Table, Table]:
        """Return the numbers of `along` for bodies whose brightness each detector tells alone.

        The images of a detector then count for the orbit by the light that it has seen. The sum of
        the weights stays the same.
        """
        whole = np.maximum(weight.sum(1), self.least)
        square, bright, falls = np.zeros(len(light)), np.zeros_like(light), np.zeros_like(light)
        for detector in np.unique(detectors):
            own = detectors == detector
            total = light[:, own].sum(1).clip(0)
            sure = np.maximum(weight[:, own].sum(1), self.least * LITTLE)
            average = total / sure
            square += total * average
            bright[:, own] = average[:, None]
            falls[:, own] = (average * (sure > self.least * LITTLE) / 2)[:, None]
        change = change - falls[..., None] * growth
        signal = np.sqrt(np.maximum(square, 1e-12))
        bright *= (np.sqrt(whole) / signal)[:, None]
        return signal, light, weight * bright**2, change * bright[..., None]

    def unsure(self, bodies: Table, signal: Table) -> Table:
        """Return the uncertainty of 1 / distance of bodies with a certain signal in σ."""
        paths, ways = self.visit.paths_and_ways(bodies)
        _, _, weight, _ = self.along(paths)
        beside = np.hypot(np.sqrt(2) * WIDTH / signal, PLACES)
        return beside * np.sqrt(inverse_metric(weight, ways)[:, 4, 4])

    def climb(self, bodies: Table, limits: tuple[float, float]) -> Table:
        """Return the bodies near the given ones that have the most signal.

        Parameters
        ----------
        bodies
            Where to begin.
        limits
            Smallest and largest 1 / distance.
        """
        parts = [
            self._climb(bodies[k : k + TOGETHER], limits) for k in range(0, len(bodies), TOGETHER)
        ]
        return np.concatenate(parts) if parts else bodies

    def _climb(self, bodies: Table, limits: tuple[float, float]) -> Table:
        best, top = bodies.copy(), np.full(len(bodies), -np.inf)
        steps, size = np.zeros_like(bodies), np.ones(len(bodies))
        for _ in range(ROUNDS):
            paths, ways = self.visit.paths_and_ways(bodies)
            signal, _, weight, change = self.along(paths)
            higher = signal > top
            best[higher], top[higher] = bodies[higher], signal[higher]
            slope = np.einsum("bma,bmai->bi", change[higher], ways[higher])
            slope /= np.sqrt(np.maximum(weight[higher].sum(1), self.least))[:, None]
            # The inverse metric times the slope goes straight to the top of a bell curve.
            straight = 2 * WIDTH**2 * inverse_metric(weight[higher], ways[higher])
            steps[higher] = np.einsum("bij,bj->bi", straight, slope)
            size = np.where(higher, np.minimum(1, 1.5 * size), 0.4 * size)
            bodies = best + (size / np.maximum(top, 1))[:, None] * steps
            bodies, _ = self.visit.possible(bodies, *limits)
        return best

    def needs_motion(
        self, signal: Table, bodies: Table, detectors: NDArray[np.intp], noise: float
    ) -> NDArray[np.bool_]:
        """Return which signals are not explained by something beside the path that stands still.

        If a fixed source is fitted together with the body, enough signal must be left for the body.
        The source may shine in all detectors or only in one. What is enough counts in σ of the real
        noise along the orbits, which is lower than stated where the model is careful.
        """
        paths = self.visit.paths(bodies)
        _, _, own, _ = self.along(paths)
        needed = self._left(signal, paths, own, np.ones(len(detectors), bool)) >= MOVES * noise
        several = np.unique(detectors)
        for detector in several if len(several) > 1 else []:
            left = self._left(signal, paths, own, detectors == detector)
            needed &= left >= MORE_THAN_ONE * noise
        return needed

    def _left(self, signal: Table, paths: Table, own: Table, images: NDArray[np.bool_]) -> Table:
        """Return the signal of each body that is left beside a source that some images show.

        Without such a source on the path it is infinite.
        """
        light, weight = self.light[images].sum(axis=0), self.weight[images].sum(axis=0)
        least = ENOUGH * float(np.median(weight))
        still = light / np.sqrt(np.maximum(weight, max(least, 1e-30)))
        top = np.argwhere((still == maximum_filter(still, 3)) & (still > STILL))
        left = np.full(len(signal), np.inf)
        for row, column in top.tolist():
            place = self.step * (np.array([row, column]) - self.middle)
            away = np.sum((paths[:, images] - place) ** 2, axis=-1)
            there = self.weight[images, row, column]
            both = np.sum(np.sqrt(own[:, images] * there) * np.exp(-away / (4 * WIDTH**2)), axis=1)
            shared = both / np.sqrt(np.maximum(own.sum(1), self.least) * there.sum())
            shared = np.where(shared > 0.05, np.minimum(shared, 0.999), 0)
            alone = (signal - shared * still[row, column]) / np.sqrt(1 - shared**2)
            left = np.minimum(left, np.where(shared > 0, alone, np.inf))
        return left

    def fixed(self, body: Table) -> Table | None:
        """Return the place of the brightest light that stands still and could be a body's.

        Most of the light of the body has to be close to it, and it needs a similar signal.
        """
        light, weight = self.light.sum(axis=0), self.weight.sum(axis=0)
        still = light / np.sqrt(np.maximum(weight, self.least))
        bright = np.argwhere(still > ALIKE * self.measure(body[None])[0])
        places = self.step * (bright - self.middle)
        path = self.visit.paths(body[None])
        same = shows(self.light, self.step, path, self._staying(places))[0]
        if not same.any():
            return None
        return places[np.argmax(np.where(same, still[tuple(bright.T)], 0))]

    def explained(self, paths: Table, detectors: NDArray[np.intp], changes: float) -> Table:
        """Return how well a body on each path explains its light, see `explained`."""
        _, light, weight, _ = self.along(paths)
        return explained(light, weight, detectors, changes)

    def changes(self, path: Table, detectors: NDArray[np.intp], *, passing: bool) -> float:
        """Return how surely the light along a path changes more than the light of a body, in σ².

        A body that moves far often passes a star or a cosmic ray. With `passing`, the images at one
        place of the path are left out: those that make the light as steady as possible.
        """
        _, light, weight, _ = self.along(path[None])
        shown = np.ones((1, len(path)), bool)
        if passing:
            elsewhere = np.linalg.norm(path[:, None] - path, axis=-1) > 2 * WIDTH
            enough = (elsewhere * weight).sum(axis=1) > weight.sum() / 2
            shown = np.vstack([shown, elsewhere[enough]])
        light, weight = shown * light, shown * weight
        free = explained(light, weight, detectors, FLICKER[-1])
        return float((free - explained(light, weight, detectors, CHANGES)).min())

    def explained_by_star(self, place: Table, detectors: NDArray[np.intp]) -> float:
        """Return how well a star close to a place explains its light, however much it changes."""
        around = np.stack(np.meshgrid(*2 * [np.arange(-2, 3)], indexing="ij"), axis=-1)
        size, best = self.step, -np.inf
        while size > PLACES / 8:
            places = place + size * around.reshape(-1, 2)
            each = self.explained(self._staying(places), detectors, FLICKER[-1])
            place, best, size = places[np.argmax(each)], max(best, float(each.max())), size / 2
        return best

    def _staying(self, places: Table) -> Table:
        """Return the paths of something that stands still."""
        return np.repeat(places[:, None].astype(float), len(self.light), axis=1)

    def apart(self, bodies: Table) -> Table:
        """Return the signal of each body without the light that belongs to stronger ones.

        Parameters
        ----------
        bodies
            Strongest first. Each one takes away the light around its path from all that follow.
        """
        paths = self.visit.paths(bodies)
        _, light, weight, _ = self.along(paths)
        own = np.zeros(len(bodies))
        for k in range(len(bodies)):
            own[k] = light[k].sum() / np.sqrt(max(weight[k].sum(), self.least))
            if own[k] > LOWEST:
                near = np.sum((paths[k + 1 :] - paths[k]) ** 2, axis=-1) < OWN**2
                light[k + 1 :][near] = weight[k + 1 :][near] = 0
        return own


@dataclass(frozen=True)
class Found:
    """All candidates of a search, strongest first."""

    signal: Table
    """In σ of the noise along the orbits of this search."""
    bodies: Table
    """North, west, motion to the north and to the west, and 1 / distance, as in `tracks`."""
    first: Table
    """The same before the orbits were fitted once more. Along these orbits, the images have the
    signals. For something that is no steady body, both can be far apart."""
    close: Table
    """Smallest and largest 1 / distance, with a certainty of 68 %. The smallest one is below 0 if the
    images do not show any swing."""
    light: Table
    """Average light in the images, in their unit."""
    visit: Visit
    orbits: int
    """How many orbits were tried in the first step."""
    noise: float = 1.0
    """Width of the noise along the orbits, in units of the stated noise."""

    def distances(self) -> tuple[Table, Table]:
        """Return the nearest and the farthest distance in AU, with a certainty of 68 %.

        The farthest one is infinite if the images do not show any swing.
        """
        with np.errstate(divide="ignore"):
            return 1 / self.close[:, 1], 1 / np.maximum(self.close[:, 0], 0)


@dataclass(frozen=True)
class OrbitSearch:
    """The search in one field, for bodies between two distances."""

    field: SquareField
    step: float
    """Distance between two places of the raster in arcseconds."""
    nearest: float = 80.0
    """Distance of the bodies in AU."""
    farthest: float = 500.0
    processes: int = 1
    """How many parts of a long search run at the same time."""

    @property
    def area(self) -> float:
        """The part of the field in which bodies are reported, in arcsec²."""
        return max(self.field.size - 2 * EDGE, self.step) ** 2

    def __call__(
        self, light: Maps, weight: Maps, views: Viewpoints, detectors: NDArray[np.intp]
    ) -> Found:
        """Search the maps of one visit.

        Parameters
        ----------
        light, weight
            Light of a point at each place of the raster (rows to the north, columns to the west),
            times its weight, and the weight 1 / variance, for each image.
        views
            When and from where the images were taken.
        detectors
            The number of the detector of each image.
        """
        ground = self._ground(light, weight, views, detectors)
        usual, kinds = ground(MOST)
        orbits = usual.visit.orbits(STEP_OF_ORBITS, self.nearest, self.farthest)
        best, which, noise = self._first_look(usual, orbits)
        rows, columns = np.nonzero((which >= 0) & (best == maximum_filter(best, 3)))
        bodies = orbits[which[rows, columns]]
        bodies[:, 0] = self.step * (rows - usual.middle)
        bodies[:, 1] = self.step * (columns - usual.middle)
        bodies, signal, average = self._to_the_top(ground, usual, bodies)
        order = np.argsort(-signal)
        order = order[signal[order] > LOWEST]
        order = order[usual.needs_motion(signal[order], bodies[order], kinds, noise)]
        signal[order] = usual.apart(bodies[order])
        order = order[signal[order] > LOWEST]
        order = order[self._like_bodies(ground, signal[order], bodies[order], orbits, noise)]
        order = order[np.argsort(-signal[order])]
        signal, bodies = signal[order] / noise, bodies[order]
        unsure = usual.unsure(bodies, signal)
        close = np.stack([bodies[:, 4] - unsure, bodies[:, 4] + unsure], axis=1)
        first = bodies.copy()
        for number in np.flatnonzero(signal > WORTH):
            bodies[number], close[number] = self._fit_again(ground, bodies[number], orbits, noise)
        return Found(signal, bodies, first, close, average[order], usual.visit, len(orbits), noise)

    def _fit_again(
        self,
        ground: Callable[[float], tuple[Ground, NDArray[np.intp]]],
        body: Table,
        orbits: Table,
        noise: float,
    ) -> tuple[Table, tuple[float, float]]:
        """Return the best orbit of a candidate, and the smallest and largest 1 / distance.

        Two things are done better than in the search, which has to look everywhere. It climbs from
        every orbit nearby and not only from the best one, because several can have a top of their own.
        And each detector tells how bright the body is. The search assumes that it reflects all colours
        equally. If it does not, some images hardly show it, and an orbit that is close to it only in
        the others can win.
        """
        maps, detectors = self._whole(ground, body)
        own = maps.with_own_light(detectors)
        tops = self._tops(own, body, orbits)
        signal = own.measure(tops)[0] / noise
        return tops[np.argmax(signal)], likely(signal, tops[:, 4], own.unsure(tops, signal))

    def _whole(
        self, ground: Callable[[float], tuple[Ground, NDArray[np.intp]]], body: Table
    ) -> tuple[Ground, NDArray[np.intp]]:
        """Return the maps with a limit for single images that takes nothing from a body."""
        most = MOST
        while (
            ground(BRIGHTER * most)[0].measure(body[None])[0]
            > MORE * ground(most)[0].measure(body[None])[0]
        ):
            most *= BRIGHTER
        return ground(most)

    def _tops(self, own: Ground, body: Table, orbits: Table) -> Table:
        """Climb from every orbit near a body. Return all tops that show the same light."""
        starts = np.vstack([body, own.all_around(body, orbits)])
        tops = own.climb(starts, (1 / self.farthest, 1 / self.nearest))
        # It has to stay the same light. Another candidate can be close.
        same = shows(own.light, self.step, own.visit.paths(tops), own.visit.paths(body[None]))
        return tops[same[:, 0]] if same.any() else body[None]

    def _like_bodies(
        self,
        ground: Callable[[float], tuple[Ground, NDArray[np.intp]]],
        signal: Table,
        bodies: Table,
        orbits: Table,
        noise: float,
    ) -> NDArray[np.bool_]:
        """Return which signals can be bodies, if they are bright. The others are kept."""
        like = np.ones(len(signal), bool)
        for number in np.flatnonzero(signal > STRONG * noise):
            like[number] = self._like_a_body(ground, bodies[number], orbits, noise)
        return like

    def _like_a_body(
        self,
        ground: Callable[[float], tuple[Ground, NDArray[np.intp]]],
        body: Table,
        orbits: Table,
        noise: float,
    ) -> bool:
        """Return whether the light of a candidate is steady, and needs the motion.

        With the usual limit for single images, a bright star that changes is as bright some pixels
        beside its place as in the middle. Then an orbit that creeps across it loses nothing, and
        `Ground.needs_motion` cannot notice it. So here all light counts, and the star may change by
        any amount. A body may not: beside a very bright star, a few images alone can make a signal.
        """
        place = ground(MOST)[0].fixed(body)
        maps, detectors = self._whole(ground, body)

        def steady(path: Table) -> bool:
            proof = maps.changes(path, detectors, passing=place is None)
            return proof < (MOVES * noise) ** 2

        paths = maps.visit.paths(body[None])
        if place is None and steady(paths[0]):
            return True
        # With the usual limit, a bright body can be found on a wrong orbit. So every orbit nearby has
        # to be tried again.
        tops = self._tops(maps.with_own_light(detectors), body, orbits)
        paths = np.concatenate([paths, maps.visit.paths(tops)])
        fits = maps.explained(paths, detectors, CHANGES)
        path = paths[np.argmax(fits)]
        if place is None or not steady(path):
            return steady(path)
        light = maps.along(path[None])[1][0].clip(0)
        middle = light @ path / max(light.sum(), 1e-30)
        star = max(maps.explained_by_star(start, detectors) for start in (place, middle))
        # `needs_motion` has asked for enough signal. But the places in the images can be wrong, and
        # what this explains is no motion.
        return bool(fits.max() > star * (1 + (2 * PLACES / WIDTH) ** 2 / 2))

    def around(
        self,
        light: Maps,
        weight: Maps,
        views: Viewpoints,
        detectors: NDArray[np.intp],
        bodies: Table,
        noise: float,
    ) -> Table:
        """Return the signal with which the search finds each of some bodies, or 0.

        These are the steps of the whole search, but only for the places and orbits close to each
        body. Stronger candidates nearby are not taken into account.

        Parameters
        ----------
        light, weight, views, detectors
            As for the search.
        bodies
            True places, motions and 1 / distance.
        noise
            As measured by the search in the whole field.
        """
        ground = self._ground(light, weight, views, detectors)
        usual, kinds = ground(MOST)
        orbits = usual.visit.orbits(STEP_OF_ORBITS, self.nearest, self.farthest)
        edge = round(EDGE / self.step)
        starts = [usual.look_around(body, orbits, edge) for body in bodies]
        owner = np.repeat(np.arange(len(bodies)), [len(own) for own in starts])
        starting = np.concatenate([np.empty((0, 5)), *starts])
        tops, signal, _ = self._to_the_top(ground, usual, starting)
        away = np.hypot(*(tops[:, :2] - bodies[owner, :2]).T)
        good = np.flatnonzero((signal > LOWEST) & (away < SAME))
        good = good[usual.needs_motion(signal[good], tops[good], kinds, noise)]
        good = good[self._like_bodies(ground, signal[good], tops[good], orbits, noise)]
        found = np.zeros(len(bodies))
        np.maximum.at(found, owner[good], signal[good] / noise)
        return found

    def _ground(
        self, light: Maps, weight: Maps, views: Viewpoints, detectors: NDArray[np.intp]
    ) -> Callable[[float], tuple[Ground, NDArray[np.intp]]]:
        """Return a function that prepares the maps with a limit for single images.

        It also returns the detectors of the images, after those of one moment were added.
        """

        @cache
        def limited(most: float) -> tuple[Ground, NDArray[np.intp]]:
            shown, whole, moments, kinds = together(
                limit(light, weight, most), weight, views, detectors
            )
            visit = Visit(self.field, moments, whole.sum(axis=(1, 2)))
            return Ground(shown, whole, visit, self.step), kinds

        return limited

    def _to_the_top(
        self,
        ground: Callable[[float], tuple[Ground, NDArray[np.intp]]],
        usual: Ground,
        bodies: Table,
    ) -> tuple[Table, Table, Table]:
        """Climb from each body. Return the bodies at the tops, their signal and average light.

        Parameters
        ----------
        ground
            Prepares the maps with any limit for single images.
        usual
            The maps with the usual one.
        bodies
            Where to begin.
        """
        limits = 1 / self.farthest, 1 / self.nearest
        bodies = usual.climb(bodies, limits)
        signal, average = usual.measure(bodies)
        most, chosen = MOST, np.flatnonzero(signal > STRONG)
        before = signal[chosen]
        while len(chosen):
            # With the usual limit, the signal of a bright body is the same everywhere around it.
            most *= BRIGHTER
            higher, _ = ground(most)
            more = higher.measure(bodies[chosen])[0] > MORE * before
            chosen = chosen[more]
            bodies[chosen] = higher.climb(bodies[chosen], limits)
            before, average[chosen] = higher.measure(bodies[chosen])
        signal, _ = usual.measure(bodies)
        return bodies, signal, average

    def _first_look(self, ground: Ground, orbits: Table) -> tuple[Maps, NDArray[np.intp], float]:
        """Return the best signal of each place, the number of its orbit or -1, and the noise."""
        edge = round(EDGE / self.step)
        processes = min(self.processes, len(orbits) // LONG + 1)
        parts = np.array_split(np.arange(len(orbits)), processes)
        if processes == 1:
            each = [ground.look(orbits, edge)]
        else:
            with ProcessPoolExecutor(processes) as pool:
                each = list(
                    pool.map(ground.look, [orbits[own] for own in parts], [edge] * len(parts))
                )
        best, which, _ = each[0]
        for own, (other, number, _) in zip(parts[1:], each[1:], strict=True):
            higher = other > best
            best[higher], which[higher] = other[higher], own[number[higher]]
        noise = [width for _, _, own in each for width in own]
        return best, which, float(np.median(noise)) if noise else 1.0


def shows(images: Maps, step: float, candidates: Table, planets: Table) -> NDArray[np.bool_]:
    """Return which candidate (row) is which planet (column): most of its light is from there.

    The place in the middle of the visit is not enough. Some images hardly show a planet with a
    strong colour, and then an orbit can win that is close to the planet only in the others.

    Parameters
    ----------
    images
        Light times weight, as for the search.
    step
        Distance between two places of the raster in arcseconds.
    candidates, planets
        Their paths in arcseconds, with the axes body, image and direction.
    """
    side = images.shape[1]
    at = np.rint(candidates / step).astype(int) + side // 2
    inside = ((at >= 0) & (at < side)).all(axis=-1)
    row, column = np.moveaxis(at.clip(0, side - 1), -1, 0)
    light = np.where(inside, images[np.arange(len(images)), row, column], 0)
    near = np.linalg.norm(candidates[:, None] - planets, axis=-1) < SAME
    return np.einsum("ci,cpi->cp", light, near) > light.sum(axis=1).clip(0)[:, None] / 2


def explained(light: Table, weight: Table, detectors: NDArray[np.intp], changes: float) -> Table:
    """Return how well one brightness in each detector explains light along paths, in σ².

    The brightness may differ from image to image, like a bell curve with an unknown width. The images
    tell the width. The result is 2 · log(likelihood) compared with no light at all. For light that
    never changes, it is the square of the signal.

    Parameters
    ----------
    light, weight
        Of each path (row) in each image (column).
    detectors
        The number of the detector of each image.
    changes
        The largest width, as a share of the usual brightness, one of `FLICKER`.
    """
    # Where a place is hidden, a rest of light without weight tells nothing.
    shown = weight > LITTLE * weight.mean(axis=1, keepdims=True)
    light, weight = np.where(shown, light, 0), np.where(shown, weight, 0)
    usual = (light**2 / np.where(shown, weight, 1)).sum(axis=1)
    usual = np.maximum(usual, 1e-30) / np.maximum(weight.sum(axis=1), 1e-30)
    widths = np.array([width for width in FLICKER if width <= changes])
    calm = 1 / (widths**2 * usual[:, None])[:, None]
    fits = np.zeros((len(light), 1 + len(widths)))
    for detector in np.unique(detectors):
        own = detectors == detector
        some, sure = light[:, own, None], weight[:, own, None]
        fits[:, 0] += some.sum(axis=(1, 2)).clip(0) ** 2 / np.maximum(sure.sum(axis=(1, 2)), 1e-30)
        whole = sure + calm
        average = (some / whole).sum(axis=1) / np.maximum((sure / whole).sum(axis=1), 1e-30)
        average = average.clip(0)[:, None]
        square = some**2 + (2 * some - average * sure) * average * calm
        fits[:, 1:] += (square / whole - np.log1p(sure / calm)).sum(axis=1)
    return fits.max(axis=1)


def likely(signal: Table, close: Table, unsure: Table) -> tuple[float, float]:
    """Return the smallest and largest 1 / distance of a body, with a certainty of 68 %.

    Each 1 / distance counts by how well the best orbit there fits, exp(signal² / 2). So several
    tops with nearly the same signal give a wide range, although each of them is narrow.

    Parameters
    ----------
    signal
        Of all tops, in σ.
    close, unsure
        Their 1 / distance, and how much it can be changed until 0.5 is lost in signal² / 2.
    """
    lost = (signal.max() ** 2 - signal**2) / 2
    good = np.flatnonzero((lost < 10) & np.isfinite(unsure) & (unsure > 0))
    best = float(close[np.argmax(signal)])
    if not len(good):
        return -np.inf, np.inf
    lost, middle, width = lost[good], close[good], unsure[good]
    at = np.unique(
        np.append(0, (middle[:, None] + width[:, None] * np.linspace(-4, 4, 81)).clip(0))
    )
    fit = np.exp(-np.min(lost + ((at[:, None] - middle) / width) ** 2 / 2, axis=1))
    parts = np.append(0, np.cumsum(np.diff(at) * (fit[1:] + fit[:-1]) / 2))
    low, high = np.interp([0.16, 0.84], parts / parts[-1], at).tolist()
    if fit[0] > np.exp(-0.5):
        low = -np.inf
    return min(low, best), max(high, best)


def limit(light: Maps, weight: Maps, most: float) -> Maps:
    """Let no image show more than some σ at a place."""
    root = most * np.sqrt(weight)
    return np.clip(light, -root, root)


def together(
    light: Maps, weight: Maps, views: Viewpoints, detectors: NDArray[np.intp]
) -> tuple[Maps, Maps, Viewpoints, NDArray[np.intp]]:
    """Add images of the same detector that were taken at the same moment."""
    order, first = by_moment(views, detectors)
    light, weight = (
        np.add.reduceat(one[order].astype(np.float32), first) for one in (light, weight)
    )
    return light, weight, middle_of(views, order, first), detectors[order][first]


def by_moment(
    views: Viewpoints, detectors: NDArray[np.intp]
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return an order of images in which those of one moment and detector are neighbours.

    The second value is the number of the first image of each moment, in this order.
    """
    moment = moments(views.mjd)
    order = np.lexsort((detectors, moment))
    changes = (np.diff(one[order], prepend=-1) != 0 for one in (moment, detectors))
    return order, np.flatnonzero(np.logical_or(*changes))


def middle_of(views: Viewpoints, order: NDArray[np.intp], first: NDArray[np.intp]) -> Viewpoints:
    """Return the average time and place of the images of each moment, see `by_moment`."""
    counts = np.diff(np.append(first, len(order)))
    mjd = np.add.reduceat(views.mjd[order], first) / counts
    place = np.add.reduceat(views.place[order], first) / counts[:, None]
    return Viewpoints(mjd, place)


def inverse_metric(weight: Table, ways: Table) -> Table:
    """Return the inverse of the metric of each body, only with the images that show it.

    Parameters
    ----------
    weight
        Of each image (last axis) for each body.
    ways
        How the paths change with the five numbers, as in `Visit.paths_and_ways`.
    """
    share = weight / np.maximum(weight.sum(axis=1, keepdims=True), 1e-300)
    metric = np.einsum("bm,bmai,bmaj->bij", share, ways, ways)
    # The five numbers have very different sizes.
    size = np.sqrt(np.maximum(np.einsum("bii->bi", metric), 1e-300))
    both = size[:, :, None] * size[:, None, :]
    return np.linalg.pinv(metric / both, rcond=1e-9, hermitian=True) / both


def _overlap(shift: int, side: int, edge: int) -> tuple[slice, slice] | None:
    """Return where the inner places of a map are after a shift: the places, and where they go."""
    first, end = max(edge, -shift), min(side - edge, side - shift)
    return (
        (slice(first - edge, end - edge), slice(first + shift, end + shift))
        if first < end
        else None
    )


def _curve(way: Table) -> tuple[Table, Table]:
    """Return the weights of four neighbours in a cubic spline, and their slopes.

    Parameters
    ----------
    way
        How far a place is on the way from the second neighbour to the third one.
    """
    back = 1 - way
    value = back**3, 3 * way**3 - 6 * way**2 + 4, 3 * back**3 - 6 * back**2 + 4, way**3
    slope = -(back**2), 3 * way**2 - 4 * way, 4 * back - 3 * back**2, way**2
    return np.stack(value, axis=-1) / 6, np.stack(slope, axis=-1) / 2
