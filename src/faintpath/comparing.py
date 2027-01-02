"""Compare two visits: what got brighter or fainter, what is new, and what moved.

A difference is only worth something if one knows how much of it is chance. There are three
sources of error: the noise of the pixels, errors of the star shapes, which grow with the light of
the star, and small errors that belong together in all images of a visit. The last two are measured
in the difference itself, where nothing should change: beside the stars, and in the middle of
steady ones.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import pairwise
from typing import Self

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates, maximum_filter
from scipy.spatial import KDTree

from faintpath.painting import Painter, Painting, Points
from faintpath.stack import STEP

NORMAL = 0.683
"""Share of all values that are within 1 σ."""
MOST, MOST_SIGMA = 0.9, 1.645
"""Share of all values that are within this many σ."""
STEADY = 100.0
"""Stars with this many σ show how much of their light the difference gets wrong."""
FEWEST_STARS = 8
"""Stars that are needed to measure it."""
NEIGHBOURS = 4.0
"""The light of a star has an error of a share of its own light, and of this many times that share
of the light of its neighbours. From 9,900 pairs of visits in two fields. For a point that is not
known, all stars are neighbours."""
NEAREST = 30
"""The scatter of this many stars around a star shows how well light can be measured there."""
AROUND = 20
"""Steps of the raster, about 1 arcminute, over which the scatter of a difference is measured."""
PARTNER = 0.5
"""The place that a moving thing has left has at least this share of its signal."""
USUAL_ERROR = 0.01
"""The share if there are fewer, from 370 stars in three fields."""
LEAST_ERROR, MOST_ERROR = 0.005, 0.05
"""Limits of this share. If more is measured, the stars really change."""
EMPTY = 1.0
"""A place is beside the stars if they add less light than this many σ."""
FEWEST_IMAGES = 6
"""Images that a visit needs. With fewer, some places were only seen in one or two colours."""
COMMON = 0.5
"""Share of the field that both visits must show."""
TOO_NOISY = 2.0
"""If the difference beside the stars is this many times larger than the noise, something is wrong."""
CERTAIN = 5.0
"""Changes with this many σ are listed."""
ALSO = 3.0
"""A change is also seen in another detector if it has this many σ there."""
APART = 3
"""Steps of the raster around the strongest place of a change that belong to it."""
SAME = 8.0
"""Arcseconds between two places that may be the same. Points in the pictures are this wide."""
EDGE = 12.0
"""Arcseconds along the edge of the field where nothing is listed. Light from outside is not fully
known there."""
FARTHEST = 60.0
"""Arcseconds that something can have moved, if it disappeared in one place and appeared in another."""
ALIKE = 2.0
"""The light at both places may differ by this factor."""
MOVED = 1.0
"""Known stars that moved by this many arcseconds are listed ..."""
VISIBLE = 10.0
"""... if they have this many σ."""


@dataclass(frozen=True)
class Difference:
    """A later visit minus an earlier one, in one detector."""

    detector: int
    light: NDArray[np.float64]
    """In MJy/sr. NaN where one of them was not measured."""
    noise: NDArray[np.float64]
    """With all three sources of error."""
    more_noise: float
    """How many times larger the scatter beside the stars is than the noise of the pixels."""
    star_error: float
    """Error of the light of a steady star, as a share."""
    steady: NDArray[np.float64]
    """Change of the middle of each steady star, as a share."""

    @property
    def signal(self) -> NDArray[np.float64]:
        """The difference in σ."""
        return self.light / self.noise


def difference(earlier: Painting, later: Painting) -> Difference:
    """Subtract the picture of an earlier visit from that of a later one."""
    both = earlier.measured & later.measured
    light = np.where(both, later.light - earlier.light, np.nan)
    noise = np.where(both, np.hypot(earlier.noise, later.noise), np.nan)
    stars = np.maximum(earlier.stars, later.stars)
    empty = both & (stars < EMPTY * noise)
    more = _scatter(light[empty] / noise[empty])
    middles = both & (stars > STEADY * noise) & (stars == maximum_filter(stars, 2 * APART + 1))
    steady = light[middles] / stars[middles]
    share = USUAL_ERROR
    if len(steady) >= FEWEST_STARS:
        share = float(np.clip(np.quantile(np.abs(steady), NORMAL), LEAST_ERROR, MOST_ERROR))
    noise = np.hypot(noise, share * stars)
    noise *= _surroundings(light / noise)
    return Difference(earlier.detector, light, noise, more, share, steady)


def _surroundings(signal: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return for each place how many times larger than its noise the scatter around it is.

    The halo of a bright star and its spikes disturb many places. A thing that moved a little is
    bright in two places, and these must not count as noise.
    """
    edges = np.linspace(0, len(signal), max(len(signal) // AROUND, 1) + 1).astype(int)
    pieces = [slice(a, b) for a, b in pairwise(edges)]
    blocks = np.array(
        [
            [_scatter(_without_strongest(signal[rows, columns])) for columns in pieces]
            for rows in pieces
        ]
    )
    middles = (edges[1:] + edges[:-1] - 1) / 2
    at = np.interp(np.arange(len(signal)), middles, np.arange(len(middles)))
    rows, columns = np.meshgrid(at, at, indexing="ij")
    return map_coordinates(blocks, [rows, columns], order=1)


def _without_strongest(signal: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the values of a block without its strongest place and what is around it.

    If something moved, its old place has the other sign. This place is left out as well.
    """
    left = np.isfinite(signal)
    signal = np.where(left, signal, 0)
    first = 0.0
    for _ in range(2):
        row, column = np.unravel_index(np.argmax(np.abs(signal) * left), signal.shape)
        here = float(signal[row, column])
        if first and here / first > -PARTNER:
            break
        first = here
        left[tuple(slice(max(int(k) - APART, 0), int(k) + APART + 1) for k in (row, column))] = (
            False
        )
    return signal[left]


def _scatter(signal: NDArray[np.float64]) -> float:
    """Return how many times larger than its stated noise a signal is, at least 1.

    In the halo of a bright star most places are quiet and some are far off. So two shares of all
    values are asked, and the worse answer counts.
    """
    if not len(signal):
        return 1.0
    usual, large = np.quantile(np.abs(signal), [NORMAL, MOST])
    return max(1.0, float(usual), float(large) / MOST_SIGMA)


def why_not(earlier: Painting, later: Painting) -> str | None:
    """Return the reason if two visits cannot be compared."""
    for picture, name in ((earlier, "earlier"), (later, "later")):
        if len(picture.images) < FEWEST_IMAGES:
            count = len(picture.images)
            images = "1 image" if count == 1 else f"{count} images"
            return (
                f"the {name} visit has only {images}, and {FEWEST_IMAGES} are needed to know the "
                f"colours of what they show"
            )
    common = float(np.mean(earlier.measured & later.measured))
    if common < COMMON:
        return f"both visits show only {100 * common:.0f} % of the field"
    more = difference(earlier, later).more_noise
    if more > TOO_NOISY:
        return (
            f"the difference is {more:.1f} times larger than the noise everywhere, so an image, "
            f"the glow of the sky or the halo of a very bright star is not understood"
        )
    return None


@dataclass(frozen=True)
class Look:
    """What one detector shows of a change."""

    detector: int
    before: float
    """Light in µJy in the earlier visit, beyond the fixed sky for something that is not known."""
    after: float
    noise: float
    """Uncertainty of the difference in µJy."""

    @property
    def signal(self) -> float:
        """The change in σ."""
        return (self.after - self.before) / self.noise


@dataclass(frozen=True)
class Change:
    """Something that is not the same in both visits."""

    kind: str
    """`star` for a known one that got brighter or fainter, `motion` for a known one that moved,
    `new`, `gone`, or `moved` for something new that may be what disappeared nearby."""
    north: float
    west: float
    """Place in the later visit, or in the earlier one if it is gone. In arcseconds."""
    looks: tuple[Look, ...]
    """From all detectors that measured this place, the clearest one first. The middle of a very
    bright star is missing in the images, so there may be none."""
    stars: tuple[int, ...] = ()
    """Numbers of the known stars in the list of stars, the brightest one first. Several if they are
    too close together to be told apart."""
    distance: float = 0.0
    """How far it moved, in arcseconds."""
    detectors: int = 1
    """How many detectors have pictures of both visits."""

    @property
    def signal(self) -> float:
        """The change in σ in the detector that shows it best."""
        return abs(self.looks[0].signal) if self.looks else 0.0

    @property
    def confirmed(self) -> bool:
        """Whether a second detector shows the same and none the opposite.

        The middle of a bright star may be missing in all detectors but one, and nothing speaks
        against that one. But for something unknown, this only happens beside a bright star, where
        most errors are.
        """
        if self.kind == "motion":
            return True
        first, *others = self.looks
        if not others:
            return self.kind == "star" or self.detectors == 1
        same = [look.signal * np.sign(first.signal) for look in others]
        return max(same) >= ALSO and min(same) > -ALSO


@dataclass(frozen=True)
class Comparison:
    """Two visits in one detector: the pictures, their difference, and the light of points."""

    painter: Painter
    earlier: Painting
    later: Painting
    difference: Difference
    before: Points
    after: Points

    @classmethod
    def of(cls, painter: Painter, earlier: Painting, later: Painting) -> Self:
        """Compare two pictures of the same detector."""
        before, after = (painter.points(picture.images) for picture in (earlier, later))
        less_sure = (
            replace(picture, noise=picture.noise * points.apart)
            for picture, points in ((earlier, before), (later, after))
        )
        return cls(painter, earlier, later, difference(*less_sure), before, after)

    @cached_property
    def star_change(self) -> NDArray[np.float64]:
        """Change of each group of known stars in µJy."""
        return self.later.group_light - self.earlier.group_light

    @cached_property
    def star_noise(self) -> NDArray[np.float64]:
        """Uncertainty of it, in µJy."""
        painter = self.painter
        light = np.maximum(self.earlier.group_light, self.later.group_light)
        noise = np.hypot(self.earlier.group_noise, self.later.group_noise)
        with np.errstate(invalid="ignore"):
            sure = light > STEADY * noise
        share = max(USUAL_ERROR, self.difference.star_error)
        if np.count_nonzero(sure) >= FEWEST_STARS:
            size = np.abs(self.star_change[sure]) / light[sure]
            share = float(np.clip(np.quantile(size, NORMAL), LEAST_ERROR, MOST_ERROR))
        places = np.array([painter.place(int(g[0]), self.later.images) for g in painter.groups])
        stars = painter.point_light(np.maximum(self.earlier.stars, self.later.stars))
        rows, columns = places.reshape(-1, 2).T / STEP + len(stars) // 2
        here = map_coordinates(stars, [rows, columns], order=1, mode="nearest")
        others = np.maximum(here - np.nan_to_num(light), 0)
        noise = np.sqrt(noise**2 + (share * light) ** 2 + (NEIGHBOURS * share * others) ** 2)
        known = np.flatnonzero(np.isfinite(noise) & (noise > 0))
        if len(known) < FEWEST_STARS:
            return noise
        signal = self.star_change[known] / noise[known]
        _, near = KDTree(places[known]).query(places, min(NEAREST, len(known)))
        return noise * np.array([_scatter(signal[own]) for own in near])

    @cached_property
    def point_noise(self) -> NDArray[np.float64]:
        """Uncertainty of the difference of a point at each place, in µJy."""
        noise = np.hypot(self.before.noise, self.after.noise)
        stars = self.painter.point_light(np.maximum(self.earlier.stars, self.later.stars))
        noise = np.hypot(noise, NEIGHBOURS * self.difference.star_error * stars)
        return noise * _surroundings((self.after.light - self.before.light) / noise)

    @cached_property
    def _numbers(self) -> dict[frozenset[int], int]:
        return {frozenset(group.tolist()): k for k, group in enumerate(self.painter.groups)}

    def star(self, stars: Iterable[int]) -> Look | None:
        """Return what this detector shows of a group of known stars.

        Every detector looks on other days, and then a fast star may belong to another group.
        """
        group = self._numbers.get(frozenset(stars))
        if group is None:
            return None
        before, after = (float(p.group_light[group]) for p in (self.earlier, self.later))
        noise = float(self.star_noise[group])
        if not np.isfinite(before + after + noise):
            return None
        return Look(self.painter.sky.stack.detector, before, after, noise)

    def point(self, row: int, column: int) -> Look | None:
        """Return what this detector shows of a point near a place, where the change is largest."""
        near = tuple(slice(max(k - 1, 0), k + 2) for k in (row, column))
        signal = np.abs(np.nan_to_num(self.point_signal[near]))
        if not signal.any():
            return None
        down, right = np.unravel_index(np.argmax(signal), signal.shape)
        before, after, noise = (
            float(values[near][down, right])
            for values in (self.before.calm, self.after.calm, self.point_noise)
        )
        return Look(self.painter.sky.stack.detector, before, after, noise)

    def middle(self, row: int, column: int) -> tuple[float, float]:
        """Return the middle of a changed point near a place, in arcseconds north and west."""
        change = np.abs(np.nan_to_num(self.after.light - self.before.light))
        first, left = max(row - APART, 0), max(column - APART, 0)
        near = change[first : row + APART + 1, left : column + APART + 1]
        down, right = (int(k) for k in np.unravel_index(np.argmax(near), near.shape))
        place = []
        for line, k, start in ((near[:, right], down, first), (near[down], right, left)):
            shift = 0.0
            if 0 < k < len(line) - 1:  # the top of a parabola through three values
                bend = line[k - 1] - 2 * line[k] + line[k + 1]
                shift = float((line[k - 1] - line[k + 1]) / (2 * bend)) if bend < 0 else 0.0
            place.append(STEP * (start + k + shift - len(change) // 2))
        return place[0], place[1]

    @cached_property
    def point_signal(self) -> NDArray[np.float64]:
        """The difference of a point at each place in σ. No single image can cause it alone."""
        return (self.after.calm - self.before.calm) / self.point_noise


def changes(comparisons: Sequence[Comparison]) -> list[Change]:
    """Return everything that is different in two visits, known motions and the clearest first.

    Parameters
    ----------
    comparisons
        The same two visits in each detector.
    """
    found = _known(comparisons)
    changed = np.array([(change.north, change.west) for change in found]).reshape(-1, 2)
    fresh: list[Change] = []
    half = comparisons[0].painter.sky.stack.field.size / 2 - EDGE
    for comparison in comparisons:
        signal = np.abs(np.nan_to_num(comparison.point_signal))
        peaks = np.argwhere((signal > CERTAIN) & (signal == maximum_filter(signal, 2 * APART + 1)))
        for row, column in peaks[np.argsort(-signal[tuple(peaks.T)])].tolist():
            place = comparison.middle(row, column)
            taken = np.array([(c.north, c.west) for c in fresh]).reshape(-1, 2)
            near = np.hypot(*(np.concatenate([changed, taken]) - place).T) < SAME
            if np.any(near) or np.max(np.abs(place)) > half:
                continue
            looks = [look for c in comparisons if (look := c.point(row, column))]
            looks.sort(key=lambda look: -abs(look.signal))
            kind = "new" if looks[0].signal > 0 else "gone"
            fresh.append(Change(kind, *place, tuple(looks), detectors=len(comparisons)))
    return sorted(found + _moved(fresh), key=lambda c: (c.kind != "motion", -c.signal))


def _known(comparisons: Sequence[Comparison]) -> list[Change]:
    """Return known stars that got brighter or fainter, or moved."""
    found, count = [], len(comparisons)
    painter = comparisons[0].painter
    half = painter.sky.stack.field.size / 2 - EDGE
    for group in painter.groups:
        first, last = (
            painter.place(int(group[0]), picture.images)
            for picture in (comparisons[0].earlier, comparisons[0].later)
        )
        if np.max(np.abs(last)) > half:
            continue
        looks = [look for comparison in comparisons if (look := comparison.star(group.tolist()))]
        looks.sort(key=lambda look: -abs(look.signal))
        distance, stars = float(np.hypot(*(last - first))), tuple(group.tolist())
        visible = any(
            c.painter.star_light[group].sum() > VISIBLE * np.nanmedian(c.point_noise)
            for c in comparisons
        )
        if distance > MOVED and visible:
            found.append(Change("motion", *last.tolist(), tuple(looks), stars, distance, count))
        elif looks and abs(looks[0].signal) > CERTAIN:
            found.append(Change("star", *last.tolist(), tuple(looks), stars, distance, count))
    return found


def _moved(changes: list[Change]) -> list[Change]:
    """Join something that disappeared with something new nearby that is as bright."""
    left, found = list(changes), []
    pairs = sorted(
        (float(np.hypot(new.north - gone.north, new.west - gone.west)), i, k)
        for i, gone in enumerate(changes)
        for k, new in enumerate(changes)
        if (gone.kind, new.kind) == ("gone", "new") and gone.confirmed and new.confirmed
    )
    for distance, i, k in pairs:
        gone, new = changes[i], changes[k]
        if distance > FARTHEST or gone not in left or new not in left:
            continue
        light = [
            {look.detector: abs(look.after - look.before) for look in change.looks}
            for change in (gone, new)
        ]
        both = [own[gone.looks[0].detector] for own in light if gone.looks[0].detector in own]
        if len(both) == 2 and max(both) < ALIKE * min(both):
            left = [change for change in left if change is not gone and change is not new]
            found.append(replace(new, kind="moved", distance=distance))
    return left + found
