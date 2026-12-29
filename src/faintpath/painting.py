"""Paint a visit so that steady things look steady, and everything new can still be seen.

A star falls on other parts of the pixels in every image, and every image shows it in other colours.
A plain average of twenty images therefore changes by 8 to 17 % from visit to visit in the middle of
a steady star. Here nothing is done to the images. What the fixed sky knows is painted with one
shape and one colour, and what the images show beyond it is averaged and added.

A calm picture must not hide a real change. So every star is painted with the light that it had in
these images, and the average and the paint have exactly the same shape. Artificial stars that got
3 % to three times brighter are painted with an error below 1 %. Unknown sources, steady, new or
moving, all keep the same share of their light.

The halo of a bright star has a spike that points elsewhere in every visit. It is painted round.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import gaussian_filter, map_coordinates, percentile_filter
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import cg
from scipy.spatial import KDTree

from faintpath.blocks import squares
from faintpath.cosmic_rays import STAR_ERROR, UNKNOWN_ERROR, cosmic_rays
from faintpath.fixedsky import CLOSE, INSIDE, MOST, DetectorSky
from faintpath.halo import REACH as HALO_REACH
from faintpath.halo import SAMPLING as HALO_SAMPLING
from faintpath.light import TO_MICROJANSKY
from faintpath.noise import around
from faintpath.shapes import REACH
from faintpath.spectrum import CHANNELS, RANGES
from faintpath.stack import PIXEL, STEP, Stack
from faintpath.visits import visits

KERNEL = 4.5 / 2.355
"""Every pixel is spread with a normal distribution of this width, in arcseconds. A narrower one
shows the raster of the pixels, a wider one only blurs. Stars are then 8 arcseconds wide."""
SPREAD = 3.2
"""How far this distribution reaches, in units of its width."""
FINE = 8
"""Values for each pixel, in both directions, in the calculation of the painted shape."""
DIRECTIONS = 64
"""Directions over which a shape is averaged to make it round."""
CIRCLE = 0.5
"""Arcseconds between two circles of a round shape."""
WIDE = 0.05
"""A star is painted with its halo if the halo begins with this many σ of the picture."""
MOST_CHANGE = 5.0
"""Largest usual change of a star, as a share of its light. Only stars that these images do not show
need this limit."""
COLOUR_ERROR = 0.02
"""Error of the light of a star in a single image, as a share."""
ROUNDS = 5
"""How often colours and light are improved in turn."""
COMPARED = 20.0
"""Stars with this many σ in every visit tell whether a visit is brighter as a whole ..."""
FEWEST_STARS = 6
"""... if there are at least this many ..."""
CLEARLY = 4.0
"""... and their median differs from 1 by this many times its error."""
UNSTEADY = 0.05
"""A star whose light certainly changes by more than this share is not taken for a steady one."""
REPEATS, SETTLED = 2, 0.02
"""The fit is repeated at most this often, until no star moves by more than this share. After the
first time, stars that got 1.03 to 3 times brighter are right within 1 %."""
BLURRED = 8.0
"""Known stars that are closer together, in arcseconds, count as one group. The images cannot say
which of them has changed."""
CROWD = 25.0
"""Stars up to this distance in arcseconds share pixels with a group."""
NEARLY_ALL = 0.95
"""Share of the light of a group that must be measured."""
SHOWN = 0.5
"""The light of a star is measured if these images show this share of it. The middle of very bright
stars is missing, and what is left does not tell how bright they are."""
ENOUGH = 0.2
"""A place is seen if this share of the usual number of images has a good pixel there."""
GROUND = 100.0
"""Side length of the surroundings of a place, in arcseconds, that tell where the empty sky is."""
EMPTIEST = 0.25
"""Share of the surroundings that show the empty sky."""
POSSIBLE, MIDDLE = 0.1, 20.0
"""Where a change by this share of a star would be seen, a star of unknown light hides its place.
But not farther away than so many arcseconds, where its halo is weak enough to see through."""
CLEAR = 5.0
"""Where nothing was measured, a star is painted down to this many σ. The rest stays empty."""


def _together(factors: NDArray[np.float64]) -> float:
    """Return how much brighter all stars of a visit are together, or 1 if that is not certain.

    The fixed sky measures how bright each image is from all stars. If one very bright star changes,
    it takes the images for brighter ones, and all other stars seem to change the other way.
    """
    if len(factors) < FEWEST_STARS:
        return 1.0
    middle = float(np.median(factors))
    # The error of a median, from the median distance to it, for normally distributed values.
    error = 1.253 * 1.483 * float(np.median(np.abs(factors - middle))) / np.sqrt(len(factors))
    return middle if abs(middle - 1) > CLEARLY * error else 1.0


def hollow(light: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return how far the surroundings of each place are below the empty sky, as values below 0.

    No place can be darker than the empty sky. But the halo of a very bright star is wide, and the
    glow of the sky was estimated too high on the detector rows of the star. So the sky beside it
    looks darker than empty, by the same amount in every visit.
    """
    seen = np.isfinite(light)
    if not seen.any():
        return np.zeros(light.shape)
    size = round(GROUND / STEP)
    level = percentile_filter(np.where(seen, light, np.median(light[seen])), 100 * EMPTIEST, size)
    return np.minimum(gaussian_filter(level, size / 4, mode="nearest"), 0)


def _even(stack: Stack) -> tuple[NDArray[np.float64], int]:
    """Return how much each image counts, and how many channels of the detector were seen.

    Chance decides which wavelengths a place is seen in, and how often. A plain average would show
    a red star too bright if there are many images at long wavelengths. So all channels count the
    same, however many images they have.
    """
    first, last = RANGES[stack.detector - 1]
    middle = [np.median(frame.wavelength) for frame in stack.frames]
    channel = np.rint((CHANNELS - 1) * np.log(np.array(middle) / first) / np.log(last / first))
    channel = np.clip(channel, 0, CHANNELS - 1)  # the edges of a detector are a little outside
    seen, own, count = np.unique(channel, return_inverse=True, return_counts=True)
    return 1 / (count[own] * len(seen)), len(seen)


@dataclass(frozen=True)
class Painting:
    """Some images of one detector as one picture.

    All pictures have a row for every step to the north and a column for every step to the west.
    """

    detector: int
    images: NDArray[np.intp]
    """Numbers of the images in the fixed sky."""
    light: NDArray[np.float64]
    """In MJy/sr. Where nothing was measured, only known stars are painted, and the rest is NaN."""
    noise: NDArray[np.float64]
    """Uncertainty of the light from the noise of the pixels. NaN where nothing was measured."""
    stars: NDArray[np.float64]
    """Part of the light that belongs to known stars, in MJy/sr."""
    count: NDArray[np.intp]
    """Images with a good pixel at each place."""
    brighter: NDArray[np.float64]
    """How much brighter each known star is than usual, as a share. NaN if it is not measured."""
    group_light: NDArray[np.float64]
    """Light of each group of known stars (see `Painter.groups`) in µJy. NaN if not measured."""
    group_noise: NDArray[np.float64]

    @property
    def measured(self) -> NDArray[np.bool_]:
        """Where the light was measured."""
        return np.isfinite(self.noise)


@dataclass(frozen=True)
class Points:
    """The light of a point at every place, beyond the fixed sky and the known stars.

    In µJy. NaN where nothing was measured.
    """

    light: NDArray[np.float64]
    noise: NDArray[np.float64]
    """From the noise of the pixels, from how much the images disagree about this place, and from the
    unknown steady light there, whose colour is not exactly known."""
    calm: NDArray[np.float64]
    """The same light, but no single image adds more than a few σ. What only one image shows, for
    example a cosmic ray, is small here."""
    apart: NDArray[np.float64]
    """How many times larger the scatter of the images around their average is than the noise of the
    pixels, at least 1."""


@dataclass(frozen=True)
class _OwnLight:
    """What the known stars are like in some images."""

    brighter: NDArray[np.float64]
    """As a share of the usual light. NaN if too little of the star is seen."""
    rest: NDArray[np.float64]
    """What the pixels show beyond the fixed sky with stars of this light."""
    matrix: csc_matrix
    """How well the pixels tell the stars apart."""


class Painter:
    """Paints images of one detector. The same place has the same shape and colour in all pictures."""

    def __init__(self, sky: DetectorSky) -> None:
        """Prepare everything that all pictures share.

        Parameters
        ----------
        sky
            The fixed sky in these images.
        """
        changes = self._look_at(sky)
        # A clear change needs a fit that knows about it, and then it is measured better.
        for _ in range(REPEATS):
            if changes is None:
                break
            before, changes = changes, self._look_at(self.sky.with_changes(changes))
            if changes is not None and np.abs(changes - before).max() < SETTLED:
                break
        stack = sky.stack
        self._area = float(np.mean([f.exposure.pixel_areas().mean() for f in stack.frames]))
        self._even, self.channels = _even(stack)
        self._usual = np.maximum(self._even @ self._amounts, 0)
        """Mean light of each star over all channels of the detector that were seen."""
        self._star_places = stack.field.offsets(*sky.stars.seen_from(stack.views))
        self._place_pixels()
        quiet = np.empty(len(stack.light))
        for frame in stack.frames:
            own = stack.good[frame.pixels]
            quiet[frame.pixels] = np.median(stack.quiet[frame.pixels][own]) if own.any() else np.inf
        self._weight = np.where(self._good, 1 / (quiet + (STAR_ERROR * sky.expected(0, 4)) ** 2), 0)

    def _look_at(self, sky: DetectorSky) -> NDArray[np.float64] | None:
        """Take a fixed sky. Return how each star changes, if some change clearly."""
        self.sky = sky
        self.hits = cosmic_rays(sky)
        """Pixels that were hit by a cosmic ray. They are left out."""
        self._good = sky.stack.good & ~self.hits
        # The small changes of the stars that the fixed sky allows from image to image may be real.
        self._beyond = sky.rest + sky.expected(1, 2, 3)
        self._amounts = sky.star_light.amounts(sky.numbers[sky.model.parts[0]])
        return self._measure_colours() if len(sky.stars) else None

    @property
    def star_light(self) -> NDArray[np.float64]:
        """Usual light of each known star in µJy."""
        return self._usual * self._area * TO_MICROJANSKY

    def point_light(self, picture: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the light in µJy of a point whose middle is as bright as each place."""
        return picture / self._shape[1][0] * self._area * TO_MICROJANSKY

    @cached_property
    def groups(self) -> list[NDArray[np.intp]]:
        """Numbers of the known stars, those that cannot be told apart together, brightest first."""
        light = self.star_light
        if len(light) < 2:
            return [np.arange(len(light))] if len(light) else []
        labels = fcluster(linkage(self._middles, "average"), BLURRED, "distance")
        order = np.lexsort((-light, labels))
        return np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)

    @cached_property
    def _middles(self) -> NDArray[np.float64]:
        """Mean place of each known star, a row for each."""
        return np.stack([part.mean(axis=1) for part in self._star_places], axis=1)

    def _group_light(self, own: "_OwnLight") -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the light of each group of stars and its uncertainty in µJy.

        Neighbours share pixels. What is wrongly given to one is missing in the other, so the
        uncertainty comes from all stars around a group together.
        """
        light, noise = np.full((2, len(self.groups)), np.nan)
        if not self.groups:
            return light, noise
        usual = self.star_light
        near = KDTree(self._middles).query_ball_point(self._middles, CROWD)
        matrix = own.matrix.tocsr()
        for k, group in enumerate(self.groups):
            known = group[np.isfinite(own.brighter[group])]
            if usual[known].sum() <= 0 or usual[known].sum() < NEARLY_ALL * usual[group].sum():
                continue
            around = np.unique(np.concatenate([near[star] for star in group.tolist()])).astype(int)
            member = np.where(np.isin(around, known), usual[around], 0)
            shared = matrix[around][:, around].toarray()
            light[k] = usual[known] @ (1 + own.brighter[known])
            noise[k] = np.sqrt(member @ np.linalg.solve(shared, member))
        return light, noise

    def place(self, star: int, images: NDArray[np.intp]) -> NDArray[np.float64]:
        """Return where a known star was in these images, in arcseconds to the north and west."""
        return np.array([part[star, images].mean() for part in self._star_places])

    def _measure_colours(self) -> NDArray[np.float64] | None:
        """Measure the colour of every star and its light in every visit together.

        The fixed sky knows only steady stars. If one gets brighter in one visit, a part of it looks
        like a colour, because every visit shows other wavelengths.

        Returns
        -------
        How bright each star is in each image compared with its usual light, and 1 for all that may
        be steady. None if every star may be steady.
        """
        stack, block = self.sky.stack, self.sky.star_light
        groups = visits([frame.exposure.mjd for frame in stack.frames])
        weights = np.where(self._good, 1 / self.sky.variance, 0)
        sure = squares(block.shares, weights, len(stack)).astype(float)
        light, factor = self._amounts.astype(float), np.ones(self._amounts.shape)
        for images in groups:
            own = self._own_light(images)
            factor[images] += np.nan_to_num(own.brighter)
            left = (block.shares.T @ (weights * own.rest)).reshape(sure.shape)[images]
            light[images] *= factor[images]
            light[images] += left / np.where(sure[images] > 0, sure[images], np.inf)
        sure /= 1 + sure * (COLOUR_ERROR * self._amounts) ** 2
        colour, error = self._amounts, np.full(factor.shape, np.inf)
        for _ in range(ROUNDS):
            factor /= factor.mean(axis=0)
            power = np.einsum("ip,ipm,ipn->pmn", sure * factor**2, block.bumps, block.bumps)
            right = np.einsum("ip,ipn->pn", sure * factor * light, block.bumps)
            numbers = np.linalg.solve(power + block.stiffness, right[..., None])[..., 0]
            colour = block.amounts(numbers)
            known = np.ones(len(self.sky.stars), bool)
            for images in groups:
                own, weight = colour[images], sure[images]
                seen = np.sum(weight * own**2, axis=0)
                measured = seen > MOST_CHANGE**-2
                found = np.sum(weight * own * light[images], axis=0) / np.where(measured, seen, 1)
                factor[images] = np.where(measured, np.maximum(found, 1 / MOST_CHANGE), 1)
                error[images] = np.where(measured, 1 / np.sqrt(np.where(measured, seen, 1)), np.inf)
                known &= seen > COMPARED**2
        together = np.ones((len(stack), 1))
        for images in groups:
            together[images] = _together(factor[images[0], known])
        new = colour * together / together.mean()
        self._beyond += block.shares @ (self._amounts - new).ravel().astype(np.float32)
        self._amounts = new
        factor /= together
        least = np.min(factor + CLEARLY * error, axis=0)
        changing = np.max(factor - CLEARLY * error, axis=0) - least > UNSTEADY
        if not changing.any():
            return None
        return np.where(changing, factor / factor.mean(axis=0), 1)

    def _place_pixels(self) -> None:
        """Find the place of every pixel in the picture, in rows and columns."""
        stack = self.sky.stack
        self._rows, self._columns = np.empty((2, len(stack.light)))
        for frame in stack.frames:
            pixels = np.argwhere(np.ones(frame.wavelength.shape, bool)).astype(float)
            north, west = stack.field.offsets(*frame.exposure.position(pixels))
            self._rows[frame.pixels] = north / STEP + stack.side // 2
            self._columns[frame.pixels] = west / STEP + stack.side // 2

    def paint(self, images: Sequence[int] | NDArray[np.intp]) -> Painting:
        """Return one picture of these images."""
        images = np.asarray(images, np.intp)
        own = self._own_light(images)
        average, uncertainty = self._average(own.rest, images)
        count = self._count(images)
        seen = count >= max(1, ENOUGH * np.median(count[INSIDE]))
        uncertainty = np.where(seen, uncertainty, np.nan)
        usual = np.nanmedian(uncertainty[INSIDE]) if seen[INSIDE].any() else self.sky.stack.noise
        places = np.stack([part[:, images].mean(axis=1) for part in self._star_places])
        guessed = self._guessed(own.brighter, places, float(usual))
        seen, uncertainty = seen & ~guessed, np.where(guessed, np.nan, uncertainty)
        stars = self._stamp(self._usual * (1 + np.nan_to_num(own.brighter)), places, float(usual))
        light = stars + self._unknown + np.where(seen, average, 0)
        light = np.where(seen | (stars > CLEAR * usual), light, np.nan)
        return Painting(
            self.sky.stack.detector,
            images,
            light[INSIDE],
            uncertainty[INSIDE],
            stars[INSIDE],
            count[INSIDE],
            own.brighter,
            *self._group_light(own),
        )

    def points(self, images: Sequence[int] | NDArray[np.intp], *, unknown: bool = False) -> Points:
        """Return how much light of a point is at each place beyond the fixed sky.

        Parameters
        ----------
        images
            Numbers of the images.
        unknown
            Whether the unknown light of the fixed sky, from faint stars and galaxies, counts too.
        """
        images = np.asarray(images, np.intp)
        sky, stack = self.sky, self.sky.stack
        rest = self._own_light(images).rest
        if unknown:
            rest = rest + sky.expected(-1)
        sure = np.where(self._good, 1 / sky.variance, 0)
        weighted = (sure * rest).astype(np.float32)
        side = stack.side
        inside = np.arange(side**2).reshape(side, side)[INSIDE]
        light, calm, weight, square, count = np.zeros((5, inside.size))
        for k in images.tolist():
            matrix, _ = stack.points(inside.ravel(), [k], CLOSE)
            # The fixed sky has a map of the places where other visits differ. Here these visits
            # may be the ones that are looked at, so only the quality of the whole image counts.
            worse = float(np.median(sky.factor[k][INSIDE]))
            own = squares(matrix, sure, 1).ravel() / worse
            signal = (matrix.T @ weighted) / worse
            limit = MOST * np.sqrt(own)
            light += np.where(own > 0, signal, 0)
            calm += np.clip(signal, -limit, limit)
            weight += own
            square += np.where(own > 0, signal, 0) ** 2 / np.where(own > 0, own, 1)
            count += own > 0
        # A thing that is new is there in all images of a visit. The light of a galaxy that nobody
        # has listed, or an error beside a star, is another one in every colour.
        apart = square - light**2 / np.where(weight > 0, weight, 1)
        apart, free = (around(part.reshape(inside.shape)) for part in (apart, count - 1))
        apart = np.sqrt(np.maximum(1, apart / np.maximum(free, 1)))
        unit = self._area * TO_MICROJANSKY
        weight = np.where(weight > ENOUGH * np.median(weight), weight, np.nan)
        noise = np.hypot(
            apart.ravel() / np.sqrt(weight),
            UNKNOWN_ERROR * self._unknown[INSIDE].ravel() / self._shape[1][0],
        )
        parts = [part.reshape(inside.shape) for part in (light / weight, noise, calm / weight)]
        if unknown:
            level = hollow(parts[0])
            parts[0], parts[2] = parts[0] - level, parts[2] - level
        return Points(*(unit * part for part in parts), apart)

    def _count(self, images: NDArray[np.intp]) -> NDArray[np.intp]:
        """Return how many of the images have a good pixel at each place."""
        stack = self.sky.stack
        count = np.zeros(stack.side**2, np.intp)
        for frame in (stack.frames[k] for k in images.tolist()):
            place = np.rint(frame.raster).astype(int)
            shape = np.array(frame.wavelength.shape)
            inside = np.all((place >= 0) & (place < shape), axis=1)
            row, column = place[inside].T
            count[inside] += self._good[frame.pixels.start + row * shape[1] + column]
        return count.reshape(stack.side, stack.side)

    def _own_light(self, images: NDArray[np.intp]) -> "_OwnLight":
        """Measure how much brighter each known star is in these images than in all of them.

        All stars are measured together, because neighbours share pixels.
        """
        stack = self.sky.stack
        count = self._amounts.shape[1]
        chosen = np.zeros(len(stack.light), bool)
        for k in images.tolist():
            chosen[stack.frames[k].pixels] = True
        if not count:
            return _OwnLight(np.zeros(0), self._beyond, csc_matrix((0, 0)))
        shares = self.sky.star_light.shares
        whole = csc_matrix((len(stack.light), count), dtype=np.float32)
        for k in images.tolist():
            own = shares[:, k * count : (k + 1) * count]
            whole = whole + own @ diags(self._amounts[k].astype(np.float32))
        good = (chosen & self._good).astype(np.float32)
        all_light = np.asarray(abs(whole).sum(axis=0)).ravel()
        shown = (abs(whole).T @ good) / np.maximum(all_light, 1e-12)
        weights = np.where(good > 0, 1 / self.sky.variance, 0)
        matrix = (whole.T @ whole.multiply(weights[:, None]).tocsc()).tocsc()
        matrix = matrix + diags(np.full(count, MOST_CHANGE**-2))
        diagonal = matrix.diagonal()
        change, _ = cg(matrix, whole.T @ (weights * self._beyond), rtol=1e-6, M=diags(1 / diagonal))
        known = shown > SHOWN
        change = np.where(known, change, 0)
        return _OwnLight(np.where(known, change, np.nan), self._beyond - whole @ change, matrix)

    def _average(
        self, values: NDArray[np.float64], images: NDArray[np.intp]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the average of the pixels around each place, and its uncertainty."""
        stack = self.sky.stack
        side = stack.side
        pixels = np.concatenate(
            [np.arange(len(stack.light))[stack.frames[k].pixels] for k in images]
        )
        near = (np.abs(part[pixels] - side / 2) < side / 2 + SPREAD for part in self._places)
        pixels = pixels[(self._weight[pixels] > 0) & np.logical_and(*near)]
        rows, columns = (part[pixels] for part in self._places)
        weight, value = self._weight[pixels], values[pixels]
        variance = self.sky.variance[pixels]
        total, whole, spread = np.zeros((3, side**2))
        reach = int(np.ceil(SPREAD * KERNEL / STEP))
        first, left = np.rint(rows).astype(int), np.rint(columns).astype(int)
        for down in range(-reach, reach + 1):
            row = first + down
            high = np.exp(-0.5 * ((row - rows) * STEP / KERNEL) ** 2) * ((row >= 0) & (row < side))
            for right in range(-reach, reach + 1):
                column = left + right
                inside = (column >= 0) & (column < side) & (high > 0)
                wide = np.exp(-0.5 * ((column - columns) * STEP / KERNEL) ** 2)
                share = (weight * high * wide)[inside]
                place = (row * side + column)[inside]
                whole += np.bincount(place, share, side**2)
                total += np.bincount(place, share * value[inside], side**2)
                spread += np.bincount(place, share**2 * variance[inside], side**2)
        whole = np.where(whole > 0, whole, np.nan)
        return (total / whole).reshape(side, side), (np.sqrt(spread) / whole).reshape(side, side)

    @property
    def _places(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return self._rows, self._columns

    @cached_property
    def _shape(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """What the average makes of a star: its light by the distance in arcseconds.

        The light is that of a pixel at this distance, if the star has the light 1. Every distance
        gets the mean of all directions.
        """
        stack = self.sky.stack
        steps = (np.arange(FINE) + 0.5) / FINE - 0.5
        inside = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1).reshape(-1, 2)
        middle = np.mean([f.raster[len(f.raster) // 2] + f.corner for f in stack.frames], axis=0)
        shares = stack.shapes.shares(np.rint(middle) + inside)
        # Pixels at all distances from the star, those of its window and those of its halo.
        size = (2 * HALO_REACH + 1) * FINE
        away = (np.arange(size) + 0.5) / FINE - HALO_REACH - 0.5
        window = np.arange(-REACH, REACH + 1)
        down, right = np.meshgrid(away, away, indexing="ij")
        table = stack.halo.table
        fine = map_coordinates(
            table, HALO_SAMPLING * (np.stack([down, right]) + HALO_REACH), order=1
        )
        numbers = np.rint((inside + 0.5) * FINE - 0.5).astype(int)
        for (row, column), share in zip(numbers, shares, strict=True):
            below, beside = (
                (window + HALO_REACH) * FINE + FINE - 1 - number for number in (row, column)
            )
            fine[np.ix_(below, beside)] = share
        fine = gaussian_filter(fine, KERNEL / PIXEL * FINE, mode="nearest")
        distance = np.arange(0, HALO_REACH * PIXEL, CIRCLE)
        turn = 2 * np.pi * np.arange(DIRECTIONS) / DIRECTIONS
        circles = distance[:, None] / PIXEL * FINE * np.stack([np.sin(turn), np.cos(turn)])[:, None]
        light = map_coordinates(fine, circles + size / 2 - 0.5, order=1).mean(axis=1)
        return distance, light

    @cached_property
    def _unknown(self) -> NDArray[np.float64]:
        """Steady light of unknown sources, in the average colour of the detector."""
        sky = self.sky
        light = self._even @ sky.cells.amounts(sky.numbers[sky.model.parts[-1]]).astype(float)
        rows, columns = np.divmod(sky.places, sky.stack.side)
        places = STEP * (np.stack([rows, columns]) - sky.stack.side // 2).astype(float)
        picture = self._stamp(light, places, np.inf)
        return picture - hollow(picture)

    def _guessed(
        self, brighter: NDArray[np.float64], places: NDArray[np.float64], noise: float
    ) -> NDArray[np.bool_]:
        """Return the middles of all stars that can only be painted with their usual light."""
        side = self.sky.stack.side
        distance, shape = self._shape
        north, west = STEP * (np.indices((side, side)) - side // 2)
        result = np.zeros((side, side), bool)
        for star in np.flatnonzero(np.isnan(brighter)):
            seen = POSSIBLE * self._usual[star] * shape > noise
            reach = min(float(distance[seen].max(initial=0)), MIDDLE)
            result |= np.hypot(north - places[0, star], west - places[1, star]) < reach
        return result

    def _stamp(
        self, light: NDArray[np.float64], places: NDArray[np.float64], noise: float
    ) -> NDArray[np.float64]:
        """Return a picture of points. Those with a visible halo get one."""
        side = self.sky.stack.side
        distance, shape = self._shape
        picture = np.zeros(side**2)
        compact = (REACH + 0.5) * PIXEL + SPREAD * KERNEL
        halo = light * np.interp(compact, distance, shape) > WIDE * noise
        for wide, reach, together in ((halo, distance[-1], 20), (~halo, compact, 2000)):
            steps = np.arange(-int(reach / STEP), int(reach / STEP) + 1)
            rows, columns = places / STEP + side // 2
            edge = side + len(steps)
            chosen = np.flatnonzero(
                wide & (light != 0) & (np.abs(rows) < edge) & (np.abs(columns) < edge)
            )
            for start in range(0, len(chosen), together):
                some = chosen[start : start + together]
                row, column = (
                    np.rint(part[some]).astype(int)[:, None] + steps for part in (rows, columns)
                )
                away = STEP * np.hypot(
                    (row - rows[some, None])[:, :, None], (column - columns[some, None])[:, None, :]
                )
                value = light[some, None, None] * np.interp(away, distance, shape, right=0)
                inside = ((row >= 0) & (row < side))[:, :, None] & (
                    (column >= 0) & (column < side)
                )[:, None, :]
                place = (row[:, :, None] * side + column[:, None, :])[inside]
                picture += np.bincount(place, value[inside], side**2)
        return picture.reshape(side, side)
