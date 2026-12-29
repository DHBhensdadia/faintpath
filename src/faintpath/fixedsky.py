"""Predict what every image would look like if nothing moved.

All images of a detector are explained together, in their original pixels, by

- the stars of Gaia, each with a smooth spectrum, and small changes from image to image,
- a raster of unknown faint light, for the many galaxies and red stars that Gaia does not know, with
  more points around those that are bright,
- the rest of the sky glow in each image, as a curve along the wavelength,
- the condition of each image: how much it is shifted, smeared, and brighter than the others.
  This is measured with all of its stars.

What remains is noise and everything that moved.

A slow planet must not become a part of the fixed sky. Therefore everything that decides how much
the model may explain is learned from the images of *other* visits, when the planet was somewhere
else: how much unknown light there is at each place, and where more than noise remains.
"""

import os
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation, minimum_filter
from scipy.sparse import csc_matrix

from faintpath.blocks import Changes, Model, Spectra, Waves, squares
from faintpath.environment import memory
from faintpath.exposure import Exposure
from faintpath.field import Piece
from faintpath.glow import glow_waves
from faintpath.light import TO_MICROJANSKY
from faintpath.noise import around, middle_of_images, noise_of_images, noise_of_visits
from faintpath.spectra import Curves
from faintpath.square import SquareField
from faintpath.stack import MARGIN, STEP, Stack, places_across, raster_side
from faintpath.stars import Stars
from faintpath.visits import visits

STAR_NUMBERS, CELL_NUMBERS = 9, 5
"""Numbers for the spectrum of a star, and for the unknown light at one place."""
CELL_COLOUR = 0.5
"""How much the unknown light usually changes with the wavelength."""
STAR_CHANGE, STAR_SHIFT = 0.02, 0.02
"""Usual change of a star from image to image: its light as a share, and its place in pixels."""
HALO_CHANGE = 0.2
"""Usual error of the halo of a star in an image, as a share."""
GLOW_CHANGE = 3.0
"""Usual rest of the glow of the sky, in units of the noise of a pixel."""
CONDITION = np.array([0.03, 0.1, 0.1, 0.1, 0.1, 0.1, 0.01])
"""Usual condition of an image: extra light as a share, shifts in pixels, smear in square pixels, and
its fourth moment along the columns."""
OUTLIER = 5.0
"""Pixels that are this many σ away do not count in the fit. In the search they do."""
WELL = 2.0
"""A model explains the images well if 68 % of the pixels are within this many σ."""
USUAL = 1e-3
"""Error of the solver, as a share of all light."""
EXACT = 1e-4
"""The same if stars alone do not explain the images. There is so much other light that the usual
share of it would be more than the noise."""
OTHERS = 3
"""Images of other visits that a detector needs."""

GIVE = 2.0
"""How much more unknown light is allowed at a place than was seen there in other visits."""
NEAR = 5
"""Pixels around a place whose light can reach it."""
BRIGHT = 5.0
"""Places with this signal in σ in other visits get a point of their own. Otherwise only every second
one has a point, and a galaxy between them would leave a rest that looks like something new."""
CLOSE = 2
"""Pixels on each side of a place that say how much light is there. Farther away, a star has less than
0.1 % of its signal."""
INSIDE = np.s_[MARGIN:-MARGIN, MARGIN:-MARGIN]
"""The places of the raster that are inside of the field."""
MOST = 4.0
"""Most signal in σ that one image shows at one place. Cosmic rays and streaks go far beyond."""
ENOUGH = 0.02
"""A place needs this share of the usual weight to count as seen."""
DOUBT = 0.2
"""How much more noise the search assumes where a planet must be 1 mag brighter than in empty sky, as a
share. Beside stars and galaxies there are small errors that belong together in many images. With this
rule, chance looks like a planet equally often everywhere. It was measured in 68 visits with three
kinds of searches that no planet can follow, and all of them gave the same number."""
MOST_LOST = 5.0
"""Magnitudes from which on no more noise is added. Nothing is seen there anyway."""
OWN_PLACE, HELD = 9.0, 1e4
"""Unknown light closer than this many arcseconds to a star that is not steady is held back by this
factor. The light there belongs to the star."""
FOR_STAR, FOR_PLACE = 3000, 300
"""Bytes of memory that the fit needs for each star and for each place of the raster, in every image.
Measured in a field with 32,000 stars and in an empty one. In a nebula it is up to 2.4 times as
much."""
SHARE = 0.6
"""The detectors are fitted at the same time if they need less than this share of the memory."""


@dataclass(frozen=True)
class SkyPicture:
    """A visit in one detector as one picture, before and after the fixed sky was subtracted.

    Every place shows the light of a point there in µJy. North is up if the first row is at the
    bottom, and east is on the left. Places that no image shows are NaN.
    """

    detector: int
    before: NDArray[np.float64]
    after: NDArray[np.float64]
    """No single image adds more than its share, so cosmic rays are missing."""
    noise: NDArray[np.float64]
    """Uncertainty of both."""
    quiet: float
    """What this uncertainty would be without any star or disturbance."""


class DetectorSky:
    """The fixed sky in all images of one detector."""

    def __init__(self, stack: Stack, stars: Stars) -> None:
        """Fit everything together.

        Parameters
        ----------
        stack
            The images. Some must belong to other visits than the searched one.
        stars
            The known stars in and around the field.
        """
        self.stack, self.stars = stack, stars
        table = stack.frames[0].exposure.wavelengths[..., 0]
        self._curves = Curves(float(table.min()), float(table.max()), STAR_NUMBERS)
        self._star_places = stack.places(*stars.seen_from(stack.views))
        self.condition = np.zeros((len(stack), len(CONDITION)))
        """Extra light, shift down and right, smear along rows, along columns and diagonal, and the
        fourth moment of the smear along the columns."""

        self._sharp, *self._star_changes = self._place_stars()
        self._glow = [glow_waves(frame.wavelength) for frame in stack.frames]
        self._star_shares = self._sharp
        self._typical = self._first_guess()
        self.numbers = np.zeros(0)
        self._smear_stars()
        self._fit()
        clear = self._explains_well()
        for _ in range(2 if clear else 0):
            self._measure_condition()
            # The next ones need the memory.
            del self.model, self.star_light, self.star_changes, self._star_shares, self._halos
            self._smear_stars()
            self._fit()
        del self._sharp, self._star_changes[2:]  # they fill much memory
        self.cells = self._unknown_points()
        """The unknown light."""
        self._fit(self.cells, USUAL if clear else EXACT)
        self._learn_noise()
        # The search does not need them.
        del self._star_changes, self._halos, self._glow
        self._calm = self._at_places(self.rest)

    def _place_stars(self) -> list[csc_matrix]:
        """Return which pixels get light from which star, and how it changes with the condition."""
        stack = self.stack
        waves = [f.nearest(p) for f, p in zip(stack.frames, self._star_places, strict=True)]
        self._star_bumps = self._curves.bumps(np.array(waves))
        shares = (
            stack.shapes.changes(places + frame.corner)
            for frame, places in zip(stack.frames, self._star_places, strict=True)
        )
        return stack.spread(self._star_places, shares)

    def _smear_stars(self) -> None:
        """Bring the stars into the condition of each image known so far, and add their halos."""
        light = self._sharp.data.copy()
        ways = [self._sharp, *self._star_changes]
        # One image after the other, so that no other list as long as this one is needed.
        for k, amounts in enumerate(self.condition.astype(np.float32)):
            own = slice(*self._sharp.indptr[[k * len(self.stars), (k + 1) * len(self.stars)]])
            for way, amount in zip(ways, amounts, strict=True):
                light[own] += amount * way.data[own]
        smeared = csc_matrix(
            (light, self._sharp.indices, self._sharp.indptr), shape=self._sharp.shape
        )
        self._halos = self.stack.wide_light(self._star_places, self._typical)
        self._star_shares = smeared + self._halos

    def _first_guess(self) -> NDArray[np.float64]:
        """Return the light of every star as if it were alone."""
        stack = self.stack
        weights = np.where(stack.good, 1 / stack.quiet, 0)
        light = self._star_shares.T @ (weights * stack.light).astype(np.float32)
        weight = squares(self._star_shares, weights, len(stack))
        light = np.sum(light.reshape(weight.shape), 0) / np.maximum(weight.sum(0), 1e-9)
        return np.maximum(light, stack.noise)

    def _unknown_points(self) -> Spectra:
        """Return points for unknown light, with as much light as other visits show."""
        stack = self.stack
        usual, bright = self._unknown_light()
        bright[::2, ::2] = True
        self.places = np.flatnonzero(bright)
        """The places of the raster with a point."""
        matrix, waves = stack.points(self.places, range(len(stack)))
        table = stack.frames[0].exposure.wavelengths[..., 0]
        curves = Curves(float(table.min()), float(table.max()), CELL_NUMBERS)
        stiffness = curves.stiffness(broad=CELL_COLOUR, fine=0)
        return Spectra(
            matrix, curves.bumps(waves), stiffness / usual.ravel()[self.places, None, None]
        )

    def _unknown_light(self) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Return the usual square of the light at each place, and which places are bright.

        Both are seen in other visits.
        """
        stack = self.stack
        others = np.flatnonzero(~stack.searched).tolist()
        # Every pixel counts, also those that no star explains. They may show a galaxy.
        sure = np.where(stack.good, 1 / self.variance, 0)
        weighted = (sure * self.rest).astype(np.float32)
        every = np.arange(stack.side**2)
        light, weight = np.zeros((2, len(others), len(every)))
        for n, k in enumerate(others):
            matrix, _ = stack.points(every, [k], CLOSE)
            light[n], weight[n] = matrix.T @ weighted, squares(matrix, sure, 1)
        light, weight = (one.reshape(-1, stack.side, stack.side) for one in (light, weight))
        shown = weight > 0
        light, weight = _agreeing(light, weight)
        usual = weight[INSIDE][weight[INSIDE] > 0]
        if not len(usual):
            raise ValueError("no other visit shows the field")
        weight = np.maximum(weight, 0.05 * np.median(usual))
        bright = light / np.sqrt(weight) > BRIGHT
        light = light / weight
        away = np.abs(light[INSIDE] - np.median(light[INSIDE]))
        beyond = (1.4826 * np.median(away)) ** 2 - np.median(1 / weight[INSIDE])
        everywhere = max(beyond / self._overlap(shown, others), (0.05 * stack.noise) ** 2)
        here = around(light**2 - 1 / weight) - 1 / weight
        return everywhere + GIVE * np.maximum(here, 0), bright

    def _overlap(self, shown: NDArray[np.bool_], images: Sequence[int]) -> float:
        """Return how many times a place shows the unknown light, because it also sees neighbours.

        This is nearly the same everywhere, so one place is enough. An image may show only a part
        of the field, so we take the first one that shows a place with all of its neighbours.

        Parameters
        ----------
        shown
            Which places some images show.
        images
            The numbers of these images.
        """
        pixels = shown[:, ::2, ::2]
        whole = minimum_filter(pixels, (1, 2 * NEAR + 1, 2 * NEAR + 1), mode="constant", cval=0)
        numbers = np.flatnonzero(whole.any(axis=(1, 2)))
        if not len(numbers):
            raise ValueError("every image shows only a small part of the field")
        number = int(numbers[len(numbers) // 2])
        away = np.hypot(*(np.indices(whole.shape[1:]) - self.stack.side // 4))
        row, column = divmod(int(np.argmin(np.where(whole[number], away, np.inf))), whole.shape[2])
        near = 2 * np.arange(-NEAR, NEAR + 1)
        block = (2 * row + near[:, None]) * self.stack.side + 2 * column + near
        matrix, _ = self.stack.points(block.ravel(), [images[number]])
        both = (matrix.T @ matrix[:, [block.size // 2]]).toarray().ravel()
        return float(np.sum((both / both[len(both) // 2]) ** 2))

    def _fit(self, cells: Spectra | None = None, precision: float = USUAL) -> None:
        """Explain all images together. Pixels that nothing explains are left out."""
        stack = self.stack
        amounts = np.tile(self._typical, (len(stack), 1))
        light, kept = np.zeros(len(stack.light)), stack.good
        stiffness = self._curves.stiffness()
        glow = Waves(self._glow, free=3, usual=GLOW_CHANGE * stack.noise)
        numbers = self.numbers
        for _ in range(2):
            height = np.maximum(np.median(np.abs(amounts), axis=0), stack.noise)
            usual = np.maximum(np.abs(amounts), 1e-3 * stack.noise)
            self.star_light = Spectra(
                self._star_shares, self._star_bumps, stiffness / height[:, None, None] ** 2
            )
            self.star_changes = [
                Changes(shares, share * usual)
                for shares, share in (
                    (self._star_shares, STAR_CHANGE),
                    (self._star_changes[0], STAR_SHIFT),
                    (self._star_changes[1], STAR_SHIFT),
                    (self._halos, HALO_CHANGE),
                )
            ]
            blocks = [self.star_light, *self.star_changes, glow]
            self.model = Model([*blocks, cells] if cells else blocks)
            self.variance = stack.variance(light)
            self.weights = np.where(kept, 1 / self.variance, 0)
            self.model.prepare(self.weights)
            right_side = self.model.back(self.weights * stack.light)
            # Begin with the last fit. The unknown light is new in the last one.
            numbers = np.pad(numbers, (0, self.model.size - len(numbers)))
            self.numbers = numbers = self.model.solve(right_side, numbers, precision=precision)
            light = self.model.light(numbers)
            amounts = self.star_light.amounts(numbers[self.model.parts[0]])
            self.rest = stack.light - light
            kept = self._explained(self.rest)
        self.amounts = amounts
        self._typical = np.maximum(np.median(amounts, axis=0), 1e-3 * stack.noise)

    def _explained(self, rest: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Return which pixels are not far away from the model."""
        return self.stack.good & (np.abs(rest) < OUTLIER * np.sqrt(self.variance))

    def _explains_well(self) -> bool:
        """Return whether most pixels are explained, so that the stars show how sharp an image is.

        In a nebula, a large galaxy or beside a very bright star, known stars alone do not explain
        an image. The other light would be taken for brighter or smeared stars, by impossible
        amounts. The usual condition is better there.
        """
        size = np.abs(self.rest) / np.sqrt(self.variance)
        return float(np.quantile(size[self.stack.good], 0.683)) < WELL

    def _measure_condition(self) -> None:
        """Measure shift, smear and extra light of every image with all of its stars."""
        stack = self.stack
        light = self.amounts.ravel().astype(np.float32)
        ways = np.stack([m @ light for m in (self._star_shares, *self._star_changes)], axis=-1)
        ways = ways.astype(float)
        changes = range(1, 1 + len(self.star_changes))
        rest = stack.light - self.model.light(self.numbers, without=changes)
        variance = stack.variance(ways[:, 0]) + (0.02 * ways[:, 0]) ** 2
        useful = stack.good & (ways[:, 0] > 0.3 * stack.noise)
        for k, frame in enumerate(stack.frames):
            here = np.flatnonzero(useful[frame.pixels]) + frame.pixels.start
            way, own, sure = ways[here], rest[here], 1 / variance[here]
            weights = sure
            for _ in range(4):  # single bad pixels count less and less
                matrix = way.T @ (way * weights[:, None]) + np.diag(1 / CONDITION**2)
                change = np.linalg.solve(matrix, way.T @ (weights * own))
                away = np.abs(own - way @ change) * np.sqrt(sure)
                weights = sure / np.maximum(1, away / 2)
            self.condition[k] += change
        self.condition[:, 0] -= np.median(self.condition[:, 0])

    def _learn_noise(self) -> None:
        """Learn how much larger than the noise the rest is, for each image and each place."""
        stack = self.stack
        # Here every pixel counts. A bright planet must not be lost as an outlier.
        self._sure = np.where(stack.good, 1 / self.variance, 0)
        weighted = (self._sure * self.rest).astype(np.float32)
        every = np.arange(stack.side**2)
        inside = every.reshape(stack.side, -1)[INSIDE].ravel()
        self._points: dict[int, csc_matrix] = {}
        """How the places of the field spread their light, for each image of the searched visit."""
        light, weight = np.zeros((2, len(stack), stack.side**2))
        for k, searched in enumerate(stack.searched.tolist()):
            numbers = inside if searched else every
            matrix, _ = stack.points(numbers, [k], CLOSE)
            light[k, numbers] = matrix.T @ weighted
            weight[k, numbers] = squares(matrix, self._sure, 1)
            if searched:
                self._points[k] = matrix
        seen = weight > ENOUGH * np.median(weight[weight > 0])
        if not seen[stack.searched].any():
            raise ValueError("the searched visit does not show the field")
        light, weight = (
            np.where(seen, one, 0).reshape(-1, stack.side, stack.side) for one in (light, weight)
        )
        factor = noise_of_images(light, weight, ~stack.searched)
        light, weight = light / factor, weight / factor
        most = MOST * np.sqrt(weight)
        times = np.array([frame.exposure.mjd for frame in stack.frames])
        others = [part for part in visits(times) if not stack.searched[part].any()]
        more = noise_of_visits(np.clip(light, -most, most), weight, others)
        self.factor, self.weight = factor * more, weight / more

    def visit_weight(self) -> tuple[NDArray[np.float64], float]:
        """Return 1 / variance of a point at each place in the whole searched visit.

        The second number is what it would be without any star or disturbance.
        """
        return self.weight[self.stack.searched].sum(axis=0)[INSIDE], self._weight_of_empty_sky()

    def remaining(
        self, changes: Mapping[int, NDArray[np.floating]], most: float | None = MOST
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the light of a point at each place of the field that the model did not expect.

        Parameters
        ----------
        changes
            How much the pixels of some images are brighter now than in the fit, by the number of
            the image.
        most
            Most signal in σ that one image may show at one place. None means no limit.

        Returns
        -------
        light
            The light times its weight, for each image of the searched visit.
        weight
            1 / variance of the light.
        """
        change = self._in_pixels(changes)
        light, weight = self._at_places(self._refit(change)) if change.any() else self._calm
        if most is None:
            return light, weight
        limit = most * np.sqrt(weight)
        return np.clip(light, -limit, limit), weight

    def picture(self) -> SkyPicture:
        """Return the images of the searched visit, combined into one before and one after."""
        before, weight = self._at_places(self.stack.light)
        after, _ = self.remaining({})
        total = weight.sum(axis=0)
        total = np.where(total > 0, total, np.nan)
        areas = [frame.exposure.pixel_areas().mean() for frame in self.stack.frames]
        unit = float(np.mean(areas)) * TO_MICROJANSKY
        return SkyPicture(
            self.stack.detector,
            unit * before.sum(axis=0) / total,
            unit * after.sum(axis=0) / total,
            unit / np.sqrt(total),
            unit / np.sqrt(self._weight_of_empty_sky()),
        )

    def _weight_of_empty_sky(self) -> float:
        """Return 1 / variance of a point in the searched visit if the sky was empty."""
        each = [squares(own, 1 / self.stack.quiet, 1) for own in self._points.values()]
        weight = np.sum(each, axis=0)
        # A visit may show only a part of the field.
        return float(np.median(weight[weight > 0]))

    def kept_light(
        self, changes: Mapping[int, NDArray[np.floating]], places: Mapping[int, tuple[int, int]]
    ) -> tuple[float, float]:
        """Return how much of the added light is still there after the fit, and how much was added.

        Parameters
        ----------
        changes
            As for `remaining`.
        places
            Row and column of the place in the field where the light was added, for each image.
        """
        change = self._in_pixels(changes)
        after, _ = self._at_places(self._refit(change))
        whole, _ = self._at_places(self.rest + change)
        before, _ = self._calm
        numbers = np.flatnonzero(self.stack.searched).tolist()
        path = [(k, *places[number]) for k, number in enumerate(numbers) if number in places]
        return (
            float(sum(after[place] - before[place] for place in path)),
            float(sum(whole[place] - before[place] for place in path)),
        )

    def expected(self, *blocks: int) -> NDArray[np.float64]:
        """Return the light that some parts of the model expect in every pixel.

        Parameters
        ----------
        blocks
            0 for the stars, 1 to 4 for their changes from image to image (light, place down, place
            right, halo), 5 for the glow of the sky, and 6 or -1 for the unknown light.
        """
        light = np.zeros(len(self.rest))
        for block in blocks:
            own = self.numbers[self.model.parts[block]]
            light += self.model.blocks[block].light(own)
        return light

    def with_changes(self, factor: NDArray[np.float64]) -> Self:
        """Return the same sky, fitted once more with stars that are not steady.

        The fit takes every star for a steady one. If one becomes brighter, it explains a part of
        this with unknown light at the same place, and then the star is wrong in all visits. In the
        result the whole change of a star belongs to the rest.

        Parameters
        ----------
        factor
            How bright each star (column) is in each image (row) compared with its usual light, 1
            for steady stars.
        """
        steady, *others, cells = self.model.blocks
        if not isinstance(cells, Spectra) or not isinstance(steady, Spectra):
            raise TypeError("only a finished fit can be repeated")
        side, north_west = self.stack.side, []
        for places in np.divmod(self.places, side):
            north_west.append((places - side // 2) * STEP)
        stars = self.stack.field.offsets(*self.stars.seen_from(self.stack.views))
        changing = np.flatnonzero(np.any(factor != 1, axis=0))
        away = np.full(len(self.places), np.inf)
        for star in changing.tolist():
            middle = (part[star].mean() for part in stars)
            away = np.minimum(
                away, np.hypot(*(a - b for a, b in zip(north_west, middle, strict=True)))
            )
        stiffness = cells.stiffness * np.where(away < OWN_PLACE, HELD, 1)[:, None, None]
        cells = Spectra(cells.shares, cells.bumps, stiffness)
        bumps = steady.bumps * factor[..., None].astype(np.float32)
        model = Model([Spectra(steady.shares, bumps, steady.stiffness), *others, cells])
        numbers = self.numbers
        for _ in range(2):
            kept = self._explained(self.stack.light - model.light(numbers))
            weights = np.where(kept, 1 / self.variance, 0)
            model.prepare(weights)
            right_side = model.back(weights * self.stack.light)
            numbers = model.solve(right_side, numbers, precision=USUAL)
        again = copy(self)
        again.model, again.numbers = Model([steady, *others, cells]), numbers
        again.rest = self.stack.light - again.model.light(numbers)
        again._calm = again._at_places(again.rest)
        return again

    def _in_pixels(self, changes: Mapping[int, NDArray[np.floating]]) -> NDArray[np.float64]:
        """Return the changes of some images for the pixels of all images."""
        change = np.zeros(len(self.rest))
        for k, more in changes.items():
            pixels = self.stack.frames[k].pixels
            change[pixels] = np.where(self.stack.good[pixels], np.nan_to_num(more.ravel()), 0)
        return change

    def _at_places(
        self, light_of_pixels: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the light of a point at each place, times its weight, and the weight."""
        weighted = (self._sure * light_of_pixels).astype(np.float32)
        light, weight = [], []
        for k, points in self._points.items():
            sure = self.weight[k][INSIDE]
            light.append((points.T @ weighted).reshape(sure.shape) / self.factor[k][INSIDE])
            weight.append(sure)
        return np.array(light), np.array(weight)

    def _refit(self, change: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return what remains if the light of some pixels changes. Only their places are fitted."""
        stack = self.stack
        new = self.rest + change
        touched = (np.abs(change) > 0.02 * np.sqrt(self.variance)).astype(np.float32)

        def reached(shares: csc_matrix) -> NDArray[np.float32]:
            return (abs(shares).T @ touched).reshape(len(stack), -1).max(axis=0)

        near = np.zeros((stack.side, stack.side), bool)
        near.flat[self.places] = reached(self.cells.shares) > 0
        near = binary_dilation(near, iterations=4).ravel()[self.places]
        stars = np.flatnonzero(reached(self.star_light.shares) > 1e-3)
        known = [block.some(stars) for block in (self.star_light, *self.star_changes)]
        part = Model([*known, self.cells.some(np.flatnonzero(near))])
        weights = np.where(self._explained(new), 1 / self.variance, 0)
        part.prepare(weights)
        right = part.back(weights * new - self.weights * self.rest)
        return new - part.light(part.solve(right, rounds=8, precision=0.03))


def _agreeing(
    light: NDArray[np.float64], weight: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Add up all images of each place, but not those that disagree with the others.

    A cosmic ray is in one image only. Fixed light is in all of them, and it may be a little
    brighter in some of them, because it has a colour.
    """
    seen = weight > ENOUGH * np.median(weight)
    own = light / np.where(seen, weight, 1)
    middle, noise = middle_of_images(own, seen), 1 / np.sqrt(np.where(seen, weight, 1))
    agree = seen & (np.abs(own - middle) < OUTLIER * noise + 0.5 * np.abs(middle))
    return np.where(agree, light, 0).sum(0), np.where(agree, weight, 0).sum(0)


class FixedSky:
    """The fixed sky of a field in all detectors."""

    def __init__(self, parts: Sequence[DetectorSky], skipped: Mapping[int, str]) -> None:
        """Put the detectors together."""
        self.parts = parts
        self.skipped = skipped
        """Detectors that could not be used, with the reason."""
        self._where = {
            frame.exposure.name: (part, k)
            for part in parts
            for k, frame in enumerate(part.stack.frames)
        }
        each, empty = zip(*(part.visit_weight() for part in parts), strict=True)
        lost = magnitudes_lost(np.sum(each, axis=0), sum(empty))
        self._trust = (1 + DOUBT * np.clip(lost, 0, MOST_LOST)) ** -2.0

    @classmethod
    def fit(
        cls,
        field: SquareField,
        pieces: Iterable[Piece],
        searched: Container[str],
        stars: Stars,
        report: Callable[[str], None] = lambda _: None,
    ) -> Self:
        """Explain all images of a field.

        Parameters
        ----------
        field
            The area of the sky.
        pieces
            Images of one or more detectors. They may show more than the field.
        searched
            Names of the images of the visit that will be searched.
        stars
            The known stars in and around the field.
        report
            Is called with a sentence about each finished detector.

        Raises
        ------
        ValueError
            If no detector has images of the searched and of other visits.
        """
        by_detector: dict[int, list[Piece]] = {}
        for piece in sorted(pieces, key=lambda one: one.exposure.mjd):
            by_detector.setdefault(piece.exposure.detector, []).append(piece)
        near = near_stars(stars, field)

        def one(detector: int) -> DetectorSky | str:
            try:
                stack = Stack(field, by_detector[detector], searched)
                if not stack.searched.any():
                    return "no image of the searched visit"
                if np.count_nonzero(~stack.searched) < OTHERS:
                    return "too few images of other visits"
                sky = DetectorSky(stack, near)
            except ValueError as problem:
                return str(problem)
            report(f"detector {detector}: {len(stack)} images explained")
            return sky

        # The one with the most images comes first. It needs the most memory, also while it is fitted.
        order = sorted(by_detector, key=lambda detector: -len(by_detector[detector]))
        images = sum(map(len, by_detector.values()))
        needed = images * (FOR_STAR * len(near) + FOR_PLACE * raster_side(field) ** 2)
        with ThreadPoolExecutor(os.cpu_count() if needed < SHARE * memory() else 1) as pool:
            found = dict(sorted(zip(order, pool.map(one, order), strict=True)))
        skipped = {k: reason for k, reason in found.items() if isinstance(reason, str)}
        parts = [part for part in found.values() if isinstance(part, DetectorSky)]
        if not parts:
            raise ValueError(f"no detector can be used: {skipped or 'there are no images'}")
        return cls(parts, skipped)

    def remaining(
        self, exposures: Sequence[Exposure], most: float | None = MOST
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the unexpected light at each place of the field, for images of the searched visit.

        The images may be brighter or darker now than in the fit, for example because a planet was
        planted. Images that do not show the field have the weight 0 everywhere.

        Parameters
        ----------
        exposures
            The images.
        most
            Most signal in σ that one image may show at one place. None means no limit.

        Returns
        -------
        light
            The light times its weight, for each image.
        weight
            1 / variance of the light.
        """
        changes = self._changes(exposures)
        found = {}
        for part in self.parts:
            light, weight = part.remaining(changes.get(part.stack.detector, {}), most)
            numbers = np.flatnonzero(part.stack.searched).tolist()
            for k, one, sure in zip(numbers, light, weight, strict=True):
                found[part.stack.frames[k].exposure.name] = one, sure
        nothing = 2 * (np.zeros_like(light[0]),)
        both = [found.get(exposure.name, nothing) for exposure in exposures]
        return np.array([one for one, _ in both]), np.array([sure for _, sure in both])

    def for_search(
        self, exposures: Sequence[Exposure]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the same as `remaining`, with more noise at difficult places.

        No image is limited here. The search does this itself.
        """
        light, weight = self.remaining(exposures, most=None)
        return self._trust * light, self._trust * weight

    def pictures(self) -> list[SkyPicture]:
        """Return the searched visit as one picture for each detector."""
        return [part.picture() for part in self.parts]

    def kept_light(
        self,
        exposures: Sequence[Exposure],
        ra: NDArray[np.float64],
        dec: NDArray[np.float64],
    ) -> float:
        """Return the share of a planet's light that the model does not swallow.

        A slow planet looks nearly like a part of the fixed sky, so the model explains some of it.

        Parameters
        ----------
        exposures
            The images with a planted planet.
        ra, dec
            Its place in each of them.
        """
        field = self.parts[0].stack.field
        side = places_across(field)
        north, west = field.offsets(ra, dec)
        rows, columns = (np.rint(away / STEP).astype(int) + side // 2 for away in (north, west))
        changes = self._changes(exposures)
        kept = added = 0.0
        for part in self.parts:
            places = {}
            for exposure, row, column in zip(
                exposures, rows.tolist(), columns.tolist(), strict=True
            ):
                here, k = self._where.get(exposure.name, (None, 0))
                if here is part and 0 <= row < side and 0 <= column < side:
                    places[k] = row, column
            after, whole = part.kept_light(changes.get(part.stack.detector, {}), places)
            kept, added = kept + after, added + whole
        return kept / added

    def _changes(self, exposures: Sequence[Exposure]) -> dict[int, dict[int, NDArray[np.floating]]]:
        """Return how much brighter the images are than in the fit, by detector and number."""
        changes: dict[int, dict[int, NDArray[np.floating]]] = {}
        for exposure in exposures:
            if exposure.name in self._where:
                part, k = self._where[exposure.name]
                old = part.stack.frames[k].exposure
                height, width = old.image.shape
                row, column = old.row - exposure.row, old.column - exposure.column
                new = exposure.image[row : row + height, column : column + width]
                if not np.array_equal(new, old.image, equal_nan=True):
                    changes.setdefault(old.detector, {})[k] = new - old.image
        return changes


def magnitudes_lost(weight: NDArray[np.float64], empty: float) -> NDArray[np.float64]:
    """Return by how many magnitudes a planet must be brighter at each place than in empty sky.

    Parameters
    ----------
    weight
        1 / variance of the light of a point at each place.
    empty
        The same in empty sky.
    """
    with np.errstate(divide="ignore"):
        return 1.25 * np.log10(empty / weight)


def near_stars(stars: Stars, field: SquareField) -> Stars:
    """Return the stars whose light can fall into a field."""
    half = field.size / 2 + (MARGIN + 6) * STEP
    north, west = field.offsets(stars.ra, stars.dec)
    return stars[(np.abs(north) < half) & (np.abs(west) < half)]
