"""Predict what every image would look like if nothing moved.

All images of a detector are explained together, in their original pixels, by

- the stars of Gaia, each with a smooth spectrum, and small changes from image to image,
- a raster of unknown faint light, for the many galaxies and red stars that Gaia does not know,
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
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation, gaussian_filter, minimum_filter
from scipy.sparse import csc_matrix

from faintpath.blocks import Changes, Model, Spectra, Waves, squares
from faintpath.exposure import Exposure
from faintpath.field import Piece
from faintpath.glow import glow_waves
from faintpath.light import TO_MICROJANSKY
from faintpath.spectra import Curves
from faintpath.square import SquareField
from faintpath.stack import MARGIN, PIXEL, Stack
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
EXACT = 3e-4
"""Error of the solver if stars alone do not explain the images, as a share of all light. There is
so much light that the usual share would be more than the noise."""
OTHERS = 3
"""Images of other visits that a detector needs."""

GIVE = 2.0
"""How much more unknown light is allowed at a place than was seen there in other visits."""
NEAR = 5
"""Pixels around a place whose light can reach it."""
AROUND = 0.8
"""Width in pixels over which places learn from their neighbours."""
FEW = 10.0
"""The learned noise begins with this many images that only show noise."""
USUAL_REST = 1.15
"""Learned noise below this level is not significant."""
MOST_REST = 30.0
"""A place in one image counts at most like one with this signal in σ ..."""
MOST_TIMES = 10.0
"""... or this many times more than the usual image of the same place, if that is more."""
FEW_VISITS = 2.0
"""The learned noise of whole visits begins with this many visits that only show noise."""
USUAL_VISIT = 1.4
"""Learned noise of whole visits below this level is not significant."""
MIDDLE = 0.455
"""Half of all squares of pure noise are below this value, in σ²."""
MIDDLE_AROUND = 0.6
"""The same for averages of a place and its neighbours in a few visits."""
MOST = 4.0
"""Most signal in σ that one image may add at one place. Cosmic rays and streaks go far beyond."""
ENOUGH = 0.02
"""A place needs this share of the usual weight to count as seen."""
WHOLE = 0.2
"""A place needs this share of the usual weight of a visit to say something about it."""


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
            self._smear_stars()
            self._fit()
        self.cells = self._raster_of_cells()
        """The unknown light."""
        self._fit(self.cells)
        if not clear:
            self._smear_stars()
            self._fit(self.cells, EXACT)
        self._learn_noise()
        # They fill much memory, and the search does not need them.
        del self._sharp, self._star_changes, self._halos, self._glow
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
        image = self.stack.of_image(np.arange(len(self.stack), dtype=np.int32))[self._sharp.indices]
        light = self._sharp.data.copy()
        ways = [self._sharp, *self._star_changes]
        for way, amounts in zip(ways, self.condition.T.astype(np.float32), strict=True):
            light += amounts[image] * way.data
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

    def _raster_of_cells(self) -> Spectra:
        """Return points at all places of the raster, with as much light as other visits show."""
        stack = self.stack
        ra, dec = (np.repeat(part.reshape(-1, 1), len(stack), axis=1) for part in stack.sky)
        places = stack.places(ra, dec)
        shares = (
            stack.shapes.shares(p + f.corner, shape_at=p.mean(0) + f.corner)[None]
            for f, p in zip(stack.frames, places, strict=True)
        )
        matrix = stack.spread(places, shares)[0]
        table = stack.frames[0].exposure.wavelengths[..., 0]
        curves = Curves(float(table.min()), float(table.max()), CELL_NUMBERS)
        waves = np.array([f.nearest(p) for f, p in zip(stack.frames, places, strict=True)])
        stiffness = curves.stiffness(broad=CELL_COLOUR, fine=0)
        size = self._unknown_light(matrix)
        return Spectra(matrix, curves.bumps(waves), stiffness / size[:, None, None])

    def _unknown_light(self, cells: csc_matrix) -> NDArray[np.float64]:
        """Return the usual square of the light at each place, seen in other visits."""
        stack = self.stack
        # Every pixel counts, also those that no star explains. They may show a galaxy.
        light, weight = self._in_images(cells, np.where(stack.good, 1 / self.variance, 0))
        light, weight = _agreeing(light[~stack.searched], weight[~stack.searched])
        middle = self._inner()
        usual = weight[middle][weight[middle] > 0]
        if not len(usual):
            raise ValueError("no other visit shows the field")
        weight = np.maximum(weight, 0.05 * np.median(usual))
        light = light / weight
        away = np.abs(light[middle] - np.median(light[middle]))
        beyond = (1.4826 * np.median(away)) ** 2 - np.median(1 / weight[middle])
        everywhere = max(beyond / self._overlap(cells), (0.05 * stack.noise) ** 2)
        here = self._around(light**2 - 1 / weight) - 1 / weight
        return everywhere + GIVE * np.maximum(here, 0)

    def _overlap(self, cells: csc_matrix) -> float:
        """Return how many times a place shows the unknown light, because it also sees neighbours.

        This is nearly the same everywhere, so one place is enough. An image may show only a part
        of the field, so we take the first one that shows a place with all of its neighbours.
        """
        stack, side = self.stack, self.stack.side
        shown = squares(cells, np.ones(cells.shape[0]), len(stack)).reshape(-1, side, side) > 0
        whole = minimum_filter(shown, (1, 2 * NEAR + 1, 2 * NEAR + 1), mode="constant", cval=0)
        numbers = np.flatnonzero(whole.any(axis=(1, 2)))
        if not len(numbers):
            raise ValueError("every image shows only a small part of the field")
        image = numbers[np.argmin(np.abs(numbers - len(stack) // 2))]
        away = np.hypot(*(np.indices((side, side)) - side // 2))
        centre = int(np.argmin(np.where(whole[image], away, np.inf)))
        near = np.arange(-NEAR, NEAR + 1)
        block = image * side**2 + centre + (near[:, None] * side + near).ravel()
        both = (cells[:, block].T @ cells[:, [block[len(block) // 2]]]).toarray().ravel()
        return float(np.sum((both / both[len(both) // 2]) ** 2))

    def _inner(self) -> NDArray[np.intp]:
        """Return the numbers of the places inside of the field."""
        side = self.stack.side
        numbers = np.arange(side**2).reshape(side, side)
        return numbers[MARGIN : side - MARGIN, MARGIN : side - MARGIN].ravel()

    def _fit(self, cells: Spectra | None = None, precision: float = 1e-3) -> None:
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
        light, weight = self._in_images(self.cells.shares, self._sure)
        seen = weight > ENOUGH * np.median(weight)
        light, weight = np.where(seen, light, 0), np.where(seen, weight, 0)
        if not seen[np.ix_(stack.searched, self._inner())].any():
            raise ValueError("the searched visit does not show the field")
        factor = self._noise_of_images(light, weight)
        self.factor = factor * self._noise_of_visits(light / factor, weight / factor)
        self.weight = weight / self.factor

    def _in_images(
        self, cells: csc_matrix, weights: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the light that remains at each place of each image, times its weight, and it."""
        images = len(self.stack)
        light = (cells.T @ (weights * self.rest).astype(np.float32)).reshape(images, -1)
        return light.astype(float), squares(cells, weights, images).astype(float)

    def _noise_of_images(
        self, light: NDArray[np.float64], weight: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return how much larger the variance of single images is, for each of them and place."""
        seen, others = weight > 0, ~self.stack.searched
        square = light**2 / np.where(seen, weight, 1)
        # Some images are worse than others, for example because of their glow.
        width = np.array(
            [np.median(s[k]) if k.any() else 0 for s, k in zip(square, seen, strict=True)]
        )
        factor = np.maximum(1, width / np.median(width[width > 0]))[:, None] * np.ones_like(weight)
        found, seen = (square / factor)[others], seen[others]
        most = np.maximum(MOST_REST**2, MOST_TIMES / MIDDLE * _middle_of_images(found, seen))
        rest, count = self._around(np.minimum(found, most).sum(0)), self._around(seen.sum(0))
        more = np.maximum(1, (rest + FEW) / (count + FEW) / USUAL_REST)
        usual = np.median((found / more)[seen])
        return factor * more * max(1, usual / MIDDLE)

    def _noise_of_visits(
        self, light: NDArray[np.float64], weight: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return how much larger the variance of a whole visit is than its images say.

        An error beside a star is often the same in all images of a visit. Then it does not get
        smaller if they are added up. We compare the other visits only with each other: if the
        model explains a part of a planet as fixed light, all of them become darker together, and
        the planet would hide itself.
        """
        times = np.array([frame.exposure.mjd for frame in self.stack.frames])
        sums = []
        for images in visits(times):
            if not self.stack.searched[images].any():
                most = MOST * np.sqrt(weight[images])
                own = np.clip(light[images], -most, most).sum(0), weight[images].sum(0)
                shown = own[1] > WHOLE * np.median(own[1][own[1] > 0]) if own[1].any() else False
                sums.append(np.where(shown, own, 0))
        light, weight = np.stack(sums, axis=1)
        middle = light.sum(0) / np.maximum(weight.sum(0), 1e-9)
        rest = (light - middle * weight) ** 2 / np.where(weight > 0, weight, 1)
        rest, count = self._around(rest.sum(0)), self._around((weight > 0).sum(0) - 1.0)
        known = count > 0.5
        if not known.any():
            return np.ones_like(rest)
        usual = np.median(rest[known] / count[known]) / MIDDLE_AROUND
        count = np.maximum(count, 0)
        return np.maximum(
            1, (rest / max(1, usual) + FEW_VISITS) / (count + FEW_VISITS) / USUAL_VISIT
        )

    def _around(self, values: NDArray[np.floating]) -> NDArray[np.float64]:
        """Average the values of neighbouring places."""
        side = self.stack.side
        return gaussian_filter(values.reshape(side, side).astype(float), AROUND).ravel()

    def remaining(
        self, changes: Mapping[int, NDArray[np.floating]]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the light of a point at each place of the field that the model did not expect.

        Parameters
        ----------
        changes
            How much the pixels of some images are brighter now than in the fit, by the number of
            the image.

        Returns
        -------
        light
            The light times its weight, for each image of the searched visit.
        weight
            1 / variance of the light.
        """
        change = self._in_pixels(changes)
        return self._at_places(self._refit(change)) if change.any() else self._calm

    def picture(self) -> SkyPicture:
        """Return the images of the searched visit, combined into one before and one after."""
        before, weight = self._at_places(self.stack.light, most=np.inf)
        after, _ = self._calm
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
        stack, middle = self.stack, self._inner()
        weight = np.zeros(len(middle))
        for k in np.flatnonzero(stack.searched).tolist():
            own = _part(self.cells.shares, k * stack.side**2, (k + 1) * stack.side**2)
            weight += squares(own, 1 / stack.quiet, 1)[0, middle]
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
        after, _ = self._at_places(self._refit(change), most=np.inf)
        whole, _ = self._at_places(self.rest + change, most=np.inf)
        before, _ = self._at_places(self.rest, most=np.inf)
        numbers = np.flatnonzero(self.stack.searched).tolist()
        path = [(k, *places[number]) for k, number in enumerate(numbers) if number in places]
        return (
            float(sum(after[place] - before[place] for place in path)),
            float(sum(whole[place] - before[place] for place in path)),
        )

    def _in_pixels(self, changes: Mapping[int, NDArray[np.floating]]) -> NDArray[np.float64]:
        """Return the changes of some images for the pixels of all images."""
        change = np.zeros(len(self.rest))
        for k, more in changes.items():
            pixels = self.stack.frames[k].pixels
            change[pixels] = np.where(self.stack.good[pixels], np.nan_to_num(more.ravel()), 0)
        return change

    def _at_places(
        self, light_of_pixels: NDArray[np.float64], most: float = MOST
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the light of a point at each place, times its weight, and the weight.

        One image adds at most a signal of `most` σ.
        """
        stack = self.stack
        weighted = (self._sure * light_of_pixels).astype(np.float32)
        middle, shares = self._inner(), self.cells.shares
        side = stack.side - 2 * MARGIN
        light, weight = [], []
        for k in np.flatnonzero(stack.searched).tolist():
            own = _part(shares, k * stack.side**2, (k + 1) * stack.side**2)
            sure = self.weight[k, middle]
            found = (own.T @ weighted)[middle] / self.factor[k, middle]
            if np.isfinite(most):
                found = np.clip(found, -most * np.sqrt(sure), most * np.sqrt(sure))
            light.append(found.reshape(side, side))
            weight.append(sure.reshape(side, side))
        return np.array(light), np.array(weight)

    def _refit(self, change: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return what remains if the light of some pixels changes. Only their places are fitted."""
        stack = self.stack
        new = self.rest + change
        touched = (np.abs(change) > 0.02 * np.sqrt(self.variance)).astype(np.float32)
        shape = stack.side, stack.side

        def reached(shares: csc_matrix) -> NDArray[np.float32]:
            return (abs(shares).T @ touched).reshape(len(stack), -1).max(axis=0)

        near = binary_dilation(reached(self.cells.shares).reshape(shape) > 0, iterations=2)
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
    middle, noise = _middle_of_images(own, seen), 1 / np.sqrt(np.where(seen, weight, 1))
    agree = seen & (np.abs(own - middle) < OUTLIER * noise + 0.5 * np.abs(middle))
    return np.where(agree, light, 0).sum(0), np.where(agree, weight, 0).sum(0)


def _middle_of_images(values: NDArray[np.float64], seen: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Return the median of all images that show a place, or 0 if there is none."""
    count = seen.sum(axis=0)
    order = np.sort(np.where(seen, values, np.inf), axis=0)
    low, high = (
        np.take_along_axis(order, np.maximum(place, 0)[None], axis=0)[0]
        for place in ((count - 1) // 2, count // 2)
    )
    return np.where(count > 0, (low + high) / 2, 0)


def _part(matrix: csc_matrix, first: int, end: int) -> csc_matrix:
    """Return some neighbouring columns of a matrix without copying them."""
    limits = matrix.indptr[first : end + 1]
    own = slice(limits[0], limits[-1])
    values = matrix.data[own], matrix.indices[own], limits - limits[0]
    return csc_matrix(values, shape=(matrix.shape[0], end - first), copy=False)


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

        with ThreadPoolExecutor(os.cpu_count()) as pool:
            found = dict(zip(sorted(by_detector), pool.map(one, sorted(by_detector)), strict=True))
        skipped = {k: reason for k, reason in found.items() if isinstance(reason, str)}
        parts = [part for part in found.values() if isinstance(part, DetectorSky)]
        if not parts:
            raise ValueError(f"no detector can be used: {skipped or 'there are no images'}")
        return cls(parts, skipped)

    def remaining(
        self, exposures: Sequence[Exposure]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the unexpected light at each place of the field, for images of the searched visit.

        The images may be brighter or darker now than in the fit, for example because a planet was
        planted. Images that do not show the field have the weight 0 everywhere.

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
            light, weight = part.remaining(changes.get(part.stack.detector, {}))
            numbers = np.flatnonzero(part.stack.searched).tolist()
            for k, one, sure in zip(numbers, light, weight, strict=True):
                found[part.stack.frames[k].exposure.name] = one, sure
        nothing = 2 * (np.zeros_like(light[0]),)
        both = [found.get(exposure.name, nothing) for exposure in exposures]
        return np.array([one for one, _ in both]), np.array([sure for _, sure in both])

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
        side = round(field.size / PIXEL)
        north, west = field.offsets(ra, dec)
        rows, columns = (np.rint(away / PIXEL).astype(int) + side // 2 for away in (north, west))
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


def near_stars(stars: Stars, field: SquareField) -> Stars:
    """Return the stars whose light can fall into a field."""
    half = field.size / 2 + (MARGIN + 3) * PIXEL
    north, west = field.offsets(stars.ra, stars.dec)
    return stars[(np.abs(north) < half) & (np.abs(west) < half)]
