"""Fit many images at once with a sum of simple parts.

Every part turns its numbers into light in the pixels, and knows beforehand how large its numbers
usually are. The best numbers of all parts together solve one large system of linear equations. It
has up to 100,000 unknowns, so it is never written down: the method of conjugate gradients only
needs to know what the parts do with a set of numbers.
"""

from collections.abc import Sequence
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_matrix

type Values = NDArray[np.floating]


class Block(Protocol):
    """One part of a model."""

    size: int

    def light(self, numbers: Values) -> Values:
        """Return the light in every pixel."""
        ...

    def back(self, pixels: Values) -> Values:
        """Return the sum of the pixels, each multiplied by what a number adds to it."""
        ...

    def pull(self, numbers: Values) -> Values:
        """Multiply the numbers by the inverse of their usual covariance."""
        ...

    def prepare(self, weights: Values) -> None:
        """Learn how much each pixel counts."""
        ...

    def alone(self, right: Values) -> Values:
        """Solve the equations for each point or image as if there were no others."""
        ...


def squares(matrix: csc_matrix, weights: Values, images: int) -> Values:
    """Return the sum of weight times share² for every image and point."""
    weights = weights.astype(np.float32)
    points = matrix.shape[1] // images
    found = np.empty((images, points), np.float32)
    for k in range(images):  # one after the other, so that no second large matrix is needed
        limits = matrix.indptr[k * points : (k + 1) * points + 1]
        own = slice(limits[0], limits[-1])
        parts = matrix.data[own] ** 2, matrix.indices[own], limits - limits[0]
        found[k] = csc_matrix(parts, shape=(matrix.shape[0], points)).T @ weights
    return found


class Spectra:
    """Points of light that are the same in all images, each with a smooth spectrum."""

    def __init__(self, shares: csc_matrix, bumps: Values, stiffness: Values) -> None:
        """Describe the points.

        Parameters
        ----------
        shares
            Share of the light in each pixel (row) for each point in each image (column). All
            points of the first image come first.
        bumps
            How much each number of a spectrum counts, by image and point.
        stiffness
            Inverse of the usual covariance of the numbers, for each point.
        """
        self.shares, self.bumps, self.stiffness = shares, bumps, stiffness
        self.images, self.points, self.numbers = bumps.shape
        self.size = self.points * self.numbers

    def amounts(self, numbers: Values) -> Values:
        """Return the light of every point in every image."""
        return np.einsum("ipn,pn->ip", self.bumps, numbers.reshape(self.points, self.numbers))

    def light(self, numbers: Values) -> Values:
        """Return the light in every pixel."""
        return self.shares @ self.amounts(numbers).ravel().astype(np.float32)

    def back(self, pixels: Values) -> Values:
        """Return the sum of the pixels, each multiplied by what a number adds to it."""
        light = (self.shares.T @ pixels).reshape(self.images, self.points)
        return np.einsum("ipn,ip->pn", self.bumps, light).ravel()

    def pull(self, numbers: Values) -> Values:
        """Multiply the numbers by the inverse of their usual covariance."""
        numbers = numbers.reshape(self.points, self.numbers)
        return np.einsum("pmn,pn->pm", self.stiffness, numbers).ravel()

    def prepare(self, weights: Values) -> None:
        """Learn how much each pixel counts."""
        power = squares(self.shares, weights, self.images)
        own = np.einsum("ipm,ipn->pmn", self.bumps * power[..., None], self.bumps)
        self._inverse = np.linalg.inv(own.astype(float) + self.stiffness)

    def alone(self, right: Values) -> Values:
        """Solve the equations for each point as if there were no others."""
        right = right.reshape(self.points, self.numbers)
        return np.einsum("pmn,pn->pm", self._inverse, right).ravel()

    def some(self, points: NDArray[np.intp]) -> Self:
        """Return the same for some of the points."""
        columns = _columns(self.images, self.points, points)
        part = self.shares[:, columns], self.bumps[:, points], self.stiffness[points]
        return type(self)(*part)


class Changes:
    """A number for each point in each image, for example how much brighter it is there."""

    def __init__(self, shares: csc_matrix, usual: Values) -> None:
        """Take what a number adds to the pixels, and its usual size by image and point."""
        self.shares, self.usual = shares, usual
        self.images, self.points = usual.shape
        self.size = usual.size
        self._pull = 1 / usual.ravel() ** 2

    def light(self, numbers: Values) -> Values:
        """Return the light in every pixel."""
        return self.shares @ numbers.astype(np.float32)

    def back(self, pixels: Values) -> Values:
        """Return the sum of the pixels, each multiplied by what a number adds to it."""
        return self.shares.T @ pixels

    def pull(self, numbers: Values) -> Values:
        """Multiply the numbers by the inverse of their usual covariance."""
        return numbers * self._pull

    def prepare(self, weights: Values) -> None:
        """Learn how much each pixel counts."""
        self._inverse = 1 / (squares(self.shares, weights, self.images).ravel() + self._pull)

    def alone(self, right: Values) -> Values:
        """Solve the equations for each number as if there were no others."""
        return right * self._inverse

    def some(self, points: NDArray[np.intp]) -> Self:
        """Return the same for some of the points."""
        columns = _columns(self.images, self.points, points)
        return type(self)(self.shares[:, columns], self.usual[:, points])


class Waves:
    """Light that covers a whole image, as a sum of given pictures. Every image has its own."""

    def __init__(self, pictures: Sequence[NDArray[np.float32]], free: int, usual: float) -> None:
        """Take the pictures.

        Parameters
        ----------
        pictures
            For each image one column of pixels for each number.
        free
            How many of the first numbers of an image can have any size.
        usual
            Usual size of the others.
        """
        self.pictures = pictures
        self._pixels = _slices([len(one) for one in pictures])
        self._numbers = _slices([one.shape[1] for one in pictures])
        self.size = self._numbers[-1].stop
        self._pull = np.full(self.size, 1 / usual**2)
        for own in self._numbers:
            self._pull[own.start : own.start + free] = 0

    def light(self, numbers: Values) -> Values:
        """Return the light in every pixel."""
        numbers = numbers.astype(np.float32)
        each = zip(self.pictures, self._numbers, strict=True)
        return np.concatenate([one @ numbers[own] for one, own in each])

    def back(self, pixels: Values) -> Values:
        """Return the sum of the pixels, each multiplied by what a number adds to it."""
        each = zip(self.pictures, self._pixels, strict=True)
        return np.concatenate([one.T @ pixels[own] for one, own in each])

    def pull(self, numbers: Values) -> Values:
        """Multiply the numbers by the inverse of their usual covariance."""
        return numbers * self._pull

    def prepare(self, weights: Values) -> None:
        """Learn how much each pixel counts."""
        # An image without a usable pixel gets a level of 0.
        self._inverse = [
            np.linalg.pinv(
                (one.T @ (one * weights[pixels, None])).astype(float) + np.diag(self._pull[own]),
                hermitian=True,
            )
            for one, pixels, own in zip(self.pictures, self._pixels, self._numbers, strict=True)
        ]

    def alone(self, right: Values) -> Values:
        """Solve the equations for each image as if there were no others."""
        each = zip(self._inverse, self._numbers, strict=True)
        return np.concatenate([inverse @ right[own] for inverse, own in each])


class Model:
    """The sum of some blocks."""

    def __init__(self, blocks: Sequence[Block]) -> None:
        """Put the numbers of all blocks into one list."""
        self.blocks = blocks
        self.parts = _slices([block.size for block in blocks])
        self.size = self.parts[-1].stop

    def light(self, numbers: Values, without: Sequence[int] = ()) -> Values:
        """Return the light in every pixel, if wanted without some of the blocks."""
        each = enumerate(zip(self.blocks, self.parts, strict=True))
        lights = [block.light(numbers[own]) for k, (block, own) in each if k not in without]
        return np.sum(lights, axis=0)

    def back(self, pixels: Values) -> Values:
        """Return the sum of the pixels, each multiplied by what a number adds to it."""
        pixels = pixels.astype(np.float32)
        return np.concatenate([block.back(pixels) for block in self.blocks])

    def prepare(self, weights: Values) -> None:
        """Learn how much each pixel counts: 1 / variance, or 0."""
        self._weights = weights
        for block in self.blocks:
            block.prepare(weights)

    def solve(
        self, right: Values, start: Values | None = None, rounds: int = 200, precision: float = 1e-3
    ) -> Values:
        """Return the best numbers.

        Parameters
        ----------
        right
            The result of `back` for the pixels times their weights.
        start
            Numbers that are nearly right, if they are known.
        rounds
            Most repetitions. Usually 10 to 100 are enough, but not around a large galaxy.
        precision
            Stop when the error is this share of what it was for the start with zeros.
        """
        numbers = np.zeros(self.size) if start is None else start
        rest = right.copy() if start is None else right - self._equations(start)
        step = self._each("alone", rest)
        way, size = step, rest @ step
        enough = precision**2 * (right @ self._each("alone", right))
        for _ in range(rounds):
            if size <= enough:
                break
            change = self._equations(way)
            length = size / (way @ change)
            numbers = numbers + length * way
            rest -= length * change
            step = self._each("alone", rest)
            before, size = size, rest @ step
            way = step + size / before * way
        return numbers

    def _equations(self, numbers: Values) -> Values:
        return self.back(self._weights * self.light(numbers)) + self._each("pull", numbers)

    def _each(self, what: str, numbers: Values) -> Values:
        each = zip(self.blocks, self.parts, strict=True)
        return np.concatenate([getattr(block, what)(numbers[own]) for block, own in each])


def _slices(lengths: Sequence[int]) -> list[slice]:
    """Return where parts with these lengths are if they follow each other."""
    ends = np.cumsum(lengths).tolist()
    return [slice(a, b) for a, b in zip([0, *ends], ends, strict=False)]


def _columns(images: int, points: int, chosen: NDArray[np.intp]) -> NDArray[np.intp]:
    return (np.arange(images)[:, None] * points + chosen).ravel()
