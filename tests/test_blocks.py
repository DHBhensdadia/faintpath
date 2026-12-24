import numpy as np
import pytest
from scipy.sparse import csc_matrix, random_array

from faintpath.blocks import Changes, Model, Slopes, Spectra

IMAGES, POINTS, NUMBERS = 4, 6, 3
SHAPES = [(5, 8), (6, 7), (4, 9), (5, 5)]
PIXELS = sum(height * width for height, width in SHAPES)
RNG = np.random.default_rng(3)


def shares() -> csc_matrix:
    """Return shares of six points in four images. A point only shines in its own image."""
    matrix = random_array((PIXELS, IMAGES * POINTS), density=0.3, rng=RNG, dtype=np.float32)
    owner = np.repeat(np.arange(IMAGES), [height * width for height, width in SHAPES])
    column = np.repeat(np.arange(IMAGES), POINTS)
    return csc_matrix(matrix.toarray() * (owner[:, None] == column))


def blocks() -> tuple[Spectra, Changes, Slopes]:
    root = RNG.normal(size=(POINTS, NUMBERS, NUMBERS))
    stiffness = np.einsum("pij,pkj->pik", root, root) + np.eye(NUMBERS)
    bumps = RNG.uniform(0, 1, (IMAGES, POINTS, NUMBERS)).astype(np.float32)
    usual = RNG.uniform(0.5, 2, (IMAGES, POINTS))
    return Spectra(shares(), bumps, stiffness), Changes(shares(), usual), Slopes(SHAPES)


def dense(what, size: int) -> np.ndarray:
    """Return a linear function as a matrix."""
    return np.stack([what(row) for row in np.eye(size)], axis=1)


def test_light_and_back_belong_together():
    for block in blocks():
        light = dense(block.light, block.size)
        back = dense(lambda pixels, own=block: own.back(pixels.astype(np.float32)), PIXELS)
        assert light.shape == (PIXELS, block.size)
        np.testing.assert_allclose(back, light.T, atol=1e-6)


def test_the_solution_is_that_of_the_complete_equations():
    model = Model(blocks())
    weights = RNG.uniform(0, 2, PIXELS) * (RNG.random(PIXELS) > 0.1)
    pixels = RNG.normal(size=PIXELS)
    light, pull = dense(model.light, model.size), np.zeros((model.size, model.size))
    for block, own in zip(model.blocks, model.parts, strict=True):
        pull[own, own] = dense(block.pull, block.size)

    model.prepare(weights)
    right = model.back(weights * pixels)
    found = model.solve(right, rounds=200, precision=1e-7)

    expected = np.linalg.solve(light.T @ (light * weights[:, None]) + pull, right)
    np.testing.assert_allclose(found, expected, atol=1e-4)
    again = model.solve(right, start=found.copy(), rounds=1, precision=1e-3)
    np.testing.assert_array_equal(again, found)


def test_each_point_alone():
    pixels = RNG.normal(size=PIXELS).astype(np.float32)
    weights = np.ones(PIXELS)
    spectra, changes, _ = blocks()
    for block in (spectra.some(np.array([2])), changes.some(np.array([4]))):
        block.prepare(weights)
        right = block.back(pixels)
        model = Model([block])
        model.prepare(weights)

        np.testing.assert_allclose(
            block.alone(right), model.solve(right, rounds=50, precision=1e-8), atol=1e-5
        )


def test_some_points_give_the_same_light():
    chosen = np.array([1, 4, 5])
    spectra, changes, _ = blocks()
    numbers = RNG.normal(size=(POINTS, NUMBERS))
    only = np.where(np.isin(np.arange(POINTS), chosen)[:, None], numbers, 0)
    size = RNG.normal(size=(IMAGES, POINTS))
    only_size = np.where(np.isin(np.arange(POINTS), chosen), size, 0)

    part, part_of_changes = spectra.some(chosen), changes.some(chosen)

    np.testing.assert_allclose(
        part.light(numbers[chosen].ravel()), spectra.light(only.ravel()), atol=1e-5
    )
    np.testing.assert_allclose(
        part_of_changes.light(size[:, chosen].ravel()), changes.light(only_size.ravel()), atol=1e-5
    )
    np.testing.assert_allclose(
        part.pull(numbers[chosen].ravel()).reshape(3, -1),
        spectra.pull(numbers.ravel()).reshape(POINTS, -1)[chosen],
    )


def test_blocks_can_be_left_out():
    model = Model(blocks())
    numbers = RNG.normal(size=model.size)

    whole, rest = model.light(numbers), model.light(numbers, without=(1,))

    changes = model.blocks[1].light(numbers[model.parts[1]])
    np.testing.assert_allclose(whole - rest, changes, atol=1e-5)
    assert np.abs(changes).max() > 0.1


def test_an_image_without_pixels_gets_no_level():
    slopes = Slopes(SHAPES)
    weights = np.ones(PIXELS)
    weights[:40] = 0
    model = Model([slopes])

    model.prepare(weights)
    levels = model.solve(model.back(weights * 0.7), rounds=20)

    np.testing.assert_allclose(levels[:3], 0, atol=1e-9)
    np.testing.assert_allclose(levels[3::3], 0.7, rtol=1e-5)


def test_nothing_to_explain():
    model = Model(blocks())
    model.prepare(np.ones(PIXELS))

    assert not model.solve(np.zeros(model.size)).any()
    assert model.size == pytest.approx(POINTS * NUMBERS + IMAGES * POINTS + 3 * IMAGES)
