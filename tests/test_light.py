from dataclasses import replace

import numpy as np
import pytest
from conftest import photo
from test_shapes import NONE, table

from faintpath import light as module
from faintpath.field import Piece
from faintpath.flags import Flag
from faintpath.light import GROWTH, NOISE_FACTOR, SCATTER, measure
from faintpath.shapes import WINDOW, StarShapes

SHAPES = StarShapes(table(0.6, 0.7), NONE, scale=0.98)
EMPTY = photo(60300, 1)
GLOW = 0.2
QUIET = 1e-4
"""Variance of a pixel without any light."""
AREA = 6.15**2
UNIT = 23.504
"""1 MJy/sr on one square arcsecond in µJy: 1e12 times (pi / 648000)^2."""


@pytest.fixture(autouse=True)
def waves(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every pixel a wavelength that tells its row and column."""

    def exact(exposure):
        rows, columns = np.indices(exposure.image.shape)
        return np.stack([1 + rows / 1000, columns / 1000], axis=-1).astype(np.float32)

    monkeypatch.setattr(module, "exact_wavelengths", exact)


def grid(step: int = 10) -> np.ndarray:
    """Return places far from each other, everywhere inside their pixels."""
    rows, columns = np.meshgrid(*2 * [np.arange(8, 142, step)], indexing="ij")
    places = np.stack([rows.ravel(), columns.ravel()], axis=-1)
    return places + np.random.default_rng(3).uniform(-0.5, 0.5, places.shape)


def piece(places: np.ndarray, amount: np.ndarray, seed: int, sky: float = 0.0) -> Piece:
    """Return an image with stars, with noise as in NASA's images.

    The noise layer is calculated from the brightness that was measured, not from the true one.
    """
    true = np.full(EMPTY.image.shape, sky)
    corner = np.array([EMPTY.row, EMPTY.column])
    middle = np.rint(places).astype(int)
    for (row, column), share, light in zip(
        middle, SHAPES.shares(places + corner), amount, strict=True
    ):
        true[np.ix_(row + WINDOW, column + WINDOW)] += light * share
    growth = GROWTH[EMPTY.detector]
    noise = np.random.default_rng(seed).normal(size=true.shape)
    seen = true + noise * np.sqrt(QUIET + growth * np.maximum(true, 0))
    exposure = replace(
        EMPTY,
        image=(seen + GLOW).astype(np.float32),
        variance=(QUIET + growth * seen).astype(np.float32),
    )
    return Piece(exposure, np.full(seen.shape, GLOW, np.float32), 0.0)


def test_bright_stars_have_their_true_brightness():
    places = grid()
    amount = np.geomspace(100, 3000, len(places))  # 0.3 % photon noise and less

    light = measure(piece(places, amount, 4), places, SHAPES)

    away = light.brightness / (amount * AREA * UNIT) - 1
    assert np.abs(away).max() < 0.02
    assert np.median(away) == pytest.approx(0, abs=0.001)
    assert np.median(light.quality) == pytest.approx(1, abs=0.1)
    np.testing.assert_allclose(light.seen, 1, atol=1e-3)
    np.testing.assert_allclose(light.wavelength, 1 + np.rint(places[:, 0]) / 1000)
    np.testing.assert_allclose(light.band, np.rint(places[:, 1]) / 1000, atol=1e-6)


@pytest.mark.parametrize("amount", [0.0, 0.02, 30.0])
def test_errors_are_honest_and_nothing_pulls_faint_light_down(amount: float):
    places, off = grid(8), []
    for seed in range(20):
        light = measure(piece(places, np.full(len(places), amount), seed), places, SHAPES)
        noise = light.noise / NOISE_FACTOR[EMPTY.detector]
        off.append((light.brightness - amount * AREA * UNIT) / noise)
    off = np.concatenate(off)

    assert np.mean(off) == pytest.approx(0, abs=0.045)  # 3 sigma of 5780 lights
    assert np.std(off) == pytest.approx(1, abs=0.035)
    assert np.mean(np.abs(off) < 1) == pytest.approx(0.683, abs=0.02)


def test_the_sky_around_a_star_is_not_part_of_it():
    places = grid()

    light = measure(piece(places, np.full(len(places), 2.0), 5, sky=0.05), places, SHAPES)

    assert np.median(light.sky) == pytest.approx(0.05, abs=0.001)
    assert np.median(light.brightness) == pytest.approx(2 * AREA * UNIT, rel=0.005)


def test_bright_stars_get_the_scatter_that_was_measured():
    places = grid()

    light = measure(piece(places, np.full(len(places), 100.0), 6), places, SHAPES)

    np.testing.assert_allclose(
        light.error, np.hypot(light.noise, SCATTER[EMPTY.detector] * light.brightness)
    )


def test_bad_pixels_and_edges():
    place = np.array([[60.2, 70.3]])
    there = piece(place, np.array([50.0]), 7)

    def flagged(*pixels: tuple[int, int]) -> Piece:
        flags = there.exposure.flags.copy()
        flags[tuple(np.array(pixels).T)] = Flag.HOT
        return replace(there, exposure=replace(there.exposure, flags=flags))

    whole = measure(there, place, SHAPES)
    beside = measure(flagged((60, 71)), place, SHAPES)
    middle = measure(flagged((60, 70)), place, SHAPES)
    around = measure(flagged((59, 70), (61, 70), (60, 69), (60, 71)), place, SHAPES)

    assert 0.6 < beside.seen[0] < 0.9
    assert beside.brightness[0] == pytest.approx(whole.brightness[0], rel=0.02)
    assert beside.noise[0] > whole.noise[0]
    assert np.isnan(middle.brightness[0])
    assert np.isnan([around.brightness[0], around.noise[0], around.error[0]]).all()
    assert around.seen[0] < 0.6


def test_places_near_and_beyond_the_edge():
    places = np.array([[0.0, 70.0], [-0.4, -0.4], [-5.0, 70.0], [150.4, 150.4], [75.0, 75.0]])

    light = measure(piece(places[4:], np.array([1.0]), 8), places, SHAPES)

    assert np.isfinite(light.brightness).tolist() == [True, False, False, False, True]
    assert light.seen[2] == 0


def test_no_places_and_the_scale_of_magnitudes():
    light = measure(piece(grid(), np.zeros(len(grid())), 9), grid(), SHAPES)

    assert len(measure(piece(grid(), np.zeros(len(grid())), 9), np.empty((0, 2)), SHAPES)) == 0
    assert np.isnan(replace(light, brightness=np.array([0.0, -1.0])).magnitude).all()
    assert replace(light, brightness=np.array([3631e6])).magnitude == pytest.approx(0, abs=0.001)
    assert len(light[light.brightness > 0]) == np.sum(light.brightness > 0)


def test_shapes_are_loaded_for_the_detector_of_the_image(monkeypatch: pytest.MonkeyPatch):
    asked = []
    monkeypatch.setattr(StarShapes, "of", lambda exposure: asked.append(exposure) or SHAPES)
    there = piece(grid(), np.ones(len(grid())), 10)

    light = measure(there, grid())

    assert asked == [there.exposure]
    np.testing.assert_array_equal(light.noise, measure(there, grid(), SHAPES).noise)
