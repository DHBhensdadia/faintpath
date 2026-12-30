from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from faintpath.calibration import ShapeTable
from faintpath.shapes import WINDOW, StarShapes, corrections

STEPS = np.arange(-16, 17) / 5
NONE = np.zeros((33, 33))


def bell(rows: np.ndarray, columns: np.ndarray, width: float = 0.7) -> np.ndarray:
    """Return the share of a pixel for a star that is longer in rows and sits beside its place."""
    return np.exp(
        -((rows - 0.3) ** 2) / (2 * (1.2 * width) ** 2) - (columns + 0.1) ** 2 / (2 * width**2)
    ) / (2 * np.pi * 1.2 * width**2)


def table(*widths: float) -> ShapeTable:
    """Return shapes for zones that lie above each other, each with its own width."""
    row = [bell(STEPS[:, None], STEPS, width) / 25 for width in widths]
    return ShapeTable(
        rows=np.arange(50.0, 100 * len(widths), 100),
        columns=np.array([50.0, 150.0]),
        shapes=np.array([[shape, shape] for shape in row]),
    )


def test_shares_follow_the_place_inside_the_pixel():
    places = np.random.default_rng(1).uniform(20, 180, (200, 2))

    shares = StarShapes(table(0.7, 0.7), NONE).shares(places)

    rows, columns = (
        WINDOW + np.rint(place)[:, None] - place[:, None] for place in (places[:, 0], places[:, 1])
    )
    expected = bell(rows[:, :, None], columns[:, None, :])
    expected /= expected.sum(axis=(1, 2), keepdims=True)
    known = (np.abs(rows)[:, :, None] < 3.2) & (np.abs(columns)[:, None, :] < 3.2)
    np.testing.assert_allclose(shares[known], expected[known], atol=2e-4)


def test_shapes_change_smoothly_from_zone_to_zone():
    shapes = StarShapes(table(0.6, 0.9), NONE)

    first, quarter, last, before, after = shapes.shares(
        np.array([[50.0, 99], [75, 99], [150, 99], [3, 99], [400, 99]])
    )

    np.testing.assert_allclose(quarter, 0.75 * first + 0.25 * last, atol=1e-3)
    np.testing.assert_allclose(before, first, atol=1e-12)
    np.testing.assert_allclose(after, last, atol=1e-12)


def test_the_correction_is_added_and_the_scale_kept():
    middle = np.array([[100.0, 100.0]])
    rounder = bell(STEPS[:, None], STEPS, 0.8) - bell(STEPS[:, None], STEPS, 0.7)

    corrected = StarShapes(table(0.7, 0.7), rounder, scale=0.98).shares(middle)

    expected = StarShapes(table(0.8, 0.8), NONE).shares(middle)
    np.testing.assert_allclose(corrected, 0.98 * expected, atol=1e-6)
    assert corrected.sum() == pytest.approx(0.98)


def test_a_pixel_counts_less_light_near_its_edge():
    sensitivity = np.array([0.02, 0, 0.01, 0, 0, 0, 0])
    middle, edge = np.array([[100.0, 100.0]]), np.array([[100.499, 100.0]])

    shapes = StarShapes(table(0.7, 0.7), NONE, 0.98, sensitivity)

    assert shapes.shares(middle).sum() == pytest.approx(0.98 * 1.03)
    assert shapes.shares(edge).sum() == pytest.approx(0.98 * 0.99, abs=1e-4)
    everywhere = np.random.default_rng(4).uniform(50, 150, (20000, 2))
    assert shapes.shares(everywhere).sum(axis=(1, 2)).mean() == pytest.approx(0.98, abs=5e-4)


def test_many_places_and_none_at_all():
    shapes = StarShapes(table(0.7, 0.8), NONE)
    places = np.random.default_rng(2).uniform(20, 180, (4100, 2))

    shares = shapes.shares(places)

    assert shapes.shares(places[:0]).shape == (0, 7, 7)
    np.testing.assert_array_equal(shares[4050:], shapes.shares(places[4050:]))


def test_one_shape_for_a_small_field():
    shapes = StarShapes(table(0.6, 0.9), NONE, 0.98, np.array([0.02, 0, 0.01, 0, 0, 0, 0]))
    edges = np.array([[99.5, 100.5], [100.5, 98.5], [99.5 + 1e-12, 100], [100, 100]])
    places = np.concatenate([edges, np.random.default_rng(5).uniform(98, 102, (3000, 2))])

    alike = shapes.at(np.array([100.0, 100.0])).shares(places)

    # The width changes a little from place to place, which the one shape does not know.
    alone = np.array([shapes.at(place).shares(place[None])[0] for place in places[:200]])
    np.testing.assert_allclose(alike, shapes.shares(places), atol=5e-3)
    np.testing.assert_allclose(alone, shapes.shares(places[:200]), atol=1e-3)
    assert shapes.at(places[0]).shares(places[:0]).shape == (0, 7, 7)


def test_changes_for_a_shift():
    shapes = StarShapes(table(0.7, 0.7), NONE, 0.98)
    places = np.random.default_rng(6).uniform(99.6, 100.4, (100, 2))

    share, down, right = shapes.changes(places)[:3]

    np.testing.assert_array_equal(share, shapes.shares(places))
    for change, step in ((down, [0.02, 0]), (right, [0, 0.02])):
        measured = (shapes.shares(places + step) - shapes.shares(places - step)) / 0.04
        np.testing.assert_allclose(change, measured, atol=2e-3)


def test_changes_for_a_smear():
    shapes = StarShapes(table(0.7, 0.7), NONE)
    places = np.random.default_rng(7).uniform(99.7, 100.3, (100, 2))
    share, *_, taller, wider, diagonal, _ = shapes.changes(places)
    step = 0.1  # a star that shows half of its light on each side has a variance of step²

    def smeared(down: float, right: float) -> np.ndarray:
        away = step * np.array([down, right])
        return (shapes.shares(places + away) + shapes.shares(places - away)) / 2 - share

    np.testing.assert_allclose(taller * step**2, smeared(1, 0), atol=2e-4)
    np.testing.assert_allclose(wider * step**2, smeared(0, 1), atol=2e-4)
    both = (taller + wider + diagonal) * step**2  # the covariance is step² too
    np.testing.assert_allclose(both, smeared(1, 1), atol=2e-4)
    assert np.abs(smeared(1, 1)).max() > 3e-3


def test_a_strong_smear_needs_its_fourth_moment():
    shapes = StarShapes(table(0.6, 0.6), NONE)
    places = np.random.default_rng(8).uniform(99.95, 100.05, (100, 2))
    share, *_, wider, _, fourth = shapes.changes(places)
    variance = 0.06
    # Three stars side by side have the same first five moments as a normal distribution.
    away = np.array([0, np.sqrt(3 * variance)])
    sides = shapes.shares(places + away) + shapes.shares(places - away)
    smeared = sides / 6 + 2 / 3 * shapes.shares(places)

    simple = share + variance * wider
    exact = simple + 3 * variance**2 * fourth

    assert np.abs(simple - smeared).max() > 3.5e-3
    np.testing.assert_allclose(exact, smeared, atol=8e-4)


def test_every_detector_has_a_small_correction():
    known = corrections()

    assert sorted(known) == [1, 2, 3, 4, 5, 6]
    for correction, scale, sensitivity in known.values():
        assert correction.shape == (33, 33)
        assert 0.005 < np.abs(correction).max() < 0.05
        assert abs(correction.mean()) < 1e-4  # it moves light and adds none
        assert 0.96 < scale < 1.03
        assert np.abs(sensitivity).max() < 0.03
    # NASA's shapes are most clearly too wide in the detectors 1, 2 and 4.
    assert min(known[detector][0][16, 16] for detector in (1, 2, 4)) > 0.01


def test_the_shapes_are_read_once_for_each_detector(monkeypatch: pytest.MonkeyPatch):
    asked = []
    monkeypatch.setattr(StarShapes, "of", lambda exposure: asked.append(exposure) or len(asked))
    images: list[Any] = [SimpleNamespace(detector=detector) for detector in (2, 5, 2, 2, 5)]

    assert StarShapes.by_detector(images) == {2: 1, 5: 2}
    assert len(asked) == 2
    assert asked[0] is images[0]
    assert asked[1] is images[1]
    assert StarShapes.by_detector([]) == {}
