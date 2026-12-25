import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from faintpath.noise import middle_of_images, noise_of_images, noise_of_visits

SIDE = 30
OTHERS = np.arange(24) >= 6
VISITS = [np.arange(6, 12), np.arange(12, 18), np.arange(18, 24)]


def noise(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return what remains in 24 images of pure noise, times its weight, and the weight.

    Neighbouring places see nearly the same pixels, so their noise is alike.
    """
    rng = np.random.default_rng(seed)
    light = gaussian_filter(rng.normal(size=(24, SIDE, SIDE)), (0, 0.94, 0.94), mode="wrap")
    weight = np.broadcast_to(rng.uniform(50, 200, (24, 1, 1)), light.shape)
    return light / light.std() * np.sqrt(weight), weight.copy()


def test_pure_noise_is_not_more_than_noise():
    light, weight = noise()

    assert np.median(noise_of_images(light, weight, OTHERS)) < 1.05
    assert np.mean(noise_of_visits(light, weight, VISITS)) < 1.1


def test_a_place_where_more_remains_is_noticed_in_all_images():
    light, weight = noise()
    light[OTHERS, 5:16, 5:16] *= 4

    more = noise_of_images(light, weight, OTHERS)

    # 18 images show it, and learning begins with 10 that show nothing. 15 % more is still usual.
    assert more[0, 10, 10] == pytest.approx((18 * 16 + 10) / 28 / 1.15, rel=0.2)
    assert more[0, 25, 25] < 1.3


def test_a_bad_image_counts_less():
    light, weight = noise()
    light[[2, 15]] *= 3

    more = noise_of_images(light, weight, OTHERS)

    np.testing.assert_allclose(np.median(more[[2, 15]], axis=(1, 2)), 9, rtol=0.25)
    assert np.median(more[3]) < 1.1


def test_what_moves_in_the_searched_visit_changes_nothing():
    light, weight = noise()
    expected = noise_of_images(light, weight, OTHERS)
    light[~OTHERS, 5, 5] += 40 * np.sqrt(weight[~OTHERS, 5, 5])

    np.testing.assert_allclose(noise_of_images(light, weight, OTHERS), expected, rtol=0.01)


def test_an_error_of_a_whole_visit_is_noticed():
    light, weight = noise()
    light[VISITS[1], 5:16, 5:16] += 3 * np.sqrt(weight[VISITS[1], 5:16, 5:16])

    more = noise_of_visits(light, weight, VISITS)

    # The squares of noise of three visits are 0.93 in the middle, and 0.6 is expected.
    beyond = 3**2 * 6 * 2 / 3 / (0.93 / 0.6)
    assert more[10, 10] == pytest.approx((beyond + 2) / (2 + 2) / 1.4, rel=0.1)
    assert more[25, 25] < 1.5


def test_one_other_visit_says_nothing_about_visits():
    light, weight = noise()

    np.testing.assert_array_equal(noise_of_visits(light, weight, VISITS[:1]), 1)


def test_places_that_are_not_shown_have_no_middle():
    values = np.array([[1.0, 5.0, 7.0], [3.0, 6.0, 8.0], [9.0, 100.0, 9.0]])
    seen = np.array([[True, True, False], [True, True, False], [True, False, False]])

    np.testing.assert_array_equal(middle_of_images(values, seen), [3, 5.5, 0])
