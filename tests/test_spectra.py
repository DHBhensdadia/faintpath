import numpy as np
import pytest

from faintpath.spectra import Curves


def test_the_bumps_share_every_wavelength():
    waves = np.linspace(0.75, 1.1, 50).reshape(5, 10)

    bumps = Curves(0.75, 1.1, 9).bumps(waves)

    assert bumps.shape == (5, 10, 9)
    assert bumps.min() >= 0
    np.testing.assert_allclose(bumps.sum(axis=-1), 1, rtol=1e-6)


def test_wavelengths_outside_count_like_the_nearest_one():
    curves = Curves(0.75, 1.1, 9)

    np.testing.assert_array_equal(
        curves.bumps(np.array([0.5, 2.0])), curves.bumps(np.array([0.75, 1.1]))
    )


@pytest.mark.parametrize("numbers", [4, 5, 9])
def test_a_smooth_spectrum_is_far_more_likely_than_a_rough_one(numbers: int):
    curves = Curves(1.6, 2.4, numbers)
    stiffness = curves.stiffness()

    def unlikely(spectrum: np.ndarray) -> float:
        return float(spectrum @ stiffness @ spectrum)

    flat, slope = np.ones(numbers), np.linspace(0.8, 1.2, numbers)
    rough = 1 + 0.2 * (-1) ** np.arange(numbers)
    assert unlikely(flat) == pytest.approx(1, abs=0.2)
    assert unlikely(slope) < 3
    assert unlikely(rough) > 3 * unlikely(slope)
    np.linalg.cholesky(stiffness)  # it belongs to a real covariance


def test_the_usual_colour_can_be_changed():
    curves = Curves(1.6, 2.4, 5)
    slope = np.linspace(-0.3, 0.3, 5)

    stiff, soft = (curves.stiffness(broad=broad, fine=0) for broad in (0.1, 1.0))

    assert slope @ stiff @ slope > 20 * (slope @ soft @ slope)


def test_no_wavelength_gives_no_bumps():
    assert Curves(0.75, 1.1, 9).bumps(np.zeros((22, 0))).shape == (22, 0, 9)
