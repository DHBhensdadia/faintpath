import numpy as np
import pytest

from faintpath.interiors import most_heat, size, temperature


@pytest.mark.parametrize(
    ("mass", "radius", "gas"),
    [
        (0.1074, 0.532, False),  # Mars
        (0.815, 0.950, False),  # Venus
        (1.0, 1.0, False),  # Earth
        (14.54, 3.981, True),  # Uranus
        (17.15, 3.865, True),  # Neptune
    ],
)
def test_planets_of_the_sun_are_inside_the_range(mass: float, radius: float, gas: bool):
    smallest, largest = size(mass, gas, rocky=not gas)

    assert smallest < radius < largest
    assert largest / smallest < 1.75


def test_published_models_are_inside_the_range():
    # Fortney et al. (2016) and Linder & Mordasini (2016): mass and radius of cold planets.
    models = [(5, 2.71), (5, 2.92), (5, 4.12), (10, 3.66), (10, 5.09), (15, 3.63), (20, 4.62)]
    models += [(20, 6.74), (35, 6.44), (50, 6.32), (50, 8.33)]
    for mass, radius in models:
        smallest, largest = size(mass, gas=True)
        assert smallest * 0.999 <= radius <= largest * 1.001

    smallest, largest = size(10, gas=False)
    assert smallest < 1.9 < largest


def test_ice_makes_a_planet_larger_than_rock_and_gas_even_more():
    rock, ice, gas = size(8, False, rocky=True), size(8, False), size(8, True)

    assert rock[0] == ice[0] < rock[1] < ice[1] < gas[1]
    assert gas[0] > rock[1]


@pytest.mark.parametrize(("mass", "gas"), [(2.9, True), (0.09, False), (51, True), (51, False)])
def test_masses_without_a_model_are_refused(mass: float, gas: bool):
    with pytest.raises(ValueError, match="sizes are known for"):
        size(mass, gas)


def test_temperature_of_a_planet_with_ten_earth_masses():
    coldest, warmest = temperature(10)

    assert coldest == pytest.approx(29, abs=1)
    assert warmest == pytest.approx(48.3)
    assert temperature(4)[1] < temperature(5)[1] == pytest.approx(42.2)


def test_heat_repeats_the_published_magnitudes():
    # A band around 4.68 µm (M'), where Vega has 163 Jy.
    for warmth, magnitude in ((40, 23.9), (45, 20.8), (50, 17.7), (60, 13.5)):
        light = most_heat(warmth, 3.865, 622, 4.68, 0.02)
        assert -2.5 * np.log10(light / 163e6) == pytest.approx(magnitude, abs=0.05)


def test_heat_does_not_shine_below_three_micrometres():
    short, long = most_heat(50, 3.865, 622, [2.0, 3.5], [0.7, 0.1])

    assert short == 0
    assert long > 50


def test_heat_falls_with_the_square_of_the_distance():
    near, far = most_heat(48, 4, np.array([300, 600]), 4.0, 0.1)

    assert near == pytest.approx(4 * far)


def test_warm_planets_are_refused():
    with pytest.raises(ValueError, match="65 K"):
        most_heat(66, 4, 500, 4.0, 0.1)
