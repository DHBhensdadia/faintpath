import csv
from importlib.resources import files

import numpy as np
import pytest

from faintpath.bench.planets import SUN, SUN_V
from faintpath.reflection import (
    AU,
    EARTH,
    KINDS,
    STEP,
    average,
    reflected,
    sunlight,
    wavelengths,
)

NEPTUNE, URANUS, PLUTO, ERIS = 3.865, 3.981, 0.2094, 0.1825
"""Radii in radii of the Earth. Pluto has the area of Pluto and Charon together."""


def magnitude(light: np.ndarray) -> np.ndarray:
    return 23.9 - 2.5 * np.log10(light)


def test_sunlight_agrees_with_the_bench():
    centre, width = np.array([0.551, 0.93, 1.375, 2.03]), np.array([0.088, 0.36, 0.53, 0.78])

    visual, *infrared = magnitude(sunlight(centre, width))

    assert visual == pytest.approx(-26.77, abs=0.03)
    for detector, value in enumerate(infrared, 1):
        assert value - visual == pytest.approx(SUN[detector] - SUN_V, abs=0.05)


@pytest.mark.parametrize(
    ("kind", "radius", "from_sun", "from_earth", "seen"),
    [
        ("neptune", NEPTUNE, 29.88, 30.13, 7.77),
        ("neptune", URANUS, 19.50, 18.80, 5.65),
        ("methane-ice", PLUTO, 35.42, 36.34, 14.57),
        ("methane-ice", ERIS, 95.47, 95.33, 18.64),
    ],
)
def test_real_worlds_have_their_visual_magnitude(
    kind: str, radius: float, from_sun: float, from_earth: float, seen: float
):
    light = reflected(KINDS[kind], (radius, radius), from_sun, from_earth, 0.551, 0.088)

    faintest, brightest = magnitude(np.array(light))

    assert brightest - 0.1 < seen < faintest + 0.1
    assert 0.2 < faintest - brightest < 1


@pytest.mark.parametrize(
    ("world", "wavelength", "band", "seen", "error"),
    # Light in SPHEREx images of 2026 that were not used for the table.
    [
        (("neptune", NEPTUNE, 29.88, 29.84), 1.254, 0.0297, 146_400, 2_900),
        (("neptune", NEPTUNE, 29.88, 29.86), 2.020, 0.0498, 15_110, 300),
        (("neptune", NEPTUNE, 29.88, 29.64), 2.960, 0.0834, 8_223, 160),
        (("neptune", NEPTUNE, 29.88, 29.86), 4.726, 0.0368, 9_245, 200),
        (("neptune", URANUS, 19.45, 19.37), 1.774, 0.0437, 38_320, 770),
        (("neptune", URANUS, 19.45, 19.55), 2.970, 0.0901, 21_150, 420),
        (("neptune", URANUS, 19.45, 19.50), 4.160, 0.0368, 43_850, 880),
        (("neptune", URANUS, 19.45, 19.39), 4.805, 0.0356, 40_070, 800),
        (("methane-ice", PLUTO, 35.62, 35.40), 0.764, 0.0186, 7_011, 140),
        (("methane-ice", PLUTO, 35.62, 35.36), 1.215, 0.0295, 6_512, 130),
        (("methane-ice", ERIS, 95.48, 95.57), 0.93, 0.36, 149, 10),
        (("methane-ice", ERIS, 95.48, 95.57), 1.375, 0.53, 110, 10),
        (("methane-ice", ERIS, 95.48, 95.57), 2.03, 0.78, 47, 7),
    ],
)
def test_real_worlds_are_inside_the_range(
    world: tuple[str, float, float, float],
    wavelength: float,
    band: float,
    seen: float,
    error: float,
):
    kind, radius, from_sun, from_earth = world

    low, high = reflected(KINDS[kind], (radius, radius), from_sun, from_earth, wavelength, band)

    assert low - 2 * error < seen < high + 2 * error


def test_light_falls_with_the_distance_and_grows_with_the_size():
    near = reflected(KINDS["rock"], (1, 2), 100, 100, 1.0, 0.03)
    far = reflected(KINDS["rock"], (2, 4), 1000, 1000, 1.0, 0.03)

    assert far == pytest.approx([4 * light / 10_000 for light in near])


def test_a_white_mirror_sends_back_what_arrives():
    low, high = KINDS["clear"].reflectivity()
    here = wavelengths() < 0.65
    share = np.array(
        reflected(KINDS["clear"], (AU / EARTH, AU / EARTH), 10, 10, wavelengths(), 0.004)
    ) / sunlight(wavelengths(), 0.004)

    assert np.nanmax(high) <= 0.75
    assert share[1][here][2:] * 10_000 == pytest.approx(high[here][2:], rel=0.01)
    assert (low <= high).all()


def test_neptune_is_almost_black_in_the_infrared():
    low, high = KINDS["neptune"].reflectivity()
    dark = (wavelengths() > 2.0) & (wavelengths() < 2.4)

    assert high[dark].max() < 0.01
    assert KINDS["methane-ice"].reflectivity()[0][dark].mean() > 0.1
    assert (high - low >= KINDS["neptune"].clouds).all()


def test_a_range_is_wider_than_its_worlds():
    text = files("faintpath").joinpath("reflectivity.csv").read_text().splitlines()
    table = list(csv.DictReader(text))
    for kind in KINDS.values():
        low, high = kind.reflectivity()
        for world in kind.worlds:
            known = np.array([float(line[world] or "nan") for line in table])
            assert np.isfinite(known).sum() > 100
            assert not (known < low / (1 - kind.wider) * 0.999).any()
            assert not (known > high / (1 + kind.wider) * 1.001).any()


def test_unknown_wavelengths_have_no_value():
    known = reflected(KINDS["rock"], (1, 1), 50, 50, [1.0, 2.40, 3.0, 5.2], [0.02, 0.1, 0.1, 0.1])

    assert np.isfinite(known[0]).tolist() == [True, False, False, False]


def test_average_is_exact_for_a_straight_line():
    middle = wavelengths()

    assert average(3 * middle, [1.0, 2.0], [0.024, 0.78]) == pytest.approx([3, 6], rel=0.005)
    assert average(np.ones(len(middle)), 4.7, STEP) == pytest.approx(1)
