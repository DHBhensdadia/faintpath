import numpy as np
import pytest
from test_spectrum import flat, measured, star

from faintpath.molecules import (
    GASES,
    ICES,
    Band,
    Missing,
    missing_light,
    without_contradictions,
)
from faintpath.reflection import sunlight
from faintpath.spectrum import SHARPNESS, Spectrum, detector_at


def with_band(depth: float, band: Band):
    """Return the spectrum of a star that lacks light in one band."""

    def curve(wavelength: np.ndarray) -> np.ndarray:
        width = np.log(band.inside[1] / band.inside[0])
        away = np.log(wavelength / band.middle) / (0.75 * width)
        return star(wavelength) * (1 - depth * np.exp(-(away**6)))

    return curve


def test_every_band_lies_between_its_sides():
    for band in GASES + ICES:
        ends = [*band.left, *band.inside, *band.right]
        assert ends == sorted(ends)
        assert ends[0] > 0.75
        assert ends[-1] < 5


@pytest.mark.parametrize("number", range(len(GASES)))
def test_missing_light_is_measured(number: int):
    band = GASES[number]

    (found,) = missing_light(Spectrum(measured(with_band(0.4, band), images=80)), [band])

    assert found.depth == pytest.approx(0.4, abs=0.06)
    assert 0.006 < found.error < 0.05
    assert found.there


def test_ordinary_stars_have_no_bands():
    for curve in (flat, star):
        for found in missing_light(Spectrum(measured(curve, seed=7)), GASES):
            assert abs(found.depth) < max(0.05, 4 * found.error)
            assert not found.there
            assert not found.perhaps
            assert found.most > found.depth


def test_errors_of_the_depth_are_honest():
    band = GASES[1]

    def curve(wavelength: np.ndarray) -> np.ndarray:
        return star(wavelength) * (1 - 0.4 * np.exp(-0.5 * ((wavelength - 1.4) / 0.06) ** 2))

    (true,) = missing_light(Spectrum(measured(curve, noise=1e-4, scatter=False)), [band])
    noisy = [Spectrum(measured(curve, noise=0.06, seed=seed)) for seed in range(25)]
    away = [(one.depth - true.depth) / one.error for k in noisy for one in missing_light(k, [band])]

    assert np.std(away) == pytest.approx(0.9, abs=0.4)
    assert abs(np.mean(away)) < 0.8


def test_faint_and_missing_light_cannot_be_judged():
    found = measured(star, noise=2.0)
    faint = missing_light(Spectrum(found), GASES)
    part = missing_light(Spectrum(measured(star, detectors=(1, 2, 3))), GASES)

    assert {one.why_not for one in faint} == {"not measured well enough"}
    assert not any(one.there or one.perhaps for one in faint)
    assert [bool(one.why_not) for one in part] == [False] * 4 + [True] * 5
    assert part[-1].why_not == "not measured at all these wavelengths"
    assert np.isnan(part[-1].depth)


def test_the_colour_of_the_sun_is_taken_out():
    def source(wavelength: np.ndarray) -> np.ndarray:
        return sunlight(wavelength, wavelength / SHARPNESS[detector_at(wavelength) - 1])

    def world(wavelength: np.ndarray) -> np.ndarray:
        return source(wavelength) / 1e15

    found = missing_light(Spectrum(measured(world, noise=0.02)), ICES, source)

    assert all(abs(one.depth) < 0.06 for one in found)
    assert not any(one.there for one in found)


def test_a_gap_in_the_light_of_the_source_is_no_ice():
    ice = ICES[1]

    found = missing_light(
        Spectrum(measured(with_band(0.4, ice), images=80)), [ice], with_band(0.4, ice)
    )

    assert abs(found[0].depth) < 0.06


@pytest.mark.parametrize(
    ("strongest", "error", "real"), [(0.0, 0.02, False), (0.2, 0.02, True), (np.nan, np.nan, True)]
)
def test_an_ice_needs_its_stronger_bands(strongest: float, error: float, real: bool):
    methane, water = (
        [ice for ice in ICES if ice.molecule == f"{name} ice"] for name in ("methane", "water")
    )
    dips = [
        Missing(methane[0], 0.13, 0.02),
        Missing(methane[1], 0.05, 0.10),
        Missing(water[2], 0.0, 0.01),
        Missing(methane[2], strongest, error),
    ]

    first, *others = without_contradictions(dips)

    assert dips[0].there
    assert first.there == real
    assert not first.perhaps
    assert first.depth == 0.13
    if not real:
        assert first.against == pytest.approx(3.31, abs=0.01)
    assert all(np.isnan(other.against) for other in others)


def test_hints_and_certain_bands():
    band = GASES[0]
    assert Missing(band, 0.5, 0.02).there
    assert not Missing(band, 0.5, 0.02).perhaps
    assert Missing(band, 0.5, 0.12).perhaps
    assert not Missing(band, 0.5, 0.2).perhaps
    assert not Missing(band, 0.08, 0.001).there  # ordinary stars have this
    assert not Missing(band, 0.08, 0.001).perhaps
    assert Missing(band, -0.1, 0.1).most == pytest.approx(0.1645)
