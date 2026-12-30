from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from faintpath.apart import Measurements
from faintpath.catalogues import BANDS, Band, sensitivity
from faintpath.disturbances import CAUSES
from faintpath.molecules import GASES, missing_light
from faintpath.spectrum import (
    CHANNELS,
    RANGES,
    SHARPNESS,
    Change,
    Spectrum,
    centres,
    detector_at,
)

Curve = Callable[[np.ndarray], np.ndarray]


def flat(wavelength: np.ndarray) -> np.ndarray:
    return np.full(wavelength.shape, 1000.0)


def star(wavelength: np.ndarray) -> np.ndarray:
    """Return the light of a black body of 5,800 K."""
    return 4e6 * wavelength**-3 / np.expm1(14387.77 / 5800 / wavelength)


def dwarf(wavelength: np.ndarray) -> np.ndarray:
    """Return a spectrum with deep and steep bands."""
    dips = [(1.40, 0.07, 0.9), (1.88, 0.09, 0.8), (3.3, 0.15, 0.9)]
    share = np.prod(
        [1 - d * np.exp(-0.5 * ((wavelength - w) / s) ** 2) for w, s, d in dips], axis=0
    )
    return 5000 * share


def measured(
    curve: Curve = flat,
    *,
    images: int = 50,
    noise: float = 0.01,
    seed: int = 1,
    change: float = 0.0,
    alone: bool = False,
    scatter: bool = True,
    detectors: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
) -> Measurements:
    """Return measurements from two visits. The detectors 1 and 4, 2 and 5, 3 and 6 look together.

    The noise is a share of the typical light. A change is the same in both detectors, or in each
    of them alone.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for first in (1, 2, 3):
        mjd = 60000 + np.arange(images) / 7 + first / 50
        mjd[images // 2 :] += 180
        factor = 1 + change * rng.normal(size=images)
        for detector in (first, first + 3):
            low, high = RANGES[detector - 1]
            place = (rng.permutation(images) + rng.uniform(size=images)) / images
            wave = low * (high / low) ** (1.04 * place - 0.02)
            true = curve(wave)
            typical = np.median(true)
            own = 1 + change * rng.normal(size=images) if alone else factor
            unknown = np.zeros(images)
            part = Measurements(
                image=np.array([f"{detector}-{k}" for k in range(images)]),
                detector=np.full(images, detector),
                mjd=mjd,
                wavelength=wave,
                band=wave / SHARPNESS[detector - 1],
                light=true * own,
                noise=np.full(images, noise * typical),
                shared=np.zeros((images, images)),
                beside=unknown,
                seen=unknown + 1,
                full=unknown,
                least=unknown,
                causes=np.zeros((images, len(CAUSES))),
            )
            usual = part.scatter * true if scatter else 0
            errors = rng.normal(size=(2, images))
            light = part.light + errors[0] * part.noise + errors[1] * usual
            parts.append(replace(part, light=light))
    return Measurements.joined([p for p in parts if p.detector[0] in detectors])


def test_a_star_that_changes_its_colour():
    """One detector sees less light in the later visit, and one sees more."""
    steady = measured(star, images=60)
    later = steady.mjd > 60100
    light = steady.light * np.where(later & (steady.detector == 5), 0.8, 1)
    light *= np.where(later & (steady.detector == 1), 1.25, 1)

    found = Spectrum(replace(steady, light=light))

    assert not found.visits_differ
    # Each of the two visits is compared with the other one.
    assert [detector for detector, _ in found.recoloured] == [1, 1, 5, 5]
    values = [visit.brightness - 1 for _, visit in found.recoloured]
    # Detector 1 sees 1.25 times the light later, and the five others see 0.96 times as much. So its
    # share is 1.3 times larger, or 0.77 times before. Detector 5: 0.8 and 1.05, or 0.76 and 1.31.
    np.testing.assert_allclose(values, [-0.23, 0.30, 0.31, -0.24], atol=0.03)
    assert {visit.images for _, visit in found.recoloured} == {30}
    assert Spectrum(steady).recoloured == []


def test_brighter_and_fainter_are_equally_clear():
    steady = measured(star, images=60, noise=0.25)
    changed = (steady.mjd > 60100) & (steady.detector == 2)

    found = Spectrum(replace(steady, light=steady.light * np.where(changed, 1.8, 1))).recoloured

    assert [(detector, visit.brightness > 1) for detector, visit in found] == [
        (2, False),
        (2, True),
    ]


@pytest.mark.parametrize("times", [0.4, 1.0, 3.0])
def test_how_much_brighter_some_images_are(times: float):
    steady = measured(star, images=60)
    chosen = (steady.mjd > 60100) & (steady.detector == 2)
    spectrum = Spectrum(replace(steady, light=steady.light * np.where(chosen, times, 1)))

    more, error = spectrum.compared(chosen)

    assert 1 + more == pytest.approx(times, rel=0.02)
    assert 0.002 < error < 0.1 * times
    # The curve can be moved to where a whole detector is. So nobody knows whether it is brighter.
    assert np.isnan(spectrum.compared(steady.detector == 2)).all()


def test_the_error_of_a_comparison_contains_both_sides():
    steady = measured(star, images=60, noise=0.05)

    _, error = Spectrum(steady).compared((steady.mjd > 60100) & (steady.detector == 2))

    # Each side has 30 images with an error of about 0.055, so 0.014 is the best that is possible.
    assert 0.014 < error < 0.02


def test_channels_agree_with_the_map_of_nasa():
    middle = centres()

    assert middle.shape == (6 * CHANNELS,)
    assert middle[[0, 16, 17, 50, 101]] == pytest.approx([0.753, 1.102, 1.113, 2.399, 4.988])
    # Some others from NASA's list of 102 channels.
    assert middle[[5, 25, 40, 60, 75, 90]] == pytest.approx(
        [0.848, 1.346, 1.905, 3.118, 4.076, 4.600], rel=0.003
    )
    assert detector_at(middle).tolist() == np.repeat(np.arange(1, 7), CHANNELS).tolist()


@pytest.mark.parametrize("curve", [flat, star, dwarf])
def test_the_curve_is_right_within_its_errors(curve: Curve):
    away, stated = [], []
    for seed in range(6):
        channels = Spectrum(measured(curve, seed=seed)).channels
        off = channels.light - curve(channels.wavelength)
        away.append(off / channels.error)
        stated.append(channels.error / channels.light)
        assert np.isfinite(off).all()

    assert np.sqrt(np.mean(np.square(away))) == pytest.approx(1, abs=0.25)
    assert np.median(stated) < 0.02


def test_a_steep_spectrum_is_not_smoothed():
    channels = Spectrum(measured(dwarf, noise=0.002, scatter=False, images=80)).channels

    off = channels.light - dwarf(channels.wavelength)

    assert np.abs(off).max() < 0.05 * 5000


def test_channels_without_a_measurement_are_empty():
    found = measured()
    gap = (found.wavelength < 1.25) | (found.wavelength > 1.45)

    channels = Spectrum(found[gap & (found.detector != 5)]).channels

    empty = np.isnan(channels.light)
    assert empty[channels.detector == 5].all()
    inside = (channels.wavelength > 1.29) & (channels.wavelength < 1.41)
    assert inside.sum() >= 3
    assert empty[inside].all()
    assert empty.sum() < CHANNELS + 9
    np.testing.assert_array_equal(empty, np.isnan(channels.error))


def test_wrong_and_hidden_measurements_do_not_count():
    found = measured()
    light, seen = found.light.copy(), found.seen.copy()
    light[[10, 120]] *= [3, 0.3]
    light[77], seen[77] = 1e9, 0.5
    light[200] = np.nan
    spectrum = Spectrum(replace(found, light=light, seen=seen))

    assert spectrum.not_seen == 2
    assert np.flatnonzero(~spectrum.used).tolist() == [10, 119]  # number 77 is gone
    np.testing.assert_allclose(spectrum.channels.light, 1000, rtol=0.05)


def test_a_place_that_is_seen_all_the_time_has_a_value_for_each_month():
    found = measured(star, noise=0.005)
    found = replace(found, mjd=np.random.default_rng(3).uniform(60000, 60119, len(found)))
    brighter = found.times(np.where(found.mjd > 60080, 1.04, 1.0))

    parts = Spectrum(brighter).visits

    assert [part.images for part in parts] == np.histogram(found.mjd, 3, density=False)[0].tolist()
    assert [part.brightness - parts[0].brightness for part in parts] == pytest.approx(
        [0, 0, 0.04], abs=0.005
    )


def test_what_a_bright_neighbour_can_fake():
    found = measured(star, noise=0.005)
    later = found.mjd > 60100
    moment = np.unique(np.round(found.mjd, 3), return_inverse=True)[1]
    wave = np.random.default_rng(4).normal(size=moment.max() + 1)[moment]
    visits = found.times(np.where(later, 1.03, 0.97))
    images = found.times(1 + 0.04 * wave)

    # Two percent of a neighbour with three times the light of the object are six percent of it.
    beside = 3 * found.light
    alone = Spectrum(visits), Spectrum(images)
    close = Spectrum(replace(visits, beside=beside)), Spectrum(replace(images, beside=beside))

    assert alone[0].visits_differ
    assert not close[0].visits_differ
    assert close[0].visits[0].error == pytest.approx(0.06, rel=0.1)
    assert alone[1].change is not None
    assert alone[1].change.certain
    assert alone[1].change.faked == 0
    assert close[1].change is not None
    assert not close[1].change.certain
    assert close[1].change.faked == pytest.approx(0.12, rel=0.1)


def test_too_few_measurements_are_refused():
    with pytest.raises(ValueError, match="4 good measurements are too few"):
        Spectrum(measured()[np.arange(4)])


def test_visits_of_different_brightness():
    found = measured(star, noise=0.005)
    later = found.mjd > 60100
    light = np.where(later, 1.08, 0.92) * found.light

    changed = Spectrum(replace(found, light=light))
    steady = Spectrum(found)

    first, second = changed.visits
    assert (first.images, second.images) == (150, 150)
    assert (first.first, second.last) == (found.mjd.min(), found.mjd.max())
    assert first.brightness == pytest.approx(0.92, abs=4 * first.error)
    assert second.brightness == pytest.approx(1.08, abs=4 * second.error)
    assert second.error < 0.005
    assert changed.visits_differ
    assert not steady.visits_differ
    np.testing.assert_allclose(changed.channels.light, steady.channels.light, rtol=0.01)
    np.testing.assert_allclose(
        changed.expected[later], 1.08 * star(found.wavelength[later]), rtol=0.05
    )


def test_a_change_is_only_certain_if_two_detectors_see_it():
    both = Spectrum(measured(star, change=0.05)).change
    single = Spectrum(measured(star, change=0.05, alone=True)).change
    none = [Spectrum(measured(star, seed=seed)).change for seed in range(5)]

    assert both is not None
    assert single is not None
    assert both.certain
    assert both.least < 0.05 < both.most
    assert both.pairs == 150
    assert not single.certain
    assert not any(change is None or change.certain for change in none)


def test_what_a_neighbour_leaves_is_not_a_change():
    found = measured(star, change=0.02)
    beside = Spectrum(replace(found, beside=np.abs(found.light))).change
    assert beside is not None
    assert not beside.certain
    change = Spectrum(found).change
    assert change is not None
    assert change.certain
    # The light of the neighbour is an error that both detectors share, so it explains the change.
    assert change.typical == pytest.approx(0.02, abs=0.005)
    assert beside.typical < 0.01


def test_a_rotating_object_gets_honest_errors_and_no_molecules():
    found = measured(star, images=80, noise=0.005)
    # In both visits, SPHEREx goes through all wavelengths in order while the object turns.
    order = np.lexsort([found.wavelength, found.detector])
    step, visit = np.divmod(np.tile(np.arange(80), 6), 2)
    pair = (found.detector[order] - 1) % 3
    found = replace(found[order], mjd=60000 + step / 50 + pair / 500 + 181.37 * visit)
    turned = found.times(np.exp(0.12 * np.sin(2 * np.pi * found.mjd / 0.13)))

    spectrum = Spectrum(turned, world=True)

    channels = spectrum.channels
    share = channels.light / star(channels.wavelength)
    away = (share / np.median(share) - 1) / (channels.error / channels.light)
    assert spectrum.change is not None
    assert spectrum.change.certain
    assert np.sqrt(np.mean(away**2)) < 1.5
    assert np.median(channels.error / channels.light) < 0.05
    assert not any(gas.there for gas in missing_light(spectrum, GASES))


def test_a_change_must_be_larger_than_what_a_neighbour_fakes():
    change = Change(pairs=100, typical=0.07, least=0.05, most=0.09, advantage=50)

    assert change.certain
    assert replace(change, faked=0.04).certain
    assert not replace(change, faked=0.06).certain


def test_a_change_needs_images_that_were_taken_together():
    assert Spectrum(measured(change=0.1, detectors=(1, 2, 3))).change is None


def test_a_strong_change_does_not_make_measurements_wrong():
    spectrum = Spectrum(measured(star, change=0.3), world=True)

    assert spectrum.used.mean() > 0.98
    assert spectrum.change is not None
    assert spectrum.change.typical == pytest.approx(0.3, abs=0.06)


def test_scatter_is_compared_with_the_expected_one():
    usual = Spectrum(measured(star, noise=0.01)).scatter(2)
    more = Spectrum(measured(star, noise=0.01, change=0.06, alone=True)).scatter(2)
    few = Spectrum(measured(images=9))

    assert usual is not None
    assert more is not None
    real, expected = usual
    assert expected == pytest.approx(np.hypot(0.01, 0.025), rel=0.1)
    assert real == pytest.approx(expected, rel=0.3)
    assert more[0] > 1.5 * more[1]
    assert few.scatter(2) is None


@pytest.mark.parametrize("band", BANDS, ids=lambda band: band.name)
def test_a_band_counts_photons(band: Band):
    def steep(wavelength: np.ndarray) -> np.ndarray:
        return 100 * wavelength**6

    light, _ = Spectrum(measured(steep, noise=1e-3, scatter=False)).in_band(band)

    # The same light in each photon counter: the energy of a photon falls with the wavelength.
    wavelength, response = sensitivity(band)
    counts = response / wavelength
    assert light == pytest.approx(counts @ steep(wavelength) / counts.sum(), rel=0.004)


def test_light_in_the_bands_of_other_telescopes():
    spectrum = Spectrum(measured(star))
    without = Spectrum(measured(star, detectors=(1, 2, 4)))

    for band in BANDS:
        light, error = spectrum.in_band(band)
        flat_light, _ = Spectrum(measured(flat, noise=0.001, scatter=False)).in_band(band)
        assert flat_light == pytest.approx(1000, rel=0.002)
        assert 0 < error < 0.02 * light
    j, ks = (next(band for band in BANDS if band.name == name) for name in ("J", "Ks"))
    assert spectrum.in_band(j)[0] == pytest.approx(star(np.array([1.24]))[0], rel=0.02)
    assert np.isfinite(without.in_band(j)[0])
    assert np.isnan(without.in_band(ks)).all()
