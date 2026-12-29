import argparse
from dataclasses import replace

import numpy as np
import pytest
from artificial_sky import FIELD, PIXEL, SEARCHED, Sky, bent, offer, place
from test_stars import FIELD as PLACE

from faintpath import copies as module
from faintpath.copies import (
    COPIES,
    MAGNITUDE_ZERO,
    REACH,
    STRENGTH,
    bright_stars,
    copies_on,
    infrared,
    without_copies,
)
from faintpath.exposure import Exposure
from faintpath.flags import Flag
from faintpath.stars import Stars
from faintpath.study import Study, study
from faintpath.subtraction import Subtraction


def star(exposure: Exposure, row: float, column: float, magnitude: float) -> Stars:
    """Return a star of the colour of the Sun at a place of the detector, seen in one image."""
    ra, dec = exposure.position(np.array([[row - exposure.row, column - exposure.column]]))
    one = Sky(ra, dec, np.ones(1), np.zeros(1)).stars()
    visible = np.array([magnitude + 1.1])  # G - J is 1.1 for this colour
    return replace(one, g=visible, bp=visible + 0.33, rp=visible - 0.49)


def marked(magnitude: float, rows: float, columns: float, detector: int = 1) -> np.ndarray:
    """Return which pixels are marked if a star has a copy in the middle of an image."""
    exposure = replace(Sky.empty().image(0, 60000).exposure, detector=detector)
    middle = exposure.row + 40 - rows, exposure.column + 40 - columns
    (after,) = without_copies([exposure], star(exposure, *middle, magnitude))
    np.testing.assert_array_equal(after.image, exposure.image)
    np.testing.assert_array_equal(after.usable(), (after.flags & Flag.CROSSTALK) == 0)
    return ~after.usable()


@pytest.mark.parametrize(("rows", "columns", "faintest", "radius"), COPIES)
def test_a_copy_is_left_out_if_the_star_is_bright_enough(
    rows: float, columns: float, faintest: float, radius: float
):
    # The star itself and its other copies are outside of the image, or far from the middle.
    shown = marked(faintest - 0.2, rows, columns)[20:61, 20:61]
    np.testing.assert_allclose(np.argwhere(shown).mean(axis=0), 20, atol=0.3)
    size = np.sqrt(np.count_nonzero(shown) / np.pi)
    assert size == pytest.approx(radius + 0.6 * (9.2 - faintest), abs=0.3)
    assert not marked(faintest + 0.2, rows, columns)[30:51, 30:51].any()


def test_the_trail_is_only_on_one_side_of_a_star():
    exposure = Sky.empty().image(0, 60000).exposure
    bright = star(exposure, exposure.row + 40, exposure.column + 40, 7)
    beside = ~without_copies([exposure], bright)[0].usable()[30:51]
    assert beside[:, 30:38].any(axis=0).all()
    assert not beside[:, 41:].any()
    assert not beside[:, :29].any()
    assert np.argwhere(beside)[:, 0].mean() == pytest.approx(8.5, abs=0.3)


@pytest.mark.parametrize("detector", [4, 5, 6])
def test_long_wavelengths_have_no_copies(detector: int):
    exposure = replace(Sky.empty().image(0, 60000).exposure, detector=detector)
    beside = star(exposure, exposure.row + 40, exposure.column + 40 - 64, 3)
    (after,) = without_copies([exposure], beside)
    assert after is exposure
    assert marked(3, 0, 64, detector=3).any()


def test_the_copy_of_a_brighter_star_is_larger():
    sizes = [np.count_nonzero(marked(m, 0, 64)[20:61]) for m in (8.9, 7.0, 5.0, 3.0)]
    radii = np.sqrt(np.array(sizes) / np.pi)
    np.testing.assert_allclose(radii, [1.56, 2.7, 3.9, 5.1], atol=0.3)


def test_red_stars_are_brighter_in_the_infrared():
    sun = replace(Sky.empty().add(0, 0, 1).stars(), g=np.array([10.0]))
    red = replace(sun, bp=np.array([12.0]), rp=np.array([9.0]))
    sun = replace(sun, bp=np.array([10.33]), rp=np.array([9.51]))
    # The Sun has G - J = 1.03, G - H = 1.33 and G - K = 1.38 (Gaia's documentation).
    np.testing.assert_allclose(
        [infrared(sun, k)[0] for k in (1, 2, 3)], [8.93, 8.64, 8.56], atol=0.05
    )
    np.testing.assert_allclose(
        [infrared(red, k)[0] for k in (1, 2, 3)], [6.55, 5.45, 5.12], atol=0.02
    )
    unknown = replace(sun, bp=np.array([np.nan]))
    assert infrared(unknown, 1)[0] == pytest.approx(8.70, abs=0.02)
    # The same star needs no care in detector 1, but it does in detector 3.
    assert not marked(9.2, 0, 64, detector=1).any()
    assert marked(9.2, 0, 64, detector=3).any()


@pytest.mark.parametrize(("rows", "columns"), [copy[:2] for copy in COPIES])
def test_the_light_that_a_copy_adds_to_an_object(rows: float, columns: float):
    exposure = Sky.empty().image(0, 60000).exposure
    bright = star(exposure, exposure.row + 40 - rows, exposure.column + 40 - columns, 5)
    (ra,), (dec,) = np.array(exposure.position(np.array([[40.0, 40.0]]))).reshape(2, 1)
    beside = np.array(exposure.position(np.array([[40.0, 52.0]]))).reshape(2, 1)

    (light,) = copies_on([exposure], bright, np.array([ra]), np.array([dec]))
    (away,) = copies_on([exposure], bright, *beside)
    (long,) = copies_on([replace(exposure, detector=4)], bright, np.array([ra]), np.array([dec]))

    magnitude = infrared(bright, 1)[0]
    one = STRENGTH * MAGNITUDE_ZERO[1] * 10 ** (-0.4 * magnitude)
    assert light == pytest.approx(one, rel=1e-6) or light == pytest.approx(2 * one, rel=1e-6)
    assert away in (0, pytest.approx(one, rel=1e-6))  # on the trail there are several copies
    assert long == 0
    assert copies_on([exposure], bright[:0], np.array([ra]), np.array([dec])).tolist() == [0]


def test_an_object_that_is_not_in_the_image_has_no_copy():
    # Far away from a real image, its relation to the sky has no solution.
    exposure = bent(Sky.empty().image(0, 60000).exposure)
    bright = star(exposure, exposure.row + 10, exposure.column + 10, 4)
    ra, dec = np.random.default_rng(2).uniform([[0], [-90]], [[360], [90]], (2, 50))

    light = copies_on([exposure] * 50, bright, ra, dec)

    assert not light.any()


def test_a_star_beside_the_detector_has_no_copy():
    exposure = replace(Sky.empty().image(0, 60000).exposure, column=0)
    # The header still tells where the image is, so the strip is moved to the edge of the detector.
    outside = star(exposure, exposure.row + 40, -24, 5)
    inside = star(exposure, exposure.row + 40, 104, 5)
    after = without_copies([exposure, exposure], outside)[1]
    assert after.usable().all()
    assert not without_copies([exposure], inside)[0].usable().all()
    assert without_copies([], outside) == []


def test_stars_far_outside_of_the_field_are_known(monkeypatch: pytest.MonkeyPatch):
    asked = []

    def stars(field: object, faintest: float, _: str) -> tuple[Stars, str]:
        asked.append((field, faintest))
        return Sky.empty().stars(), "DR4"

    monkeypatch.setattr(module, "field_stars", stars)
    bright_stars(PLACE)
    ((field, faintest),) = asked
    assert (field.ra, field.dec) == (PLACE.ra, PLACE.dec)
    assert (field.size - PLACE.size) / 2 == pytest.approx(REACH)
    assert REACH > 4 * 64 * PIXEL
    assert faintest == 14


def beside_the_middle(exposure: Exposure) -> Stars:
    """Return a bright star whose copy is close to the middle of the field."""
    column, row = exposure.wcs.all_world2pix(*place(6, -4), 0)
    return star(exposure, float(row), float(column) + 64, 7.5)


def only_the_copy_is_left_out(weight: np.ndarray) -> bool:
    """Return whether the place of the copy has no weight, and the one on the other side has."""
    total, side = weight.sum(axis=0), weight.shape[1]
    north, west = (side // 2 + round(away * PIXEL / 3) for away in (6, -4))
    here, there = total[north, west], total[2 * (side // 2) - north, west]
    return bool(here < 0.1 * np.median(total) and there > 0.5 * np.median(total))


@pytest.mark.usefixtures("artificial")
def test_the_engine_does_not_look_at_copies(monkeypatch: pytest.MonkeyPatch):
    sky = Sky.random(30, brightest=5)
    pieces = sky.images()
    exposures = [piece.exposure for piece in pieces]
    searched = [e for e in exposures if e.name in SEARCHED]
    others = [e for e in exposures if e.name not in SEARCHED]
    bright = beside_the_middle(searched[0])
    glow = {piece.exposure.name: piece.glow for piece in pieces}
    monkeypatch.setattr("faintpath.subtraction.sky_glow", lambda e: glow[e.name])
    monkeypatch.setattr("faintpath.subtraction.field_stars", lambda *_: (sky.stars(), None))
    monkeypatch.setattr("faintpath.subtraction.bright_stars", lambda _: (bright, ""))

    engine = Subtraction().prepare(FIELD, searched, others)

    _, weight = engine.sky.remaining(searched)
    assert only_the_copy_is_left_out(weight)


@pytest.mark.usefixtures("artificial")
def test_the_commands_do_not_look_at_copies(monkeypatch: pytest.MonkeyPatch):
    sky = Sky.random(30, brightest=5)
    pieces = sky.images()
    offer(monkeypatch, sky, pieces)
    bright = beside_the_middle(pieces[0].exposure)
    monkeypatch.setattr("faintpath.study.bright_stars", lambda *_: (bright, "DR4"))

    options = argparse.Namespace(
        target=[str(FIELD.ra), str(FIELD.dec)],
        size=FIELD.size / 60,
        detectors=(1, 2, 3),
        first=None,
        last=None,
        visit=1,
    )
    place_of_a_search = study(options)

    assert isinstance(place_of_a_search, Study)
    assert {e.name for e in place_of_a_search.searched} == SEARCHED
    _, weight = place_of_a_search.sky.remaining(place_of_a_search.searched)
    assert only_the_copy_is_left_out(weight)
