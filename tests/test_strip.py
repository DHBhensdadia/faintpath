from dataclasses import replace

import numpy as np
import pytest
from artificial_sky import PIXEL, Sky, place, waves

from faintpath.field import Piece
from faintpath.spectrum import CHANNELS, centres
from faintpath.strip import REACH, STEP, NearLight

pytestmark = pytest.mark.usefixtures("artificial")

TIMES = [60000 + 0.7 * k for k in range(60)]
ROWS = np.arange(-REACH, REACH + STEP / 2, STEP)


def near(pieces: list[Piece], north: float = 0, west: float = 0) -> NearLight:
    ra, dec = place(north, west)
    every = np.ones(len(pieces))
    return NearLight.of(pieces, ra * every, dec * every)


def test_each_star_in_the_slit_is_a_line():
    sky = Sky.empty().add(0, 0, 10).add(4, 0, 5).add(0, 6, 30)  # the last one is beside the slit
    light, noise = near(sky.images(TIMES, noise=0.1)).strip()

    assert light.shape == noise.shape == (len(ROWS), 6 * CHANNELS)
    own = light[:, :CHANNELS]
    assert np.isnan(light[:, CHANNELS:]).all()
    seen = np.isfinite(own).all(axis=0)
    assert seen.sum() == 8  # the middle of the images shows no other wavelengths
    line = own[:, seen].mean(axis=1)
    assert ROWS[np.argmax(line)] == pytest.approx(0, abs=STEP)
    upper = np.where(np.abs(ROWS - 4 * PIXEL) < 2 * PIXEL, line, 0)
    assert ROWS[np.argmax(upper)] == pytest.approx(4 * PIXEL, abs=STEP)
    assert upper.max() / line.max() == pytest.approx(0.5, abs=0.12)
    far = np.abs(ROWS) > 6.5 * PIXEL
    assert np.abs(line[far]).max() < 0.05 * line.max()


def test_colours_are_in_the_right_place():
    red = replace(Sky.empty().add(0, 0, 10), colour=np.array([1.5]))
    light, _ = near(red.images(TIMES, noise=0.1)).strip()

    line = light[len(ROWS) // 2, :CHANNELS]
    seen = np.isfinite(line)
    true = 1 + 1.5 * (centres()[:CHANNELS] - 0.925) / 0.35
    np.testing.assert_allclose((line / true)[seen] / np.median((line / true)[seen]), 1, atol=0.2)


def test_the_noise_is_the_scatter_of_an_empty_place():
    pieces = Sky.empty().images(TIMES)
    light, noise = near(pieces).strip()

    seen = np.isfinite(light)
    pull = (light / noise)[seen]
    assert pull.std() == pytest.approx(1, abs=0.2)


def test_an_object_outside_of_an_image_gives_nothing():
    pieces = Sky.empty().add(0, 0, 10).images(TIMES[:4])

    outside = near(pieces, north=70)
    nowhere = NearLight.of(pieces, np.full(4, np.nan), np.full(4, np.nan))
    dark = [
        replace(p, exposure=replace(p.exposure, image=np.full_like(p.exposure.image, np.nan)))
        for p in pieces
    ]

    for found in (outside, nowhere, near(dark)):
        assert len(found.light) == 0
        assert np.isnan(found.strip()[0]).all()


def test_the_pixels_of_several_fields():
    pieces = Sky.empty().add(0, 0, 10).images(TIMES[:6])

    joined = NearLight.joined([near(pieces[:3]), near(pieces[3:])])

    whole = near(pieces)
    np.testing.assert_array_equal(joined.light, whole.light)
    np.testing.assert_array_equal(joined.wavelength, whole.wavelength)
    assert waves(pieces[0].exposure).min() <= joined.wavelength.min()
