from dataclasses import replace

import numpy as np
import pytest
from artificial_sky import FIELD, LOW, PIXEL, QUIET, SEARCHED, SIDE, TIMES, Sky, place
from conftest import DEC, RA

from faintpath.light import GROWTH, NOISE_FACTOR
from faintpath.square import SquareField
from faintpath.stack import MARGIN, STEP, Stack

pytestmark = pytest.mark.usefixtures("artificial")

NOISE = NOISE_FACTOR[1] * QUIET**0.5


def spread_of_stars(stack: Stack, sky: Sky) -> np.ndarray:
    """Return the light of the stars in all pixels as the stack calculates it."""
    places = stack.places(*sky.stars().seen_from(stack.views))
    shares = [
        stack.shapes.changes(place + frame.corner)
        for frame, place in zip(stack.frames, places, strict=True)
    ]
    near = stack.spread(places, shares)[0] + stack.wide_light(places, sky.light)
    light = [
        sky.light * (1 + sky.colour * ((frame.nearest(place) - LOW) / 0.35 - 0.5))
        for frame, place in zip(stack.frames, places, strict=True)
    ]
    return near @ np.concatenate(light)


def test_light_lands_in_the_right_pixels():
    sky = Sky.random(60)
    stack = Stack(FIELD, sky.images(noise=0), SEARCHED)

    away = (stack.light - spread_of_stars(stack, sky))[stack.good]

    assert stack.light.max() > 5
    # The colour is taken from the nearest pixel, and faint halos are left out.
    assert np.abs(away).max() < 0.02
    assert np.abs(away).mean() < 0.1 * NOISE


def test_only_pixels_of_the_field_count():
    stack = Stack(FIELD, Sky.random(5).images(), SEARCHED)

    half = FIELD.size / 2 + MARGIN * STEP
    for frame in stack.frames:
        places = np.argwhere(np.ones(frame.wavelength.shape, bool)).astype(float)
        north, west = FIELD.offsets(*frame.exposure.position(places))
        away = np.maximum(np.abs(north), np.abs(west))
        good = stack.good[frame.pixels]
        assert good[away < half - PIXEL].all()
        assert not good[away > half + PIXEL].any()
    assert stack.side == 80 + 2 * MARGIN
    assert len(stack) == len(TIMES)
    assert stack.searched.tolist() == [True] * 8 + [False] * 14


def test_noise_without_stars():
    stack = Stack(FIELD, Sky.random(30).images(), SEARCHED)

    assert stack.noise == pytest.approx(NOISE, rel=0.01)
    light = np.array([-1.0, 0, 2])
    variance = replace_quiet(stack, 3).variance(light)
    np.testing.assert_allclose(variance, QUIET + GROWTH[1] * np.array([0, 0, 2]), rtol=1e-6)


def replace_quiet(stack: Stack, count: int) -> Stack:
    """Return the stack with only a few pixels, which have the usual noise."""
    stack.quiet = np.full(count, QUIET)
    return stack


def test_unknown_pixels_never_count():
    pieces = Sky.random(5).images()
    image = pieces[3].exposure.image.copy()
    image[SIDE // 2, SIDE // 2] = np.nan
    pieces[3] = replace(pieces[3], exposure=replace(pieces[3].exposure, image=image))

    stack = Stack(FIELD, pieces, SEARCHED)

    whole = Stack(FIELD, Sky.random(5).images(), SEARCHED)
    assert whole.good.sum() - stack.good.sum() == 1
    assert np.isfinite(stack.light).all()
    assert np.isfinite(stack.quiet).all()
    assert (stack.quiet > 0).all()


def test_images_that_do_not_show_the_field_are_left_out():
    pieces = Sky.random(5).images()
    whole = Stack(FIELD, pieces, SEARCHED)

    half = Stack(SquareField(*place(0, 40), FIELD.size), pieces, SEARCHED)

    assert half.good.sum() < 0.8 * whole.good.sum()
    with pytest.raises(ValueError, match="no image of detector 1 shows the field"):
        Stack(SquareField(*place(0, 100), FIELD.size), pieces, SEARCHED)


def test_points_that_no_image_shows_have_a_place_far_away():
    stack = Stack(FIELD, Sky.random(5).images(TIMES[:2]), SEARCHED)
    ra, dec = np.array([[RA, RA], [RA + 180, RA + 180]]), np.array([[DEC, DEC], [-DEC, -DEC]])

    first, _ = stack.places(ra, dec)

    assert (np.abs(first[0]) < SIDE).all()
    assert (np.abs(first[1]) > 500).any()
    assert np.isfinite(first).all()


def test_faint_stars_have_no_halo():
    sky = Sky.random(5, brightest=1)
    stack = Stack(FIELD, sky.images(TIMES[:2]), SEARCHED)
    places = stack.places(*sky.stars().seen_from(stack.views))

    assert stack.wide_light(places, sky.light).nnz == 0
    assert stack.wide_light(places, 1000 * sky.light).nnz > 0


def test_every_star_has_its_own_halo_in_every_image():
    sky = Sky.random(5)
    stack = Stack(FIELD, sky.images(TIMES[:2]), SEARCHED)
    places = stack.places(*sky.stars().seen_from(stack.views))
    light = 1000 * sky.light
    light[3] = 0

    halos = stack.wide_light(places, light)

    assert halos.shape == (len(stack.light), 10)
    for column in range(10):
        image, star = divmod(column, 5)
        frame, expected = stack.frames[image], np.zeros(len(stack.light))
        if star != 3:
            rows, columns, shares = stack.halo.light(places[image][star], frame.wavelength.shape)
            expected[frame.pixels.start + rows * frame.wavelength.shape[1] + columns] = shares
        assert halos[:, [column]].toarray().ravel() == pytest.approx(expected, rel=1e-6)
