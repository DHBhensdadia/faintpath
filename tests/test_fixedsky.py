import os
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace

import numpy as np
import pytest
from artificial_sky import FIELD, LOW, SEARCHED, SHAPES, TIMES, Sky, halo, place, planted
from conftest import VISIT

from faintpath import fixedsky
from faintpath.blocks import Model
from faintpath.field import Piece
from faintpath.fixedsky import INSIDE, MOST, DetectorSky, FixedSky
from faintpath.flags import Flag
from faintpath.sky import weaker
from faintpath.square import SquareField
from faintpath.stack import MARGIN, STEP

pytestmark = pytest.mark.usefixtures("artificial")

STARS = 60
THREE_VISITS = [*TIMES[:14], *(VISIT + 360 + k for k in range(6))]


def fit(pieces: list[Piece], sky: Sky) -> FixedSky:
    return FixedSky.fit(FIELD, pieces, SEARCHED, sky.stars())


def only_part(whole: FixedSky) -> DetectorSky:
    (part,) = whole.parts
    return part


@pytest.fixture(scope="module")
def sky() -> Sky:
    return Sky.random(STARS)


@pytest.fixture(scope="module")
def calm(sky: Sky, request: pytest.FixtureRequest) -> FixedSky:
    """Return the fit of a sky where nothing moves."""
    request.getfixturevalue("artificial")
    return fit(sky.images(), sky)


def signal(light: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Return the sum of all images in σ, for each place."""
    return light.sum(axis=0) / np.sqrt(np.maximum(weight.sum(axis=0), 1e-9))


def at(north: int, west: int) -> tuple[int, int]:
    """Return row and column of a place in the results, given in pixels from the middle."""
    return 2 * north + 40, 2 * west + 40


def near(north: int, west: int) -> tuple[slice, slice]:
    """Return the places that are at most four pixels away."""
    row, column = at(north, west)
    return np.s_[row - 8 : row + 9, column - 8 : column + 9]


def usual_light(part: DetectorSky, north: int, west: int) -> float:
    """Return how much unknown light the model expects at a place."""
    row, column = (number + MARGIN for number in at(north, west))
    (number,) = np.flatnonzero(part.places == row * part.stack.side + column)
    return float(part.cells.stiffness[number, 0, 0] ** -0.5)


def test_only_noise_remains_of_a_fixed_sky(calm: FixedSky):
    part = only_part(calm)

    rest = (part.rest / np.sqrt(part.variance))[part.stack.good]
    light, weight = part.remaining({})
    away = np.abs(light / np.sqrt(weight))

    assert part.stack.light.max() > 500 * part.stack.noise
    assert np.std(rest) == pytest.approx(1, abs=0.05)
    # The model explains a small part of the noise, so a little less remains.
    assert 0.93 < np.quantile(away, 0.683) < 1.01
    assert np.mean(away > 3.9) < 1e-3


def test_the_spectrum_of_each_star_is_found(sky: Sky, calm: FixedSky):
    part = only_part(calm)

    places = part.stack.places(*part.stars.seen_from(part.stack.views))
    waves = np.array([f.nearest(p) for f, p in zip(part.stack.frames, places, strict=True)])
    light, colour = sky.light[part.stars.number], sky.colour[part.stars.number]
    true = light * (1 + colour * ((waves - LOW) / 0.35 - 0.5))
    north, west = FIELD.offsets(part.stars.ra, part.stars.dec)
    bright = (light > 1) & (np.maximum(np.abs(north), np.abs(west)) < FIELD.size / 2)
    assert np.count_nonzero(bright) > 10
    wrong = np.abs(part.amounts[:, bright] / true[:, bright] - 1)
    assert np.median(wrong) < 0.01
    assert wrong.max() < 0.06


def test_the_condition_of_an_image_is_measured(sky: Sky):
    # Other images show the field at the same wavelengths as these two. Otherwise it is not clear
    # whether an image is brighter, or all stars are brighter at its wavelengths.
    bad = {3: [0.05, 0.12, -0.08, 0.06, 0.04, 0.02, 0.01], 18: [-0.04, 0, 0.1, 0, 0.08, 0, 0.02]}
    pieces = replace(sky, condition=bad).images()

    part = only_part(fit(pieces, sky))

    for k, true in bad.items():
        np.testing.assert_allclose(part.condition[k], true, atol=0.015)
    others = np.delete(part.condition, list(bad), axis=0)
    assert np.abs(others).max() < 0.015
    rest = (part.rest / np.sqrt(part.variance))[part.stack.good]
    assert np.std(rest) == pytest.approx(1, abs=0.06)


@pytest.mark.parametrize(("north", "west"), [(4, -7), (4.5, -7), (4.5, -6.5), (4.3, -6.8)])
def test_unknown_fixed_light_disappears(sky: Sky, north: float, west: float):
    """It may be at any place between the usual points of the model."""
    galaxy = sky.add(north, west, 0.4)

    whole = fit(galaxy.images(), sky)

    part = only_part(whole)
    z = signal(*part.remaining({}))
    without = (0.4 / part.stack.noise) * np.sqrt(
        8 * np.sum(SHAPES.shares(np.zeros((1, 2)) + 99) ** 2)
    )
    assert without > 30
    assert np.abs(z[near(4, -7)]).max() < 3.5


def test_a_rest_of_the_glow_disappears(sky: Sky):
    """In crowded fields the glow of a single image is not known well."""
    pieces = sky.images()
    rows, columns = np.indices(pieces[0].glow.shape)
    for k, piece in enumerate(pieces):
        band = np.exp(-(((rows - 25 - 3 * (k % 10)) / 12) ** 2)) * (1 + columns / 80)
        wrong = (piece.glow + (-1) ** k * 0.02 * band).astype(np.float32)
        pieces[k] = replace(piece, glow=wrong)

    part = only_part(fit(pieces, sky))

    rest = (part.rest / np.sqrt(part.variance))[part.stack.good]
    assert np.std(rest) == pytest.approx(1, abs=0.05)


def test_the_halo_of_a_star_may_differ_from_image_to_image(sky: Sky):
    bright = sky.add(2, -3, 3000)
    pieces = bright.images()
    for k, piece in enumerate(pieces):
        exposure = piece.exposure
        star = exposure.pixel(bright.ra[-1:], bright.dec[-1:])[0]
        rows, columns, shares = halo().light(star, exposure.image.shape)
        image = exposure.image.copy()
        image[rows, columns] += 3000 * 0.3 * np.cos(k) * shares
        pieces[k] = replace(piece, exposure=replace(exposure, image=image))

    part = only_part(fit(pieces, bright))

    away = np.hypot(*(np.indices((80, 80)) - np.array(at(2, -3))[:, None, None]))
    ring = (away > 8) & (away < 16)
    assert np.abs(signal(*part.remaining({}))[ring]).max() < 4
    learned = part.factor[:, *INSIDE][:, ring]
    assert np.median(learned) < 1.1  # otherwise the rest of the halo counts as noise


def with_galaxy(sky: Sky, brightness: float) -> Sky:
    for north, west in np.argwhere(np.ones((19, 19))) - 9.0:
        light = brightness * np.exp(-np.hypot(north, west) / 5)
        sky = sky.add(6 + north, -6 + west, light)
    return sky


def test_a_bright_galaxy_disappears(sky: Sky):
    """No star explains its pixels. They are far beyond the noise, but the same in all images."""
    part = only_part(fit(with_galaxy(sky, 0.5).images(), sky))

    z = signal(*part.remaining({}))
    assert part.stack.light.max() > 30 * part.stack.noise
    assert np.abs(z).max() < 3.5


def test_a_very_bright_galaxy_does_not_disturb_the_whole_field(sky: Sky):
    part = only_part(fit(with_galaxy(sky, 50).images(), sky))

    assert np.mean(part.factor[:, *INSIDE]) < 1.3


def test_the_light_of_a_galaxy_is_not_taken_for_smeared_stars(sky: Sky):
    part = only_part(fit(with_galaxy(sky, 5).images(), sky))

    assert np.abs(part.condition).max() < 0.02
    assert np.abs(signal(*part.remaining({}))).max() < 3.5


def test_a_flash_in_one_image_is_no_fixed_light(sky: Sky, calm: FixedSky):
    pieces = sky.images()
    exposure = pieces[14].exposure
    ((row, column),) = np.rint(exposure.pixel(*np.array(place(-5, 9))[:, None])).astype(int)
    image = exposure.image.copy()
    image[row - 1 : row + 2, column - 1 : column + 2] += 3
    pieces[14] = replace(pieces[14], exposure=replace(exposure, image=image))

    part = only_part(fit(pieces, sky))

    before = only_part(calm)
    assert usual_light(part, -5, 9) == pytest.approx(usual_light(before, -5, 9), rel=0.3)
    np.testing.assert_array_equal(part.places, before.places)


@pytest.mark.parametrize(("light", "least"), [(0.05, 1.7), (10.0, 1000)])
def test_a_star_that_changes_between_visits_is_noticed(sky: Sky, light: float, least: float):
    """Gaia does not know it, and it is bright in one of three visits only."""
    pieces = sky.images(THREE_VISITS)
    pieces[8:14] = sky.add(6, 9, light).images(THREE_VISITS)[8:14]

    part = only_part(fit(pieces, sky))

    z = signal(*part.remaining({}))
    row, column = (number + MARGIN for number in at(6, 9))
    more = part.factor[0, row, column] / np.median(part.factor[0])
    assert more > least
    assert np.abs(z).max() < 5


def test_a_moving_planet_stays(sky: Sky, calm: FixedSky):
    before = signal(*only_part(calm).remaining({}))

    part = only_part(fit(planted(sky.images(), 3, 5, 0.13), sky))
    light, weight = part.remaining({})
    measured = light.sum(0) / weight.sum(0)

    row, column = at(3, 5)
    z = signal(light, weight)
    assert z[row, column] > 10
    assert z[row, column] == z.max()
    assert before[row, column] < 4
    # Some of it is lost in the unknown light of the fixed sky.
    assert 0.09 < measured[row, column] < 0.14


def test_a_faint_planet_does_not_change_what_is_learned(sky: Sky, calm: FixedSky):
    before = only_part(calm)

    part = only_part(fit(planted(sky.images(), 3, 5, 0.1), sky))

    np.testing.assert_allclose(part.factor, before.factor, rtol=0.1)
    np.testing.assert_array_equal(part.places, before.places)
    for north, west in ((3, 5), (4, 5), (3, 4), (1, 8)):
        expected = usual_light(before, north, west)
        assert usual_light(part, north, west) == pytest.approx(expected, rel=0.05)


@pytest.mark.parametrize(("north", "west"), [(3, 5), (10, -9)])
@pytest.mark.parametrize("times", [TIMES, THREE_VISITS])
def test_a_brighter_planet_never_hides_itself(sky: Sky, times: list[float], north: int, west: int):
    """At the second place the model allows much unknown light, and explains a part of it."""
    pieces = sky.images(times)

    signals = [
        signal(*only_part(fit(planted(pieces, north, west, light), sky)).remaining({}))
        for light in (0.05, 0.1, 0.2, 0.5, 5.0)
    ]

    found = np.array([one[at(north, west)] for one in signals])
    most = MOST * np.sqrt(8)
    assert (np.diff(found) > -0.02 * most).all()
    assert found[2] > 0.8 * most
    assert found[3:] == pytest.approx(most, rel=0.01)


def test_changed_images_give_the_same_as_a_new_fit(sky: Sky, calm: FixedSky):
    pieces = sky.images()
    changed = planted(pieces, -6, 2, 0.1)

    quick = calm.remaining([piece.exposure for piece in changed])
    new = fit(changed, sky).remaining([piece.exposure for piece in changed])

    a, b = signal(*quick), signal(*new)
    assert a[at(-6, 2)] == pytest.approx(b[at(-6, 2)], rel=0.03)
    assert np.abs(a - b)[near(-6, 2)].max() < 0.5
    # A new fit also measures the condition of the images again.
    assert np.median(np.abs(a - b)) < 0.1
    assert np.abs(a - b).max() < 1
    unchanged = calm.remaining([piece.exposure for piece in pieces])
    assert signal(*unchanged)[at(-6, 2)] < 4


def test_one_image_alone_is_never_enough(sky: Sky, calm: FixedSky):
    pieces = sky.images()
    image = pieces[2].exposure.image.copy()
    image[36:45, 36:45] += 5  # a cosmic ray, far above the noise of 0.01
    pieces[2] = replace(pieces[2], exposure=replace(pieces[2].exposure, image=image))

    light, weight = calm.remaining([piece.exposure for piece in pieces])

    alone = np.abs(light[2]) / np.sqrt(np.maximum(weight[2], 1e-9))
    assert alone.max() == pytest.approx(MOST, rel=1e-3)


def test_more_noise_than_expected_is_noticed(sky: Sky, calm: FixedSky):
    """The noise layers of these images say too little, in all of them and in one even more."""
    pieces = sky.images(noise=1.4)
    loud = sky.image(12, TIMES[12], noise=4)
    pieces[12] = loud

    part = only_part(fit(pieces, sky))

    light, weight = part.remaining({})
    assert np.quantile(np.abs(light / np.sqrt(weight)), 0.683) == pytest.approx(1, abs=0.06)
    # The model explains a part of the noise, so a little less remains than 1.4 and 4 times.
    assert 1.25 < np.median(part.factor[0]) ** 0.5 < 1.45
    assert 3.3 < np.median(part.factor[12]) ** 0.5 < 4.2
    assert np.median(only_part(calm).factor) < 1.05


def test_the_search_is_careful_where_much_is_lost(sky: Sky, calm: FixedSky):
    exposures = [piece.exposure for piece in sky.images() if piece.exposure.name in SEARCHED]
    lost = np.clip(weaker(calm.pictures()), 0, fixedsky.MOST_LOST)
    light, weight = calm.remaining(exposures, None)
    careful, less = calm.for_search(exposures)

    assert np.median(lost) < 0.1
    assert lost.max() > 1
    np.testing.assert_allclose(less, weight / (1 + 0.2 * lost) ** 2, rtol=0.01)
    seen = weight > 0
    np.testing.assert_allclose((careful / less)[seen], (light / weight)[seen])


def test_nothing_is_lost_or_everything():
    weight = np.array([4.0, 1.0, 0.04, 0.0])
    np.testing.assert_allclose(
        fixedsky.magnitudes_lost(weight, 1.0), [-0.753, 0, 1.747, np.inf], atol=0.001
    )


def test_images_without_the_field_do_not_count(sky: Sky, calm: FixedSky):
    known = sky.image(0, TIMES[0]).exposure
    other = replace(known, name="test/other.fits")

    light, weight = calm.remaining([other, known])

    assert light.shape == weight.shape == (2, 80, 80)
    assert not weight[0].any()
    assert weight[1].all()


def test_places_belong_to_the_raster_of_the_field(calm: FixedSky):
    part = only_part(calm)

    light, _ = part.remaining({})

    ra, dec = FIELD.raster(STEP, 80)
    assert light.shape[1:] == ra.shape
    middle = np.array(ra.shape) // 2
    assert (ra[tuple(middle)], dec[tuple(middle)]) == pytest.approx((FIELD.ra, FIELD.dec))
    assert part.stack.side == ra.shape[0] + 2 * MARGIN


def test_the_kept_light_of_a_planet(sky: Sky, calm: FixedSky):
    planet = [piece.exposure for piece in planted(sky.images(), 7, 9, 0.05)]
    ra, dec = (np.full(len(planet), value) for value in place(7, 9))

    kept = calm.kept_light(planet, ra, dec)

    light, weight = calm.remaining(planet)
    before, _ = calm.remaining([piece.exposure for piece in sky.images()])
    row, column = at(7, 9)
    measured = (light - before)[:, row, column].sum() / weight[:, row, column].sum()
    assert 0.7 < kept < 1
    assert measured / 0.05 == pytest.approx(kept, abs=0.05)


def cut(piece: Piece, rows: int) -> Piece:
    """Return only the first rows of an image."""
    here, everywhere = slice(0, rows), slice(0, piece.glow.shape[1])
    return replace(
        piece, exposure=piece.exposure.part(here, everywhere), glow=piece.glow[here, everywhere]
    )


def width(light: np.ndarray, weight: np.ndarray) -> float:
    """Return within how many σ 68 % of the places are."""
    shown = weight > 0
    return float(np.quantile(np.abs(light[shown]) / np.sqrt(weight[shown]), 0.683))


def test_images_may_show_only_a_part_of_the_field(sky: Sky, monkeypatch: pytest.MonkeyPatch):
    """The image in the middle of the list, which is an example for the others, too."""
    # With few images, the usual precision changes the noise by up to 2 %, as much as the limit here.
    monkeypatch.setattr(fixedsky, "USUAL", fixedsky.EXACT)
    pieces = sky.images()
    pieces[3], pieces[11] = cut(pieces[3], 30), cut(pieces[11], 18)

    light, weight = only_part(fit(pieces, sky)).remaining({})

    whole = only_part(fit(sky.images(), sky)).remaining({})
    assert width(light, weight) == pytest.approx(width(*whole), rel=0.02)
    assert 0.1 < np.mean(weight[3] > 0) < 0.6
    assert np.median(weight[0] / whole[1][0]) == pytest.approx(1, abs=0.02)


def test_a_visit_may_show_only_a_part_of_the_field(sky: Sky, calm: FixedSky):
    pieces = [cut(p, 28) if p.exposure.name in SEARCHED else p for p in sky.images()]

    picture = only_part(fit(pieces, sky)).picture()

    assert 0.1 < np.mean(np.isfinite(picture.noise)) < 0.5
    assert picture.quiet == pytest.approx(only_part(calm).picture().quiet, rel=0.05)


def test_a_field_needs_images_that_show_enough_of_it(sky: Sky):
    few = [cut(piece, 18) for piece in sky.images()]

    with pytest.raises(ValueError, match="small part of the field"):
        fit(few, sky)


def without_middle(piece: Piece) -> Piece:
    """Return an image that only shows places at the edge of the field."""
    exposure = piece.exposure
    rows, columns = (
        np.indices(exposure.image.shape) - np.array(exposure.image.shape)[:, None, None] // 2
    )
    flags = np.where(np.hypot(rows, columns) < 33, Flag.HOT, exposure.flags)
    return replace(piece, exposure=replace(exposure, flags=flags))


@pytest.mark.parametrize(
    ("visit", "problem"),
    [(slice(0, 8), "the searched visit"), (slice(8, 22), "no other visit")],
)
def test_both_visits_must_show_the_field(sky: Sky, visit: slice, problem: str):
    pieces = sky.images()
    pieces[visit] = [without_middle(piece) for piece in pieces[visit]]

    with pytest.raises(ValueError, match=problem):
        fit(pieces, sky)


def test_a_detector_needs_both_visits(sky: Sky):
    searched, others = sky.images(TIMES[:8]), sky.images(TIMES)[8:]

    with pytest.raises(ValueError, match="too few images of other visits"):
        fit(searched, sky)
    with pytest.raises(ValueError, match="no image of the searched visit"):
        fit(others, sky)
    with pytest.raises(ValueError, match="there are no images"):
        fit([], sky)
    away = SquareField(FIELD.ra + 1, FIELD.dec, FIELD.size)
    with pytest.raises(ValueError, match="shows the field"):
        FixedSky.fit(away, sky.images(), SEARCHED, sky.stars())


def test_a_detector_that_cannot_be_used_is_named(sky: Sky):
    pieces = sky.images()
    second = replace(pieces[0], exposure=replace(pieces[0].exposure, detector=2, name="second"))
    told = []

    whole = FixedSky.fit(FIELD, [*pieces, second], SEARCHED, sky.stars(), told.append)

    assert whole.skipped == {2: "no image of the searched visit"}
    assert told == ["detector 1: 22 images explained"]


@pytest.mark.parametrize(("memory", "at_once"), [(1e9, 1), (1e12, os.cpu_count())])
def test_detectors_share_the_memory(
    sky: Sky, monkeypatch: pytest.MonkeyPatch, memory: float, at_once: int
):
    """Too many at the same time would stop the computer, and the order must not matter."""
    pieces = sky.images()
    more = [
        replace(piece, exposure=replace(piece.exposure, detector=2, name=f"{name} again"))
        for piece, name in ((piece, piece.exposure.name) for piece in [*pieces, pieces[0]])
    ]
    pools, told = [], []

    def pool(workers: int) -> ThreadPoolExecutor:
        pools.append(workers)
        return ThreadPoolExecutor(workers)

    monkeypatch.setattr(fixedsky, "ThreadPoolExecutor", pool)
    monkeypatch.setattr(fixedsky, "memory", lambda: memory)
    monkeypatch.setattr(fixedsky, "FOR_STAR", 1e6)
    searched = SEARCHED | {f"{name} again" for name in SEARCHED}

    whole = FixedSky.fit(FIELD, [*more, *pieces], searched, sky.stars(), told.append)

    assert pools == [at_once]
    assert [part.stack.detector for part in whole.parts] == [1, 2]
    if at_once == 1:
        assert told == ["detector 2: 23 images explained", "detector 1: 22 images explained"]


def test_a_field_without_known_stars():
    empty = Sky.empty()

    part = only_part(FixedSky.fit(FIELD, empty.images(), SEARCHED, empty.stars()))

    light, weight = part.remaining({})
    assert np.quantile(np.abs(light / np.sqrt(weight)), 0.683) == pytest.approx(1, abs=0.06)


def test_the_parts_of_the_model_add_up(calm: FixedSky):
    part = only_part(calm)

    whole = sum(part.expected(block) for block in range(len(part.model.blocks)))

    np.testing.assert_allclose(whole, part.stack.light - part.rest, atol=1e-5)
    np.testing.assert_allclose(part.expected(0, 1), part.expected(0) + part.expected(1), atol=1e-6)
    np.testing.assert_array_equal(part.expected(-1), part.expected(6))


def test_a_star_that_changes_belongs_to_the_rest_if_the_fit_knows_it(sky: Sky):
    star, later = 5, np.arange(8, 22)
    light = sky.light.copy()
    light[star] *= 3
    pieces = sky.images()[:8] + replace(sky, light=light).images()[8:]
    before = only_part(fit(pieces, sky))
    known = len(before.stars)  # some are too far outside
    ((own_number,),) = np.nonzero(before.stars.number == star)
    factor = np.ones((22, known))
    factor[later, own_number] = 3

    after = before.with_changes(factor)

    def light_of(part: DetectorSky) -> float:
        numbers = part.numbers[part.model.parts[0]]
        return float(np.median(part.star_light.amounts(numbers)[:8, own_number]))

    # The steady part is the light of the first visit, and the rest shows what came later.
    assert light_of(after) == pytest.approx(sky.light[star], rel=0.05)
    shares = after.star_light.shares
    own = [shares[:, k * known + own_number].toarray().ravel() for k in (3, 15)]
    more = [float(after.rest @ share / (share @ share)) for share in own]
    assert more == pytest.approx([0, 2 * sky.light[star]], abs=0.1 * sky.light[star])
    assert after is not before
    assert light_of(before) != pytest.approx(sky.light[star], rel=0.05)


def test_only_a_finished_fit_can_be_repeated(calm: FixedSky):
    part = copy(only_part(calm))
    part.model = Model(part.model.blocks[:-1])

    with pytest.raises(TypeError, match="only a finished fit"):
        part.with_changes(np.ones((22, len(part.stars))))
