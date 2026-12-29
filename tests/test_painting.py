from dataclasses import replace
from functools import cache

import numpy as np
import pytest
from artificial_sky import FIELD, HIGH, LOW, PIXEL, SEARCHED, TIMES, Sky, place, planted

from faintpath import cosmic_rays, painting
from faintpath.field import Piece
from faintpath.fixedsky import FixedSky
from faintpath.flags import Flag
from faintpath.painting import Painter, Painting, hollow
from faintpath.stack import STEP

pytestmark = pytest.mark.usefixtures("artificial")

FIRST, LAST = np.arange(8), np.arange(8, 22)
"""The images of both visits."""
SIDES = (0, 1), (0, -1), (1, 0), (-1, 0)
UNIT = PIXEL**2 * 23.504
"""µJy of a point that has the light 1 in MJy/sr."""


def painter(pieces: list[Piece], sky: Sky) -> Painter:
    (part,) = FixedSky.fit(FIELD, pieces, SEARCHED, sky.stars()).parts
    return Painter(part)


def few_stars() -> Sky:
    """Return stars far from each other, the brightest ones first, and many around the field."""
    sky = Sky.empty()
    spots = [(0, 0), (10, 10), (-10, 10), (10, -10), (-10, -10), (13, 0)]
    for (north, west), light in zip(spots, (4, 3, 2, 1.5, 1, 0.8), strict=True):
        sky = sky.add(north, west, light)
    for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False).tolist():
        sky = sky.add(18 * np.cos(angle), 18 * np.sin(angle), 2)
    colour = np.random.default_rng(5).uniform(-0.5, 0.5, 16)
    return replace(sky, colour=np.concatenate([[0.5, -0.5, 0.3, 0, -0.3, 0.6], colour]))


def clear(sky: Sky) -> list[Piece]:
    """Return images with much less noise than they state, so that small errors can be seen."""
    return sky.images(noise=0.1)


@cache
def calm(noise: float = 0.1) -> Painter:
    """Return a sky where nothing changes."""
    return painter(few_stars().images(noise=noise), few_stars())


def at(north: float, west: float) -> tuple[int, int]:
    """Return row and column of a place in a picture, given in pixels from the middle."""
    row, column = np.rint(np.array([north, west]) * PIXEL / STEP).astype(int) + 40
    return int(row), int(column)


def peak(picture: np.ndarray, north: float, west: float) -> float:
    row, column = at(north, west)
    return float(np.nanmax(picture[row - 1 : row + 2, column - 1 : column + 2]))


def group_of(painter: Painter, star: int) -> int:
    """Return the number of the group with this star."""
    return next(k for k, group in enumerate(painter.groups) if star in group)


def brighter(sky: Sky, star: int, factor: float) -> list[Piece]:
    """Return images in which a star is brighter in the second visit."""
    light = sky.light.copy()
    light[star] *= factor
    return clear(sky)[:8] + clear(replace(sky, light=light))[8:]


def test_steady_stars_look_steady():
    first, last = (calm().paint(images) for images in (FIRST, LAST))

    for spot in ((0, 0), (10, 10), (-10, 10)):
        assert peak(last.light, *spot) == pytest.approx(peak(first.light, *spot), rel=0.015)
    assert first.measured.all()
    assert last.measured.all()
    assert np.median(first.noise / last.noise) == pytest.approx(np.sqrt(14 / 8), rel=0.05)


def test_the_noise_of_a_picture_is_right():
    first, last = (calm(noise=1).paint(images) for images in (FIRST, LAST))

    empty = first.stars < 0.1 * first.noise
    signal = (last.light - first.light)[empty] / np.hypot(first.noise, last.noise)[empty]

    assert np.std(signal) == pytest.approx(1, abs=0.1)


def test_a_star_has_its_own_light():
    calm_light, sky = calm().star_light, few_stars()
    waves = [np.median(frame.wavelength) for frame in calm().sky.stack.frames]
    middle = (np.exp(np.log([min(waves), max(waves)]).mean()) - (LOW + HIGH) / 2) / (HIGH - LOW)

    true = UNIT * sky.light * (1 + sky.colour * middle)
    np.testing.assert_allclose(calm_light[:5], true[:5], rtol=0.025)
    picture = calm().paint(FIRST)
    alone = [picture.group_light[group_of(calm(), star)] for star in range(5)]
    np.testing.assert_allclose(alone, calm_light[:5], rtol=0.02)
    assert calm().point_light(picture.stars)[at(0, 0)] == pytest.approx(calm_light[0], rel=0.03)


def test_a_wavelength_that_was_seen_often_does_not_count_more():
    sky = few_stars()
    longest = int(np.argmax([np.median(f.wavelength) for f in calm().sky.stack.frames]))
    often = [sky.image(longest, TIMES[-1] + 1 + k, noise=0.1) for k in range(20)]

    crowded = painter([*sky.images(noise=0.1), *often], sky)

    assert crowded.channels == calm().channels
    np.testing.assert_allclose(crowded.star_light[:5], calm().star_light[:5], rtol=0.01)


@pytest.mark.parametrize("factor", [0.7, 1.05, 1.5, 3])
def test_a_star_that_changes_is_shown_with_its_light(factor: float):
    changed = painter(brighter(few_stars(), 1, factor), few_stars())

    first, last = (changed.paint(images) for images in (FIRST, LAST))

    seen = peak(last.light, 10, 10) / peak(first.light, 10, 10)
    assert seen == pytest.approx(factor, rel=0.02)
    assert (1 + last.brighter[1]) / (1 + first.brighter[1]) == pytest.approx(factor, rel=0.02)
    for other in ((0, 0), (-10, 10)):
        assert peak(last.light, *other) == pytest.approx(peak(first.light, *other), rel=0.03)


def test_something_new_is_shown_only_when_it_is_there():
    light = 0.1
    changed = painter(planted(clear(few_stars()), 4, -5, light), few_stars())

    first, last = (changed.points(images) for images in (FIRST, LAST))

    row, column = at(4, -5)
    # A part of its light is taken for that of a steady source.
    assert first.light[row, column] - last.light[row, column] == pytest.approx(
        UNIT * light, rel=0.05
    )
    assert first.light[row, column] > 8 * first.noise[row, column]
    assert first.calm[row, column] == pytest.approx(first.light[row, column])
    pictures = [changed.paint(images).light[row, column] for images in (FIRST, LAST)]
    assert changed.point_light(np.array(pictures[0] - pictures[1])) == pytest.approx(
        UNIT * light, rel=0.15
    )


def test_what_a_single_image_shows_is_not_calm():
    pieces = clear(few_stars())
    alone = [planted([piece], 4, -5, 1.0)[0] if k == 3 else piece for k, piece in enumerate(pieces)]
    points = painter(alone, few_stars()).points(FIRST)

    row, column = at(4, -5)
    usual = np.nanmedian(points.noise)
    assert points.light[row, column] > 7 * usual
    assert abs(points.calm[row, column]) < 5 * usual
    # The images disagree about this place, so its light is less certain.
    assert points.noise[row, column] > 4 * usual


def test_no_place_is_darker_than_the_empty_sky():
    north, west = np.meshgrid(*(STEP * (np.arange(200) - 100),) * 2, indexing="ij")
    dark = 5 * np.exp(-0.5 * (np.hypot(north, west - 120) / 100) ** 2)
    points = np.zeros(north.shape)
    points[50, 50], points[100, 140] = 30, 30
    noise = np.random.default_rng(1).normal(0, 0.1, north.shape)

    below = hollow(points + noise - dark)

    assert np.all(below <= 0)
    assert below[100, 139] == pytest.approx(-5, abs=0.7)
    assert abs(below[50, 50]) < 0.3
    assert np.abs(np.diff(below, axis=0)).max() < 0.2  # smooth, so all points keep their light
    light = points + 1 + noise
    assert np.all(hollow(light) == 0)
    assert np.all(hollow(np.full((40, 40), np.nan)) == 0)


def test_unknown_light_is_added_on_request():
    hidden = few_stars().add(3, 5, 0.2)
    found = painter(clear(hidden), few_stars())

    without, whole = found.points(LAST), found.points(LAST, unknown=True)

    assert abs(without.light[at(3, 5)]) < 0.1 * UNIT * 0.2
    assert whole.light[at(3, 5)] == pytest.approx(UNIT * 0.2, rel=0.05)
    # The picture always shows it.
    seen = found.point_light(np.array(peak(found.paint(LAST).light, 3, 5)))
    assert seen == pytest.approx(UNIT * 0.2, rel=0.15)


def without_middle(pieces: list[Piece], reach: int) -> list[Piece]:
    """Return images in which the pixels around the middle of the field cannot be used."""
    result = []
    for piece in pieces:
        ((row, column),) = piece.exposure.pixel(*(np.array([v]) for v in place(0, 0)))
        flags = piece.exposure.flags.copy()
        rows, columns = (slice(round(v) - reach, round(v) + reach + 1) for v in (row, column))
        flags[rows, columns] |= Flag.OVERFLOW
        result.append(replace(piece, exposure=replace(piece.exposure, flags=flags)))
    return result


def test_paint_and_average_have_the_same_shape():
    listed = few_stars().add(4, -5, 0.5)
    new = painter(planted(clear(few_stars()), 4, -5, 0.5), few_stars())

    # A listed star is painted. What only one visit shows comes from the average of its pixels.
    painted = painter(clear(listed), listed).paint(LAST).stars
    averaged = new.paint(FIRST).light - new.paint(LAST).light

    row, column = at(4, -5)
    for steps, error in ((1, 0.03), (2, 0.01), (3, 0.015)):
        shares = []
        for picture in (painted, averaged):
            around = [picture[row + a * steps, column + b * steps] for a, b in SIDES]
            shares.append(np.mean(around) / picture[row, column])
        assert shares[1] == pytest.approx(shares[0], abs=error)


def test_a_bright_star_is_painted_with_its_whole_halo():
    bright = replace(few_stars(), light=few_stars().light * np.where(few_stars().light == 4, 99, 1))
    stars = painter(clear(bright), bright).paint(LAST).stars

    # 74 arcseconds away, far outside the window of the shape, in a direction without other stars.
    row, column = at(-12, 0)
    assert stars[row, column] > 0
    ring = [stars[at(12 * np.sin(turn), 12 * np.cos(turn))] for turn in (-1.4, -1.57, -1.74)]
    assert np.std(ring) < 0.2 * np.mean(ring)  # round


def test_neighbours_make_each_other_less_certain():
    crowded = few_stars().add(1.8, 0, 4)
    alone, beside = (painter(sky.images(), sky).paint(LAST) for sky in (few_stars(), crowded))

    def noise(picture: Painting, light: float) -> float:
        return float(picture.group_noise[np.argmin(np.abs(picture.group_light - light))])

    assert noise(beside, 4 * UNIT) > 1.1 * noise(alone, 4 * UNIT)


def test_the_middle_of_a_very_bright_star_is_painted_but_not_measured():
    found = painter(without_middle(clear(few_stars()), 1), few_stars())
    picture = found.paint(FIRST)

    assert not picture.measured[at(0, 0)]
    assert picture.measured[at(10, 10)]
    assert picture.light[at(0, 0)] > picture.light[at(10, 10)] / 10
    assert np.isnan(picture.brighter[0])
    assert np.isnan(picture.group_light[group_of(found, 0)])
    assert np.isfinite(picture.group_light[group_of(found, 1)])


def test_the_halo_of_a_very_bright_star_can_be_seen_through():
    bright = replace(
        few_stars(), light=few_stars().light * np.where(few_stars().light == 4, 9999, 1)
    )
    picture = painter(without_middle(clear(bright), 1), bright).paint(FIRST)

    away = STEP * np.hypot(*(np.indices(picture.light.shape) - 40))
    assert not picture.measured[away < 18].any()
    assert picture.measured[away > 22].mean() > 0.95


def test_places_without_a_star_and_without_images_stay_empty():
    nothing = Sky.empty()
    picture = painter(without_middle(nothing.images(), 3), nothing).paint(FIRST)

    assert np.isnan(picture.light[at(0, 0)])
    assert picture.count[at(0, 0)] == 0
    assert picture.count[at(10, 10)] == 8
    assert len(picture.brighter) == len(picture.group_light) == 0


def test_one_image_of_many_is_not_enough():
    pieces = Sky.empty().images()
    picture = painter([pieces[0], *without_middle(pieces[1:], 3)], Sky.empty()).paint(FIRST)

    assert picture.count[at(0, 0)] == 1
    assert not picture.measured[at(0, 0)]
    assert picture.measured[at(10, 10)]


def test_stars_that_are_too_close_together_are_one_group():
    sky = few_stars().add(0.6, 0.6, 1.0).add(3, 0, 1.0)
    both = painter(clear(sky), sky)

    assert sorted(np.concatenate(both.groups).tolist()) == list(range(24))
    number, picture = group_of(both, 0), both.paint(FIRST)
    assert both.groups[number].tolist() == [0, 22]  # the brightest one first
    assert picture.group_light[number] == pytest.approx(UNIT * 5, rel=0.03)
    # Together they are known much better than each of them alone.
    assert picture.group_noise[number] < 0.02 * picture.group_light[number]


def test_neighbours_make_the_light_of_a_star_less_certain():
    alone = few_stars()
    crowded = alone.add(10, 11.4, 3.0)
    found = [painter(clear(sky), sky) for sky in (alone, crowded)]
    noise = [one.paint(FIRST).group_noise[group_of(one, 1)] for one in found]

    assert noise[1] > 1.1 * noise[0]


@pytest.mark.parametrize(
    ("factors", "together"),
    [
        ([1.2, 1.21, 1.19, 1.2, 1.22, 1.18, 3.0], 1.2),  # all but one agree
        ([1.2, 0.8, 1.1, 0.9, 1.3, 0.7, 1.1], 1.0),  # they do not agree
        ([1.2, 1.21, 1.19, 1.2], 1.0),  # too few
        ([], 1.0),
    ],
)
def test_a_visit_is_brighter_only_if_the_stars_agree(factors: list[float], together: float):
    assert painting._together(np.array(factors)) == pytest.approx(together, abs=0.01)


def test_a_very_bright_star_that_changes_does_not_change_the_others():
    stars = few_stars()
    stars = replace(stars, light=stars.light * np.where(np.arange(22) == 0, 50, 1))
    changed = painter(brighter(stars, 0, 1.6), stars)

    first, last = (changed.paint(images) for images in (FIRST, LAST))

    ratio = (1 + last.brighter) / (1 + first.brighter)
    assert ratio[0] == pytest.approx(1.6, rel=0.05)
    np.testing.assert_allclose(ratio[1:5], 1, atol=0.03)


def with_hit(piece: Piece, north: float, west: float, light: float) -> tuple[Piece, tuple]:
    """Return an image in which one pixel has more light, and which one it is."""
    ((row, column),) = piece.exposure.pixel(*(np.array([v]) for v in place(north, west)))
    pixel = round(row), round(column)
    image = piece.exposure.image.copy()
    image[pixel] += light
    return replace(piece, exposure=replace(piece.exposure, image=image)), pixel


def test_cosmic_rays_are_found_and_not_painted():
    pieces = clear(few_stars())
    pieces[2], (row, column) = with_hit(pieces[2], 5, -4, 0.8)
    hit = painter(pieces, few_stars())

    frame = hit.sky.stack.frames[2]
    found = np.argwhere(hit.hits[frame.pixels].reshape(frame.wavelength.shape)) + frame.corner
    corner = [pieces[2].exposure.row, pieces[2].exposure.column]
    assert (found - corner).tolist() == [[row, column]]
    assert hit.hits.sum() == 1
    calm_picture, picture = calm().paint(FIRST), hit.paint(FIRST)
    spot = at(5, -4)
    assert picture.light[spot] == pytest.approx(
        calm_picture.light[spot], abs=4 * picture.noise[spot]
    )
    assert picture.count[spot] >= calm_picture.count[spot] - 1


@pytest.mark.parametrize("shift", [0.0, 0.25, 0.5])
def test_points_of_light_are_not_taken_for_cosmic_rays(shift: float):
    pieces = clear(few_stars())
    pieces[2] = planted([pieces[2]], 5 + shift, -4 + shift, 1.0)[0]

    assert not painter(pieces, few_stars()).hits.any()


def test_stars_are_not_taken_for_cosmic_rays():
    changed = painter(brighter(few_stars(), 0, 2), few_stars())

    assert not changed.hits.any()
    assert not cosmic_rays.cosmic_rays(calm().sky).any()


def test_the_painted_picture_knows_its_images():
    picture = calm().paint([3, 1])

    assert isinstance(picture, Painting)
    assert picture.images.tolist() == [3, 1]
    assert picture.detector == 1
    assert picture.light.shape == picture.noise.shape == picture.stars.shape == (80, 80)
    assert np.median(picture.count) == 2
    np.testing.assert_allclose(calm().place(1, np.arange(22)), [10 * PIXEL, 10 * PIXEL], atol=0.1)


def test_the_times_of_the_artificial_visits():
    assert len(TIMES) == len(FIRST) + len(LAST)
