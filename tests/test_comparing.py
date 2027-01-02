from dataclasses import replace
from functools import cache

import numpy as np
import pytest
from artificial_sky import FIELD, PIXEL, SEARCHED, Sky, planted
from test_painting import FIRST, LAST, UNIT, at, few_stars, without_middle

from faintpath import comparing
from faintpath.comparing import Change, Comparison, Look, changes, difference, why_not
from faintpath.field import Piece
from faintpath.fixedsky import FixedSky
from faintpath.painting import Painter
from faintpath.stack import STEP

pytestmark = pytest.mark.usefixtures("artificial")

SKY = few_stars()


def painter(pieces: list[Piece], sky: Sky = SKY, detector: int = 1) -> Painter:
    (part,) = FixedSky.fit(FIELD, pieces, SEARCHED, sky.stars()).parts
    part.stack.detector = detector
    return Painter(part)


def compared(painter: Painter) -> Comparison:
    return Comparison.of(painter, painter.paint(FIRST), painter.paint(LAST))


@cache
def calm() -> Comparison:
    return compared(painter(SKY.images(seed=1)))


def in_two_detectors(change) -> list[Comparison]:
    """Return the comparisons of two detectors. The function gets the number of each."""
    return [compared(painter(change(k), detector=k)) for k in (1, 2)]


def with_star(star: int, factor: float, seed: int) -> list[Piece]:
    light = SKY.light * np.where(np.arange(len(SKY.light)) == star, factor, 1)
    return SKY.images(seed=seed)[:8] + replace(SKY, light=light).images(seed=seed)[8:]


def test_nothing_is_listed_if_nothing_changed():
    second = compared(painter(SKY.images(seed=2), detector=2))

    assert changes([calm(), second]) == []
    assert why_not(calm().earlier, calm().later) is None


def test_the_noise_of_a_difference_is_right():
    result = calm().difference

    signal = result.signal[np.isfinite(result.signal)]
    assert np.std(signal) == pytest.approx(1, abs=0.15)
    assert np.mean(np.abs(signal) > 3) < 0.01
    assert result.more_noise < 1.2
    assert comparing.LEAST_ERROR <= result.star_error < 0.03
    points = calm().point_signal
    assert np.nanstd(points) == pytest.approx(1, abs=0.2)
    assert np.std(calm().star_change / calm().star_noise) == pytest.approx(1, abs=0.35)


def test_a_star_has_an_error_that_grows_with_its_light():
    earlier, later = (replace(p, stars=100 * p.stars) for p in (calm().earlier, calm().later))

    result = difference(earlier, later)

    middle, empty = at(0, 0), at(4, -5)
    assert result.noise[middle] > result.star_error * later.stars[middle]
    assert result.noise[middle] > 5 * result.noise[empty]


def test_a_star_that_only_one_visit_measured_is_not_compared():
    brighter = with_star(0, 1.5, seed=1)
    result = compared(painter(brighter[:8] + without_middle(brighter[8:], 1)))

    assert np.isfinite(result.earlier.brighter[0]) != np.isfinite(result.later.brighter[0])
    north, west = STEP * (np.indices(result.difference.light.shape) - 40)
    away = np.hypot(north, west)
    assert np.isnan(result.difference.light[away < 9]).all()  # white, and not a change
    assert np.isfinite(result.difference.light[away > 21]).mean() > 0.95
    assert np.nanmax(np.abs(result.difference.signal[away < 30])) < 5


def test_a_picture_is_less_certain_where_its_images_disagree():
    pieces = SKY.images(seed=1)
    pieces[3] = planted([pieces[3]], 4, -5, 1.0)[0]  # in one of eight images

    result = compared(painter(pieces))

    row, column = at(4, -5)
    assert result.before.apart[row, column] > 3
    assert result.after.apart[row, column] < 1.5
    more = result.difference.noise / calm().difference.noise
    assert more[row, column] > 2
    assert np.nanmedian(more) == pytest.approx(1, abs=0.05)


def test_a_star_that_became_brighter_is_listed_with_its_light():
    found = changes(in_two_detectors(lambda seed: with_star(1, 1.4, seed)))

    (change,) = found
    assert (change.kind, change.stars, change.confirmed) == ("star", (1,), True)
    assert (change.north, change.west) == pytest.approx((10 * PIXEL, 10 * PIXEL), abs=0.2)
    assert {look.detector for look in change.looks} == {1, 2}
    look = change.looks[0]
    assert look.after - look.before == pytest.approx(0.4 * 3 * UNIT, abs=3 * look.noise)
    assert look.signal > comparing.CERTAIN
    assert change.signal == look.signal


def test_a_star_that_became_fainter_has_a_negative_signal():
    (change,) = changes(in_two_detectors(lambda seed: with_star(2, 0.6, seed)))

    assert change.stars == (2,)
    assert change.looks[0].signal < -comparing.CERTAIN


def test_something_that_is_gone():
    found = changes(in_two_detectors(lambda seed: planted(SKY.images(seed=seed), 4, -5, 0.2)))

    (change,) = found
    assert (change.kind, change.stars, change.confirmed) == ("gone", (), True)
    assert (change.north, change.west) == pytest.approx((4 * PIXEL, -5 * PIXEL), abs=1.5)
    # No image counts more than 4 σ, so a part of its light is missing here.
    look = change.looks[0]
    assert 0.5 * 0.2 * UNIT < look.before - look.after < 1.1 * 0.2 * UNIT


def test_what_moved_is_one_change():
    def moves(seed: int) -> list[Piece]:
        other = SKY.add(-1, -5, 0.2).images(seed=seed)
        return planted(SKY.images(seed=seed), 4, -5, 0.2)[:8] + other[8:]

    (change,) = changes(in_two_detectors(moves))

    assert change.kind == "moved"
    assert (change.north, change.west) == pytest.approx((-1 * PIXEL, -5 * PIXEL), abs=1.5)
    assert change.distance == pytest.approx(5 * PIXEL, abs=2)
    assert change.confirmed


def test_a_known_star_that_moves():
    stars, still = SKY.stars(), np.zeros(len(SKY.ra))
    speed = 9.0  # arcseconds in a year
    motion = np.where(np.arange(len(still)) == 3, speed, 0)
    stars = replace(stars, motion_east=still, motion_north=1000 * motion, epoch=still + 2023.16)
    later = replace(SKY, dec=SKY.dec + motion * 187.5 / 365.25 / 3600)
    pieces = SKY.images()[:8] + later.images()[8:]
    (part,) = FixedSky.fit(FIELD, pieces, SEARCHED, stars).parts

    (change,) = changes([compared(Painter(part))])

    assert (change.kind, change.stars, change.confirmed) == ("motion", (3,), True)
    assert change.distance == pytest.approx(speed * 187.5 / 365.25, abs=0.1)
    assert abs(change.looks[0].signal) < comparing.CERTAIN  # it is as bright as before


def test_changes_at_the_edge_are_not_listed():
    def outside(seed: int) -> list[Piece]:
        return planted(SKY.images(seed=seed), 3.7, 40 / 2 - 1, 0.4)

    assert changes(in_two_detectors(outside)) == []


def test_a_group_is_found_by_its_stars():
    one = calm()

    first, brightest = one.star([1]), one.star([0])
    assert first is not None
    assert brightest is not None
    assert first.before == pytest.approx(3 * UNIT, rel=0.05)
    assert brightest.before == pytest.approx(4 * UNIT, rel=0.05)
    assert one.star([0, 1]) is None  # another detector may see them closer together


def test_a_place_that_was_not_measured_has_no_look():
    row, column = at(4, -5)
    light = calm().before.light.copy()
    light[row - 3 : row + 4, column - 3 : column + 4] = np.nan
    empty = replace(calm().before, light=light, noise=light, calm=light)

    assert calm().point(row, column) is not None
    assert replace(calm(), before=empty).point(row, column) is None


def looks(*signals: float) -> tuple[Look, ...]:
    return tuple(Look(k + 1, 0, signal, 1) for k, signal in enumerate(signals))


@pytest.mark.parametrize(
    ("kind", "signals", "detectors", "confirmed"),
    [
        ("new", (7, 4), 2, True),
        ("new", (7, 2.5), 2, False),
        ("new", (7, 4, -3.5), 3, False),  # one shows the opposite
        ("gone", (-7, -4, 2), 3, True),
        ("gone", (-7, 4), 2, False),
        ("new", (7,), 1, True),  # nobody else was asked
        ("new", (7,), 3, False),
        ("star", (7,), 3, True),
        ("star", (7, 1), 3, False),
        ("motion", (), 3, True),
    ],
)
def test_a_second_detector_confirms(kind: str, signals: tuple, detectors: int, confirmed: bool):
    change = Change(kind, 0, 0, looks(*signals), detectors=detectors)

    assert change.confirmed == confirmed
    assert change.signal == (abs(signals[0]) if signals else 0)


def gone_and_new(distance: float, light: float) -> list[Change]:
    return [
        Change("gone", 0, 0, looks(-10, -6), detectors=2),
        Change("new", 0, distance, looks(light, 6), detectors=2),
    ]


def test_only_things_that_fit_together_are_joined():
    (moved,) = comparing._moved(gone_and_new(30, 12))
    assert (moved.kind, moved.west, moved.distance, moved.signal) == ("moved", 30, 30, 12)

    assert len(comparing._moved(gone_and_new(70, 12))) == 2  # too far
    assert len(comparing._moved(gone_and_new(30, 25))) == 2  # much brighter


def test_the_nearest_ones_are_joined():
    first, near = gone_and_new(20, 10)
    far = replace(near, west=40)

    found = comparing._moved([first, far, near])

    assert {(change.kind, change.west) for change in found} == {("new", 40), ("moved", 20)}


def test_visits_that_cannot_be_compared():
    painter = calm().painter
    few, one = painter.paint(FIRST[:5]), painter.paint(FIRST[:1])
    earlier, later = calm().earlier, calm().later

    assert "the earlier visit has only 5 images, and 6 are needed" in str(why_not(few, later))
    assert "the later visit has only 1 image," in str(why_not(earlier, one))
    noise = np.where(np.arange(80) < 45, np.nan, earlier.noise)
    reason = str(why_not(replace(earlier, noise=noise), later))
    assert "both visits show only 44 % of the field" in reason
    wavy = later.light + 0.02 * np.sin(np.arange(80) / 3)
    reason = str(why_not(earlier, replace(later, light=wavy)))
    assert "times larger than the noise everywhere" in reason


def test_larger_errors_beside_a_bright_star_are_noticed():
    rng = np.random.default_rng(1)
    signal = rng.normal(size=(80, 80))
    signal[:30, :30] *= 4

    scale = comparing._surroundings(signal)

    assert scale.shape == signal.shape
    assert scale[5, 5] == pytest.approx(4, rel=0.2)
    assert scale[70, 70] == pytest.approx(1, abs=0.15)
    np.testing.assert_allclose(comparing._surroundings(np.full((80, 80), np.nan)), 1)


def test_what_we_look_for_is_not_noise():
    rng = np.random.default_rng(1)
    signal = rng.normal(size=(80, 80))
    calm = comparing._surroundings(signal)
    rows, columns = np.indices(signal.shape)
    for column, light in ((6, 20), (13, -20)):
        signal += light * np.exp(-0.5 * ((rows - 10) ** 2 + (columns - column) ** 2) / 1.5**2)

    assert comparing._surroundings(signal)[10, 10] == pytest.approx(calm[10, 10], rel=0.1)


def test_two_bright_places_are_a_sign_of_more_noise():
    """In a crowd, errors come in groups. Only something that moved has places of both signs."""
    rng = np.random.default_rng(1)
    rows, columns = np.indices((80, 80))
    spots = [
        20 * np.exp(-0.5 * ((rows - 10) ** 2 + (columns - column) ** 2) / 1.5**2)
        for column in (5, 14)
    ]
    signal = rng.normal(size=(80, 80))
    calm = comparing._surroundings(signal)[10, 10]
    assert comparing._surroundings(signal + spots[0])[10, 10] == pytest.approx(calm, rel=0.1)
    assert comparing._surroundings(signal + spots[0] + spots[1])[10, 10] > 1.3 * calm
    assert comparing._surroundings(signal + spots[0] - 0.2 * spots[1])[10, 10] > 1.1 * calm


def test_a_difference_without_stars():
    empty = Sky.empty()
    nothing = compared(painter(empty.images(), empty))

    assert nothing.difference.star_error == comparing.USUAL_ERROR
    assert len(nothing.star_change) == len(nothing.difference.steady) == 0
    assert changes([nothing]) == []


def test_a_difference_knows_where_nothing_was_measured():
    noise = calm().earlier.noise.copy()
    noise[:10] = np.nan

    result = difference(replace(calm().earlier, noise=noise), calm().later)

    assert np.isnan(result.light[:10]).all()
    assert np.isfinite(result.light[10:]).all()
