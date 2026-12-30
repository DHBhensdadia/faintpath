from dataclasses import replace

import numpy as np
import pytest
from artificial_sky import PIXEL, SEARCHED, TIMES, Sky, bent, moving, place, waves

from faintpath import apart
from faintpath.apart import AROUND, Measurements, Surroundings, measure_apart
from faintpath.field import Piece
from faintpath.flags import Flag
from faintpath.stars import Stars

pytestmark = pytest.mark.usefixtures("artificial")

UNIT = PIXEL**2 * 23.504
"""µJy of a point that has the light 1 in MJy/sr."""
MIDDLE = Sky.empty().add(0, 0, 2)
PAIR = MIDDLE.add(0.6, 0.8, 5)
"""An object, and a brighter star one pixel beside it."""


def without(sky: Sky, *hidden: int) -> Stars:
    """Return the stars of a sky without the object, and without some others."""
    return sky.stars()[~np.isin(np.arange(len(sky.ra)), (0, *hidden))]


def light_of(pieces: list[Piece], stars: Stars, north: float = 0, west: float = 0) -> Measurements:
    """Measure an object at a place, given in pixels from the middle."""
    ra, dec = place(north, west)
    every = np.ones(len(pieces))
    (found,) = measure_apart(pieces, ra * every, dec * every, stars)
    return found


def off(found: Measurements, light: float) -> np.ndarray:
    """Return how far each light is from the truth, in units of its stated noise."""
    return (found.light - light * UNIT) / np.sqrt(found.noise**2 + np.diag(found.shared))


def together(found: Measurements, light: float) -> float:
    """Return how far the mean of all images is from the truth, in units of its stated noise."""
    weight = np.linalg.inv(found.shared + np.diag(found.noise**2)).sum(axis=0)
    return float(weight @ (found.light - light * UNIT) / np.sqrt(weight.sum()))


def test_a_lonely_star_has_its_light_and_its_wavelengths():
    sky = replace(MIDDLE, colour=np.array([0.6]))
    pieces = sky.images(noise=0.1)

    found = light_of(pieces, without(sky))

    assert len(found) == len(TIMES)
    assert found.image.tolist() == [p.exposure.name for p in pieces]
    np.testing.assert_allclose(found.mjd, TIMES)
    for k, piece in enumerate(pieces):
        row, column = np.rint(piece.exposure.pixel(sky.ra, sky.dec)[0]).astype(int)
        wave, band = waves(piece.exposure)[row, column]
        assert (found.wavelength[k], found.band[k]) == pytest.approx((wave, band))
    true = 2 * UNIT * (1 + 0.6 * (found.wavelength - 0.925) / 0.35)
    np.testing.assert_allclose(found.light, true, rtol=0.012)
    np.testing.assert_allclose(found.seen, 1, atol=0.01)
    np.testing.assert_allclose(found.beside, 0, atol=1e-6)
    assert found.scatter == pytest.approx(0.015)


@pytest.mark.parametrize("light", [0.0, 0.05, 20.0])
def test_errors_are_honest(light: float):
    sky = Sky.empty().add(0, 0, light).add(1.3, 0.4, 1).add(-4, 3, 8)

    found = [light_of(sky.images(seed=seed), without(sky)) for seed in range(10)]

    single = np.concatenate([off(one, light) for one in found])
    assert np.mean([together(one, light) for one in found]) == pytest.approx(0, abs=1)
    assert np.std(single) == pytest.approx(1, abs=0.15)


def test_a_bright_neighbour_does_not_add_light():
    found = light_of(PAIR.images(), without(PAIR))

    assert abs(together(found, 2)) < 3
    assert np.std(off(found, 2)) < 1.5
    # At a distance of one pixel, a large part of its light lies on the object.
    assert np.all((found.beside > 1 * UNIT) & (found.beside < 4 * UNIT))
    assert np.all(np.diag(found.shared) > (0.02 * found.beside) ** 2)
    np.testing.assert_allclose(
        found.error**2, found.noise**2 + np.diag(found.shared) + (0.015 * found.light) ** 2
    )


def test_a_star_that_nobody_knows_is_found_and_makes_the_error_larger():
    clean = light_of(MIDDLE.images(), without(MIDDLE))

    hidden = light_of(MIDDLE.add(0.6, 0.8, 1).images(), without(MIDDLE))

    assert np.median(np.diag(hidden.shared)) > 4 * np.median(np.diag(clean.shared))
    assert abs(together(hidden, 2)) < 4
    assert hidden.light.mean() == pytest.approx(2 * UNIT, rel=0.06)  # without it, 1.3 times more


def test_a_change_in_one_image_stays_in_this_image():
    pieces = PAIR.images(noise=0.1)
    brighter = replace(PAIR, light=np.array([3.0, 5.0])).images(noise=0.1)
    pieces[4] = brighter[4]

    found = light_of(pieces, without(PAIR))

    true = np.full(len(pieces), 2 * UNIT)
    true[4] *= 1.5
    np.testing.assert_allclose(found.light, true, rtol=0.05)


def test_a_neighbour_may_change_a_little(monkeypatch: pytest.MonkeyPatch):
    pieces = PAIR.images(noise=0.1)
    pieces[7] = replace(PAIR, light=np.array([2, 5.25])).images(noise=0.1)[7]  # 5 %

    found = light_of(pieces, without(PAIR)).light
    monkeypatch.setattr(apart, "CHANGE", 1e-6)
    never = light_of(pieces, without(PAIR)).light

    wrong, more_wrong = (light[7] / np.median(light) - 1 for light in (found, never))
    assert 0 < wrong < 0.07
    assert more_wrong > 1.4 * wrong


def test_images_that_are_a_little_off_are_put_right(monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(2)
    shifts = {k: [0, *rng.normal(0, 0.03, 2), 0, 0, 0, 0] for k in range(len(TIMES))}
    pieces = replace(PAIR, condition=shifts).images(noise=0.1)

    found = light_of(pieces, without(PAIR))
    monkeypatch.setattr(apart, "SHIFT", 1e-6)
    believed = light_of(pieces, without(PAIR))

    assert np.std(found.light) < 0.05 * 2 * UNIT
    assert np.std(believed.light) > 1.6 * np.std(found.light)


def test_a_moving_object_is_measured_apart_from_what_is_behind_it():
    behind = Sky.empty().add(30, 30, 1).add(0.5, 0.2, 0.5)  # no list contains this star
    path = lambda mjd: place(0, 0) if mjd < 59998 else place(0, 8)
    pieces = moving(behind.images(), path, 0.3)
    ra, dec = np.array([path(p.exposure.mjd) for p in pieces]).T
    ra[8:] += 1  # in the other visit it was somewhere else

    found = measure_apart(pieces, ra, dec, without(behind, 1))

    assert [len(part) for part in found] == [2, 6]
    assert {name for part in found for name in part.image} == SEARCHED
    for part in found:
        assert abs(together(part, 0.3)) < 3
        assert np.median(part.light) == pytest.approx(0.3 * UNIT, rel=0.2)


def test_an_image_without_the_middle_of_the_object_is_marked():
    pieces = MIDDLE.images()
    row, column = np.rint(pieces[3].exposure.pixel(MIDDLE.ra, MIDDLE.dec)[0]).astype(int)
    flags = pieces[3].exposure.flags.copy()
    flags[row, column] = Flag.HOT
    pieces[3] = replace(pieces[3], exposure=replace(pieces[3].exposure, flags=flags))

    found = light_of(pieces, without(MIDDLE))

    assert found.seen[3] == 0
    assert found.seen[[2, 4]] == pytest.approx(1, abs=0.01)


def test_a_damaged_pixel_is_left_out():
    pieces = MIDDLE.images()
    row, column = np.rint(pieces[3].exposure.pixel(MIDDLE.ra, MIDDLE.dec)[0]).astype(int)
    image = pieces[3].exposure.image.copy()
    image[row + 1, column] += 3
    pieces[3] = replace(pieces[3], exposure=replace(pieces[3].exposure, image=image))

    found = light_of(pieces, without(MIDDLE))

    assert found.light[3] == pytest.approx(2 * UNIT, rel=0.05)
    assert 0.6 < found.seen[3] < 0.95


def test_images_that_do_not_show_the_place_are_not_measured():
    edge = Sky.empty().add(43, 0, 2)
    pieces = edge.images()
    inside = [
        np.all((p.exposure.pixel(edge.ra, edge.dec)[0] > -0.5) & _within(p, edge)) for p in pieces
    ]

    ra, dec = place(43, 0)
    every = np.ones(len(pieces))
    found = Measurements.joined(measure_apart(pieces, ra * every, dec * every, without(edge)))

    assert 0 < sum(inside) < len(pieces)
    shown = [p.exposure.name for p, k in zip(pieces, inside, strict=True) if k]
    assert found.image.tolist() == shown


def test_an_object_can_be_far_away_from_an_image():
    straight = Sky.empty().image(0, 60000)
    piece = replace(straight, exposure=bent(straight.exposure))
    ra, dec = np.random.default_rng(2).uniform([[0], [-90]], [[360], [90]], (2, 50))

    assert not any(
        apart._shows(piece, *spot) for spot in zip(ra.tolist(), dec.tolist(), strict=True)
    )
    (inside,) = np.transpose(piece.exposure.position(np.array([[3.0, 3.0]]))).tolist()
    assert apart._shows(piece, *inside)


def test_a_world_that_was_far_away_at_other_visits():
    sky = Sky.empty().add(0, 0, 2)
    pieces = [replace(piece, exposure=bent(piece.exposure)) for piece in sky.images()]
    early = np.array([piece.exposure.name not in SEARCHED for piece in pieces])
    ra, dec = (
        np.where(early, far, here) for far, here in zip((200, -60), place(0, 0), strict=True)
    )

    (found,) = measure_apart(pieces, ra, dec, without(sky, 0))

    assert len(found) == np.sum(~early)
    assert np.isfinite(found.light).all()


def _within(piece: Piece, sky: Sky) -> np.ndarray:
    return piece.exposure.pixel(sky.ra, sky.dec)[0] < np.array(piece.exposure.image.shape) - 0.5


def test_measurements_are_joined_and_chosen():
    first, second = (light_of(MIDDLE.images(seed=k), without(MIDDLE)) for k in (1, 2))

    both = Measurements.joined([first, second])
    some = both[np.array([1, 25])]

    count = len(TIMES)
    assert len(both) == 2 * count
    np.testing.assert_array_equal(both.shared[:count, :count], first.shared)
    np.testing.assert_array_equal(both.shared[count:, count:], second.shared)
    assert not both.shared[:count, count:].any()
    assert some.light.tolist() == [first.light[1], second.light[3]]
    assert some.shared.shape == (2, 2)
    assert np.diag(some.shared).tolist() == [first.shared[1, 1], second.shared[3, 3]]


def test_a_factor_for_each_image():
    pieces = MIDDLE.images(noise=0.5)
    found = light_of(pieces, without(MIDDLE))
    factor = np.linspace(0.5, 2, len(found))

    after = found.times(factor)

    np.testing.assert_allclose(after.light, found.light * factor)
    np.testing.assert_allclose(after.noise / after.light, found.noise / found.light)
    np.testing.assert_allclose(after.beside, found.beside * factor)
    np.testing.assert_allclose(np.diag(after.shared), np.diag(found.shared) * factor**2)
    assert after.shared[2, 5] == pytest.approx(found.shared[2, 5] * factor[2] * factor[5])


@pytest.mark.parametrize(("left", "exact"), [(0, 1), (1, 1), (1, 1e-8), (3, 1)])
def test_a_place_where_almost_no_pixel_is_left(left: int, exact: float):
    # The middle of a very bright star: only its edge is good, or not even this. One pixel cannot
    # tell the star from the sky, however small its noise is.
    pieces = []
    for piece in PAIR.images(noise=0.5):
        image = np.full_like(piece.exposure.image, np.nan)
        image[40 : 40 + left, 40 : 40 + left] = piece.exposure.image[40 : 40 + left, 40 : 40 + left]
        variance = piece.exposure.variance * exact
        pieces.append(
            replace(piece, exposure=replace(piece.exposure, image=image, variance=variance))
        )

    (part,) = measure_apart(
        pieces, *(np.full(len(pieces), v) for v in place(0, 0)), without(PAIR)
    ) or [None]

    if part is not None:
        assert (part.seen < 0.9).all()
        assert (part.noise > (1e4 if left < 2 else 10)).all()


def test_only_stars_whose_light_arrives_are_neighbours():
    around = apart.Surroundings(MIDDLE.images(TIMES[:1]), *place(0, 0))
    exposure = around.exposures[0]
    away = np.array([3, AROUND + 1, AROUND + 5, AROUND + 5, AROUND + 9])
    rows = np.rint(exposure.pixel(MIDDLE.ra, MIDDLE.dec)) + np.outer(away, [1, 0])
    ra, dec = exposure.position(rows)
    stars = without(MIDDLE.add(1, 1, 1))[np.zeros(5, int)]
    stars = replace(stars, ra=ra, dec=dec, g=np.array([19, 19, 19, 12.0, 12.0]))

    found = [len(around.neighbours(stars[k : k + 1])[0]) for k in range(5)]
    # A bright star comes first, and of two equal ones the closer one.
    ordered = around.neighbours(replace(stars, number=np.arange(5))[::-1])[0].number

    assert found == [1, 1, 0, 1, 0]
    assert ordered.tolist() == [3, 0, 1]


def test_a_crowded_place(monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(7)
    sky = MIDDLE
    for north, west, light in zip(
        *rng.uniform(-7, 7, (2, 150)), np.exp(rng.normal(size=150)), strict=True
    ):
        sky = sky.add(north, west, light)
    stars = replace(without(sky), g=20 - 2.5 * np.log10(sky.light[1:]))

    every = light_of(sky.images(), stars)
    monkeypatch.setattr(apart, "MOST", 30)
    around = apart.Surroundings(sky.images(), *place(0, 0))
    few = light_of(sky.images(), stars)

    assert len(around.known(stars)) == 30 + apart.GROUPS
    assert abs(together(every, 2)) < 3
    assert abs(together(few, 2)) < 3
    assert np.std(off(few, 2)) < 1.5
    # The stars without a spectrum of their own are not forgotten. Their groups give their light.
    assert few.beside == pytest.approx(every.beside, rel=0.1)
    near, places = around.neighbours(stars)
    light = 10 ** (-0.4 * near.g[30:]) @ around.shares(places[30:], halo=False)[:, 0]
    groups = around.known(stars).shares[30:, 0].T
    np.testing.assert_allclose(
        groups @ np.linalg.lstsq(groups, light)[0], light, atol=1e-6 * light.max()
    )


def test_a_bright_object_does_not_get_the_fine_raster(monkeypatch: pytest.MonkeyPatch):
    asked, usual = [], apart.Surroundings.raster

    def raster(self: apart.Surroundings, *, fine: bool) -> np.ndarray:
        asked.append((fine, len(usual(self, fine=fine))))
        return usual(self, fine=fine)

    monkeypatch.setattr(apart.Surroundings, "raster", raster)
    for light in (0.5, 50):
        sky = Sky.empty().add(0, 0, light)
        light_of(sky.images(), without(sky))

    assert asked == [(True, 15**2 - 9 + 25), (False, 15**2)]


def test_a_star_so_bright_that_no_pixel_shows_the_noise_of_the_sky():
    """The noise that the light of the star is expected to have is larger than the stated one."""
    pieces = [
        replace(piece, exposure=replace(piece.exposure, variance=piece.exposure.variance * 0.5))
        for piece in Sky.empty().add(0, 0, 3e5).images(noise=0)
    ]
    for piece in pieces:
        middle = np.rint(piece.exposure.pixel(*(np.array([v]) for v in place(0, 0)))[0]).astype(int)
        rows, columns = np.indices(piece.exposure.image.shape)
        far = np.hypot(rows - middle[0], columns - middle[1]) > 3
        near = np.maximum(np.abs(rows - middle[0]), np.abs(columns - middle[1])) < 12
        piece.exposure.image[far & near] = np.nan

    found = light_of(pieces, Sky.empty().stars())

    np.testing.assert_allclose(found.light, 3e5 * UNIT, rtol=0.05)
    assert np.isfinite(found.noise).all()
    quiet = Surroundings(pieces, *place(0, 0)).quiet
    assert quiet.min() > 0.05 * np.median(pieces[0].exposure.variance)
