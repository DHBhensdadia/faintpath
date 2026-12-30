from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import pytest
from artificial_sky import PIXEL, SEARCHED, TIMES, Sky, moving, name_of, offer, place
from conftest import VISIT
from test_overfull import camera
from test_target import world

from faintpath import gather as module
from faintpath.apart import Measurements
from faintpath.archive import ArchiveError, ImageEntry
from faintpath.disturbances import CAUSES
from faintpath.field import Piece
from faintpath.gather import (
    LONGEST,
    MOST_IMAGES,
    MOST_STRETCHES,
    NEEDED,
    Gathered,
    Meant,
    Stretch,
    evenly,
    gather,
    stretches,
)
from faintpath.motion import Viewpoints
from faintpath.options import Found
from faintpath.overfull import HALF_FULL, Filling
from faintpath.spectrum import shown
from faintpath.square import SquareField
from faintpath.stars import Stars
from faintpath.target import Target
from faintpath.worlds import World

pytestmark = pytest.mark.usefixtures("artificial")

UNIT = PIXEL**2 * 23.504
"""µJy of a point that has the light 1 in MJy/sr."""
SKY = Sky.empty().add(0, 0, 20).add(5, 6, 8).add(-7, 3, 4)
"""The object, and two neighbours."""
FIELD = SquareField(*place(0, 0), NEEDED)

Path = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


class Moving(World):
    """A world whose path on the sky is given in pixels from the middle of the field."""

    path: Path

    def seen_from(self, views: Viewpoints) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        north, west = self.path(np.atleast_1d(views.mjd))
        places = [place(*both) for both in zip(north.tolist(), west.tolist(), strict=True)]
        ra, dec = np.array(places).reshape(-1, 2).T
        return ra, dec, np.full(len(places), 49.0)


def moving_world(path: Path) -> Target:
    calm = world("Test world")
    body = Moving(calm.name, calm.mjd, calm.place, calm.speed, calm.error)
    object.__setattr__(body, "path", path)
    return Target("Test world", "minor planet", "a test", body)


def still(_: str = "") -> Target:
    """Return the place of the first star, as a typed position."""
    body = replace(SKY.stars()[:1], motion_east=np.zeros(1), motion_north=np.zeros(1))
    return Target("+20.0 +30.0", "position", "a test", body)


def listed(times: np.ndarray, detector: int = 1) -> list[ImageEntry]:
    return [ImageEntry(mjd, detector, f"{detector}/{mjd}", None) for mjd in times.tolist()]


def found(target: Target, entries: list[ImageEntry], detectors: tuple[int, ...] = (1,)) -> Found:
    limits = {"detectors": detectors, "first": None, "last": None}
    return Found(target, FIELD, entries, entries, np.arange(1), 1, 1, stays=False, limits=limits)


@pytest.fixture
def archive(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Return a function that decides which images exist, and which stars are known."""
    return partial(offer, monkeypatch)


def everything(target: Target, pieces: list[Piece], shown: set[str] | None = None) -> Gathered:
    """Measure an object in one field."""
    entries = [ImageEntry(p.exposure.mjd, p.exposure.detector, p.exposure.name, 1) for p in pieces]
    own = [entry for entry in entries if shown is None or entry.name in shown]
    return gather(target, [Stretch(FIELD, own, [e for e in entries if e not in own])])


def test_images_are_chosen_evenly_for_each_detector():
    entries = listed(60000 + np.arange(200.0)) + listed(60000.5 + np.arange(7.0), 4)

    chosen = evenly(entries, 20)

    first = [entry.mjd for entry in chosen if entry.detector == 1]
    assert len(first) == 20
    assert (first[0], first[-1]) == (60000, 60199)
    assert np.ptp(np.diff(first)) <= 1
    assert sum(entry.detector == 4 for entry in chosen) == 7
    assert [entry.mjd for entry in chosen] == sorted(entry.mjd for entry in chosen)
    assert evenly([], 20) == []


def test_an_object_that_stays_has_one_field():
    entries = listed(60000 + np.arange(150) / 10) + listed(60180 + np.arange(150) / 10)

    (part,) = stretches(found(still(), entries))
    (late,) = stretches(found(still(), entries), only=2)

    assert part.field == replace(FIELD, ra=round(FIELD.ra, 5), dec=round(FIELD.dec, 5))
    assert len(part.shown) == MOST_IMAGES
    assert not part.behind
    assert min(entry.mjd for entry in late.shown) == 60180
    assert stretches(found(still(), [])) == []


def test_a_moving_object_is_followed(monkeypatch: pytest.MonkeyPatch):
    # 30 pixels in a day are 185 arcseconds.
    target = moving_world(lambda mjd: (30 * (mjd - 60900), 0 * mjd))
    entries = listed(60900 + np.arange(50) / 10)
    others = listed(61100 + np.arange(60) / 10)
    asked = []

    def images(field: SquareField, **limits: Any) -> list[ImageEntry]:
        asked.append((field, limits["detectors"]))
        return entries + others

    monkeypatch.setattr(module, "find_images", images)

    parts = stretches(found(target, entries))

    assert [entry for part in parts for entry in part.shown] == entries
    assert len(parts) == 4  # 906 arcseconds
    for part in parts:
        ra, dec = target.places(np.array([entry.mjd for entry in part.shown]))
        north, west = part.field.offsets(ra, dec)
        assert np.ptp(north) <= LONGEST
        # Around each place there is as much as around an object that stays.
        assert max(np.abs(north).max(), np.abs(west).max()) + NEEDED / 2 <= part.field.size / 2 + 1
        assert not set(part.behind) & set(part.shown)
        assert set(part.behind) & set(others)
        assert len(part.behind) == 25
    assert [field for field, _ in asked] == [part.field for part in parts]


def test_an_asteroid_that_crosses_very_many_fields(monkeypatch: pytest.MonkeyPatch):
    target = moving_world(lambda mjd: (100 * (mjd - 60900), 0 * mjd))
    entries = listed(60900 + np.arange(80.0))
    monkeypatch.setattr(module, "find_images", lambda *_, **__: listed(61100 + np.arange(60.0)))

    parts = stretches(found(target, entries))

    assert len(parts) == MOST_STRETCHES
    assert parts[0].shown == entries[:1]
    assert parts[-1].shown == entries[-1:]
    assert {len(part.behind) for part in parts} == {11}


@pytest.mark.parametrize(
    ("beside", "known", "away"), [(0.25, True, 1.5375), (0.8, False, 0.0)], ids=["near", "far"]
)
def test_a_typed_position_means_the_star_beside_it(beside: float, *, known: bool, away: float):
    exposures = [SKY.image(k, mjd).exposure for k, mjd in enumerate(TIMES[:3])]
    ra, dec = place(beside, 0)
    target = replace(still(), body=replace(still_body(), ra=np.array([ra]), dec=np.array([dec])))

    meant = Meant.of(target, exposures, SKY.stars())

    assert meant.away == pytest.approx(away, abs=0.01)
    if known:
        assert meant.star is not None
        assert meant.star.number.tolist() == [0]
        assert meant.others.number.tolist() == [1, 2]
        np.testing.assert_allclose(meant.dec, SKY.dec[0], atol=1e-9)
    else:
        assert meant.star is None
        assert len(meant.others) == 3
        np.testing.assert_allclose(meant.dec, dec, atol=1e-9)
    assert meant.together is None


@pytest.mark.parametrize(
    ("speed", "year"), [(200.0, 2000), (0.0, None), (3000.0, None)], ids=["moves", "stays", "gone"]
)
def test_a_star_that_was_at_this_place_in_the_year_2000(speed: float, year: int | None):
    # The other star stays: 8 pixels are 49 arcseconds.
    exposures = [SKY.image(k, mjd).exposure for k, mjd in enumerate(TIMES[:3])]
    motion = np.array([speed, 0, 0])
    stars = replace(
        SKY.stars(), motion_east=0 * motion, motion_north=motion, epoch=0 * motion + 2023.16
    )
    old = replace(still_body(), dec=SKY.dec[:1] - speed * 23.16 / 3.6e6)

    meant = Meant.of(replace(still(), body=old), exposures, stars)

    assert meant.year == year
    if year:
        assert meant.star is not None
        assert meant.star.number.tolist() == [0]
        assert meant.away == pytest.approx(speed * 23.16 / 1000, abs=0.05)
        np.testing.assert_allclose(meant.dec, SKY.dec[0], atol=1e-6)
    elif speed:
        assert meant.star is None
        np.testing.assert_allclose(meant.dec, old.dec[0], atol=1e-9)


def still_body() -> Stars:
    body = still().body
    assert isinstance(body, Stars)
    return body


def test_stars_that_cannot_be_told_apart_are_measured_together():
    exposures = [SKY.image(0, TIMES[0]).exposure]
    double = SKY.add(0, 0.2, 3)

    meant = Meant.of(still(), exposures, double.stars())

    assert meant.together is not None
    assert meant.together.number.tolist() == [3]
    assert meant.others.number.tolist() == [1, 2]
    assert len(Meant.of(still(), exposures, Sky.empty().stars()).others) == 0


@pytest.mark.parametrize(("light", "alone"), [(0.1, False), (0.4, True)], ids=["phantom", "real"])
def test_much_fainter_stars_in_the_same_pixel_change_nothing(light: float, *, alone: bool):
    # 0.6 pixels are 3.7 arcseconds. The object has the light 20.
    exposures = [SKY.image(0, TIMES[0]).exposure]

    sky = SKY.add(0, 0.6, light).add(0, 1.2, 0.1)

    meant = Meant.of(still(), exposures, replace(sky.stars(), g=10 - 2.5 * np.log10(sky.light)))

    together = [] if meant.together is None else meant.together.number.tolist()
    assert together == ([] if alone else [3])
    assert meant.others.number.tolist() == [1, 2, *([3] if alone else []), 4]


def test_a_star_gets_its_motion_from_another_list():
    listed = replace(SKY.stars(), epoch=np.full(3, 2016.0))
    body = replace(still_body(), motion_north=np.array([200.0]), epoch=np.array([2000.0]))
    # In 16 years it has moved by 3.2 arcseconds.
    body = replace(body, dec=body.dec - 200 * 16 / 3.6e6)

    stars = module.with_motion(listed, body)

    np.testing.assert_allclose(stars.motion_north, [200, np.nan, np.nan])
    np.testing.assert_allclose(stars.motion_east, [0, np.nan, np.nan], atol=1e-9)
    # What the list knows itself stays, and so do lists without this star.
    own = replace(listed, motion_east=np.ones(3), motion_north=np.ones(3))
    assert module.with_motion(own, body) is own
    elsewhere = replace(body, dec=body.dec + 0.01)
    assert module.with_motion(listed, elsewhere) is listed
    assert module.with_motion(listed, still_body()) is listed


def test_a_star_is_measured_in_each_image(archive):
    pieces = SKY.images(noise=0.2)
    lost = pieces[3].exposure.name
    archive(SKY, pieces, {lost: "damaged"})

    result = everything(still(), pieces)

    assert result.measured is not None
    assert result.images == len(TIMES)
    assert result.crowd == len(SKY.ra) - 1
    assert list(result.failed) == [lost]
    assert len(result.measured) == len(TIMES) - 1
    np.testing.assert_allclose(result.measured.light, 20 * UNIT, rtol=0.03)
    assert result.star is not None
    assert result.from_sun is None
    light, _ = result.near.strip()
    assert np.nanargmax(np.nanmean(light[:, :17], axis=1)) == len(light) // 2


def test_a_moving_world_is_measured_against_what_is_behind_it(archive):
    def path(mjd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return 0.4 * (mjd - VISIT) + 2, 0 * mjd

    target = moving_world(path)
    pieces = moving(
        SKY.images(noise=0.2), lambda mjd: place(*(float(v) for v in path(np.array(mjd)))), 10
    )
    # Two days with other distances: the light is given for the usual one.
    archive(SKY, pieces)

    result = everything(target, pieces, SEARCHED)

    assert result.measured is not None
    assert set(result.measured.image.tolist()) == SEARCHED
    np.testing.assert_allclose(result.measured.light, 10 * UNIT, rtol=0.05)
    assert result.star is None
    assert result.from_sun == pytest.approx(50, abs=0.1)
    assert result.images == 8


def test_the_light_of_a_world_is_given_for_one_distance():
    times = np.array([60850.0, 60920.0, 61000.0])
    calm = world("Test world")
    near = replace(calm, place=calm.place / 12.5)  # 4 AU, so our own place matters
    empty = np.zeros(3)
    true = near.from_sun(module.from_earth(times)) * near.seen_from(module.from_earth(times))[2]
    seen = Measurements(
        image=np.array(["a", "b", "c"]),
        detector=np.ones(3, int),
        mjd=times,
        wavelength=empty + 1,
        band=empty + 0.02,
        light=1e6 / true**2,
        noise=1e4 / true**2,
        shared=np.diag((1e3 / true**2) ** 2),
        beside=empty,
        seen=empty + 1,
        full=empty,
        least=empty,
        causes=np.zeros((3, len(CAUSES))),
    )

    result, from_sun = module._at_one_distance(seen, near)

    assert from_sun == pytest.approx(4, abs=0.02)
    assert np.ptp(seen.light) / seen.light.mean() > 0.2
    np.testing.assert_allclose(result.light, np.median(true**2) ** -1 * 1e6, rtol=1e-9)
    np.testing.assert_allclose(result.noise / result.light, 0.01, rtol=1e-9)
    np.testing.assert_allclose(np.sqrt(np.diag(result.shared)) / result.light, 0.001, rtol=1e-9)


@pytest.mark.parametrize(("light", "measured"), [(20.0, True), (0.02, False)])
def test_an_object_under_the_copy_of_a_bright_star(archive, light: float, *, measured: bool):
    sky = replace(SKY, light=np.array([light, 8, 4]))
    pieces = sky.images(noise=0.2)
    archive(sky, pieces)
    copy = np.full(len(pieces), 40.0)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "copies_on", lambda *_: copy)
        patch.setattr(module, "without_copies", lambda exposures, _: [blind(e) for e in exposures])
        result = everything(still(), pieces).measured

    assert result is not None
    good = result.seen > 0.5
    if measured:
        assert good.all()
        np.testing.assert_allclose(result.light, light * UNIT, rtol=0.03)
        assert (np.sqrt(np.diag(result.shared)) >= 40).all()
    else:
        assert not good.any()


@pytest.mark.parametrize(("blind_ones", "kept"), [(10, 12), (18, 0)], ids=["some", "most"])
def test_an_object_that_is_too_bright_for_most_images(archive, blind_ones: int, kept: int):
    sky = replace(SKY, light=np.array([5 * HALF_FULL[1] / 0.23, 8, 4]))
    pieces = [camera(piece) for piece in sky.images(noise=0.2)]
    archive(sky, pieces)
    middle = np.full(len(pieces), 0.4)

    def filled(pieces: list[Piece], *_: Any) -> tuple[list[Piece], Filling]:
        times = np.where(np.arange(len(pieces)) < blind_ones, np.inf, 5)
        return pieces, Filling(times, middle, np.where(np.isinf(times), 1e6, 0))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "in_time", filled)
        result = everything(still(), pieces).measured

    assert result is not None
    assert np.sum(shown(result)) == kept
    assert np.sum(np.isinf(result.full)) == len(pieces) - kept


def test_light_beside_a_bright_star_is_less_certain(archive):
    # The star is 6 pixels away, where nothing spills.
    dark, star = SKY, SKY.add(-6, 0, 3000)
    pieces = star.images(noise=0.2)
    errors = []
    for known in (dark, star):
        archive(star, pieces)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(module, "without_spilled", lambda pieces, _: pieces)
            patch.setattr(
                module, "left_beside", lambda e, stars, *_: np.full(len(e), 100.0 * len(stars))
            )
            patch.setattr("faintpath.study.bright_stars", lambda *_, k=known: (k.stars(), "DR4"))
            result = everything(still(), pieces).measured
        assert result is not None
        errors.append(result)

    less, more = errors
    np.testing.assert_allclose(more.noise**2 - less.noise**2, 0.5 * (300**2 - 200**2), rtol=0.01)
    np.testing.assert_allclose(more.shared - less.shared, 0.5 * (300**2 - 200**2), rtol=0.01)


def blind(exposure: Any) -> Any:
    """Return an image without any good pixel in its middle."""
    image = exposure.image.copy()
    image[30:51, 30:51] = np.nan
    return replace(exposure, image=image)


def test_images_that_cannot_be_used(archive):
    pieces = SKY.images()
    archive(SKY, pieces, {name_of(mjd): "damaged" for mjd in TIMES})

    with pytest.raises(ArchiveError, match="None of the images"):
        everything(still(), pieces)


@pytest.mark.parametrize(("count", "told"), [(5, False), (6, True)])
def test_a_long_path_is_announced(
    archive, capsys: pytest.CaptureFixture[str], count: int, *, told: bool
):
    pieces = SKY.images()
    archive(SKY, pieces, {name_of(mjd): "damaged" for mjd in TIMES})
    entries = [ImageEntry(p.exposure.mjd, 1, p.exposure.name, 1) for p in pieces]

    with pytest.raises(ArchiveError):
        gather(still(), count * [Stretch(FIELD, entries, [])])

    text = capsys.readouterr().err
    assert (f"The path has {count} parts, and each takes about a minute." in text) == told
    assert f"Part {count} of {count} of the path:" in text
