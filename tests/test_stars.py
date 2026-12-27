import itertools
import re
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from astropy import units
from astropy_healpix import HEALPix
from test_motion import ARCSECOND

from faintpath import stars as module
from faintpath.archive import ArchiveError
from faintpath.motion import Viewpoints, directions, dynamical_time, earth, sky
from faintpath.square import SquareField
from faintpath.stars import COLUMNS, DR3, DR4, Release, Stars, field_stars, isolated

FIELD = SquareField(83.0, -5.0, 1200)


def catalogue(count: int = 3000) -> Stars:
    """Return stars around the field, with numbers that tell their place, like Gaia's."""
    rng = np.random.default_rng(1)
    ra, dec = 83 + rng.uniform(-0.8, 0.8, count), -5 + rng.uniform(-0.8, 0.8, count)
    cells = HEALPix(2**12, order="nested").lonlat_to_healpix(ra * units.deg, dec * units.deg)
    values = rng.normal(0, 20, (7, count))
    values[3] = rng.uniform(8, 21, count)
    values[:4, ::7] = np.where([[True], [True], [True], [False]], np.nan, values[:4, ::7])
    return Stars(cells * 2**35 + np.arange(count), ra, dec, *values, np.full(count, 2017.5))


ALL = catalogue()


class Archives:
    """Stands in for both archives of Gaia. Each one can have a silent limit, or fail."""

    def __init__(self) -> None:
        self.limit = 50_000
        self.asked: list[str] = []
        self.change: dict[str, Callable[[str], tuple[int, str]]] = {}

    def ask(self, url: str, *, fields: dict[str, str], **_: object) -> tuple[int, dict, bytes]:
        self.asked.append(url)
        query = fields["QUERY"]
        ((top, depth),) = re.findall(r"TOP (\d+) .* <= ([\d.]+)", query)
        ranges = re.findall(r"BETWEEN (\d+) AND (\d+)", query)
        chosen = np.zeros(len(ALL), bool)
        for first, last in ranges:
            chosen |= (ALL.number >= int(first)) & (ALL.number <= int(last))
        found = ALL[chosen & (ALL.g <= float(depth))][: min(int(top), self.limit)]
        rows = zip(
            *(getattr(found, name) for name in list(Stars.__dataclass_fields__)[:-1]), strict=True
        )
        lines = [",".join(str(v).replace("nan", "") for v in row) for row in rows]
        text = "\n".join([",".join(COLUMNS), *lines]) + "\n"
        status, text = self.change.get(url, lambda same: (200, same))(text)
        return status, {}, text.encode()


@pytest.fixture
def archives(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Archives:
    here = Archives()
    monkeypatch.setattr(module, "ask", here.ask)
    monkeypatch.setenv("FAINTPATH_DATA", str(tmp_path))
    return here


def expected(field: SquareField, faintest: float) -> set[int]:
    """Return the stars that are really in the circle around the field."""
    radius = field.size / 2**0.5 / 3600 + module.MARGIN / 3600
    middle = directions(field.ra, field.dec)
    near = directions(ALL.ra, ALL.dec) @ middle > np.cos(np.radians(radius))
    return set(ALL.number[near & (ALL.g <= faintest)].tolist())


def test_all_stars_of_a_field_are_found_and_stored(archives: Archives):
    stars, release = field_stars(FIELD)
    asked = len(archives.asked)
    fewer, _ = field_stars(SquareField(83.05, -5.02, 600), 15)

    assert release == "DR4"
    assert set(stars.number.tolist()) == expected(FIELD, 18)
    assert len(stars) > 100
    assert set(fewer.number.tolist()) == expected(SquareField(83.05, -5.02, 600), 15)
    assert len(archives.asked) == asked  # the second look needs no internet

    order = np.searchsorted(np.sort(ALL.number), stars.number)
    truth = ALL[np.argsort(ALL.number)][order]
    for name in Stars.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(stars, name), getattr(truth, name))


def test_fainter_stars_are_fetched_only_on_request(archives: Archives):
    field_stars(FIELD)
    asked = len(archives.asked)
    deep, _ = field_stars(FIELD, 20)
    assert set(deep.number.tolist()) == expected(FIELD, 20)
    assert len(archives.asked) > asked

    asked = len(archives.asked)
    field_stars(FIELD, 18.5)
    assert len(archives.asked) == asked
    with pytest.raises(ValueError, match="not available"):
        field_stars(FIELD, 21)


@pytest.mark.parametrize(("limit", "many"), [(50_000, 40), (1000, 40_000), (50_000, 3)])
def test_no_star_is_lost_when_an_answer_is_cut(
    archives: Archives, monkeypatch: pytest.MonkeyPatch, limit: int, many: int
):
    archives.limit = limit
    monkeypatch.setattr(module, "MANY", many)
    monkeypatch.setattr(module, "TOGETHER", 40)
    wide = SquareField(83.0, -5.0, 3600)
    stars, _ = field_stars(wide, 20)
    assert set(stars.number.tolist()) == expected(wide, 20)
    assert len(stars) > 1000


def test_nasa_helps_out_when_esa_is_silent(archives: Archives, tmp_path: Path):
    archives.change[DR4.address] = lambda _: (503, "busy")
    stars, release = field_stars(FIELD)
    assert release == "DR3"
    assert set(stars.number.tolist()) == expected(FIELD, 18)
    assert set(stars.epoch) == {2016.0}

    archives.change[DR3.address] = lambda _: (503, "busy")
    assert field_stars(FIELD)[1] == "DR3"  # stored

    archives.change.clear()
    assert field_stars(FIELD)[1] == "DR4"  # ESA is back
    assert {path.name for path in (tmp_path / "gaia").iterdir()} == {"DR3", "DR4"}


def test_two_releases_are_never_mixed(archives: Archives):
    """A star can have another number and another place in each of them."""
    small = SquareField(FIELD.ra, FIELD.dec, 60)
    field_stars(small)
    archives.change[DR4.address] = lambda _: (503, "busy")

    stars, release = field_stars(FIELD)

    assert release == "DR3"
    assert set(stars.epoch) == {2016.0}
    assert set(stars.number.tolist()) == expected(FIELD, 18)
    assert field_stars(small)[1] == "DR4"
    archives.change.clear()
    assert field_stars(FIELD, release="DR3")[1] == "DR3"
    assert field_stars(small, release="DR3")[1] == "DR3"


def test_the_order_of_an_answer_does_not_matter(archives: Archives, tmp_path: Path):
    def mixed(text: str) -> tuple[int, str]:
        head, *lines = text.splitlines()
        return 200, "\n".join([head, *sorted(lines, key=lambda line: line[::-1])]) + "\n"

    usual, _ = field_stars(FIELD)
    shutil.rmtree(tmp_path / "gaia")
    archives.change[DR4.address] = mixed
    other, _ = field_stars(FIELD)

    assert np.all(np.diff(usual.number) > 0)
    for name in Stars.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(usual, name), getattr(other, name))


def test_a_busy_archive_is_asked_again(
    archives: Archives, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """It refuses all questions but one, if they come at the same time."""
    monkeypatch.setattr(module, "TOGETHER", 1)
    field_stars(FIELD)
    questions = len(archives.asked)
    shutil.rmtree(tmp_path / "gaia")
    count = itertools.count()
    archives.change[DR4.address] = lambda text: (
        (503, "busy") if next(count) in {1, 2} else (200, text)
    )

    stars, release = field_stars(FIELD)

    assert release == "DR4"
    assert set(stars.number.tolist()) == expected(FIELD, 18)
    assert len(archives.asked) == 2 * questions + 2


def test_without_any_archive_nothing_is_stored(archives: Archives, tmp_path: Path):
    archives.change = {DR4.address: lambda _: (503, "busy"), DR3.address: lambda _: (404, "gone")}
    with pytest.raises(ArchiveError, match=r"DR4 failed with status 503.*DR3 failed with status 4"):
        field_stars(FIELD)
    assert not list(tmp_path.rglob("*.npz"))


def twice_the_same(text: str) -> str:
    head, first, *rest = text.splitlines(keepends=True)
    return "".join([head, first, first, *rest])


DAMAGE: dict[str, tuple[Callable[[str], str], str]] = {
    "cut in a number": (lambda text: text[:-3], "status 200"),
    "cut in a line": (lambda text: text.rsplit(",", 3)[0] + "\n", "damaged list"),
    "a page": (lambda text: "<html>" + text, "status 200"),
    "nothing": (lambda text: text[:0], "status 200"),
    "another order": (lambda text: text.replace("ra,dec", "dec,ra", 1), "status 200"),
    "a word": (lambda text: re.sub(r",[^,]*\n$", ",x\n", text), "damaged list"),
    "a star twice": (twice_the_same, "did not ask for"),
    "a star from elsewhere": (lambda text: text + "5" + ",1" * 9 + "\n", "did not ask for"),
}


@pytest.mark.parametrize("name", DAMAGE)
def test_damaged_lists_are_never_used(archives: Archives, tmp_path: Path, name: str):
    damage, problem = DAMAGE[name]
    archives.change = dict.fromkeys((DR4.address, DR3.address), lambda text: (200, damage(text)))
    with pytest.raises(ArchiveError, match=problem):
        field_stars(FIELD)
    assert not list(tmp_path.rglob("*.npz"))


def some_stars() -> Stars:
    """Return stars that are as near and as fast as the most extreme ones, or slower."""
    rng = np.random.default_rng(4)
    count = 500
    ra, dec = sky(rng.normal(size=(count, 3)))
    east, north = rng.normal(0, 3000, (2, count))
    parallax, away = rng.uniform(1, 700, count), rng.normal(0, 100, count)
    light = np.full((3, count), 10.0)
    epoch = rng.choice([2016.0, 2017.5], count)
    return Stars(np.arange(count), ra, dec, east, north, parallax, away, *light, epoch)


def test_stars_move_through_space():
    stars = some_stars()
    mjd = dynamical_time([60800.0, 61000.0, 61200.0])
    views = Viewpoints(mjd, earth(mjd))

    ra, dec = stars.seen_from(views)

    # The same in plain geometry: a straight line in AU, seen from the Earth.
    au_per_radian = 180 / np.pi * 3.6e6 / stars.parallax
    out = directions(stars.ra, stars.dec)
    a, d = np.radians(stars.ra), np.radians(stars.dec)
    east = np.stack([-np.sin(a), np.cos(a), 0 * a], -1)
    north = np.stack([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)], -1)
    turn = np.pi / 180 / 3.6e6 / 365.25
    speed = (stars.motion_east[:, None] * east + stars.motion_north[:, None] * north) * turn
    speed = speed * au_per_radian[:, None] + (stars.speed_away * 86400 / 149597870.7)[:, None] * out
    start = 51544.5 + (stars.epoch - 2000) * 365.25
    for k in range(3):
        # Light needs a different time to cross the orbit of the Earth.
        days = mjd[k] + (out @ views.place[k]) / 173.1446 - start
        place = out * au_per_radian[:, None] + speed * days[:, None] - views.place[k]
        towards = place / np.linalg.norm(place, axis=1)[:, None]
        off = np.linalg.norm(directions(ra[:, k], dec[:, k]) - towards, axis=1)
        assert np.degrees(off).max() < 0.001 * ARCSECOND


def test_stars_with_unknown_motion_stay():
    stars = some_stars()
    nothing = np.full(len(stars), np.nan)
    still = Stars(
        stars.number, stars.ra, stars.dec, *[nothing] * 4, stars.g, stars.g, stars.g, stars.epoch
    )
    mjd = np.array([61000.0])
    ra, dec = still.seen_from(Viewpoints(mjd, earth(mjd)))
    np.testing.assert_allclose(ra[:, 0], stars.ra, atol=1e-9)
    np.testing.assert_allclose(dec[:, 0], stars.dec, atol=1e-9)


@pytest.mark.network
@pytest.mark.parametrize("release", [DR4, DR3], ids=["ESA", "NASA"])
def test_archives_still_answer_in_the_same_way(release: Release):
    """Barnard's star, the fastest of all. Its number is not the same in both releases."""
    cell = 508502
    stars = module._ask(release, 14, [(cell * module.IDS, (cell + 1) * module.IDS)])
    barnard = stars[stars.motion_north > 10_000]
    assert len(stars) > 20
    assert len(barnard) == 1
    assert barnard.motion_north[0] == pytest.approx(10363, abs=3)
    assert barnard.parallax[0] == pytest.approx(547, abs=0.3)
    assert barnard.dec[0] == pytest.approx(
        4.73942 + (release.epoch - 2016) * 10.362 / 3600, abs=1e-4
    )


@pytest.mark.parametrize("start", [83.0, 359.98])
def test_only_stars_without_bright_neighbours_are_isolated(start: float):
    ra = start + np.array([0, 10, 60, 72, 120, 146, 200, 206, 206.5]) / 3600
    g = np.array([12, 17, 12, 13, 12, 12.5, 12, 18, 18])
    stars = replace(ALL[: len(ra)], ra=ra % 360, dec=np.zeros(len(ra)), g=g)

    chosen = isolated(stars, 10.5, 15)

    # The third and the fourth are too close together. The others have faint neighbours or none.
    np.testing.assert_allclose(((chosen.ra - start) % 360) * 3600, [0, 120, 146, 200], atol=1e-6)


def test_a_single_star_by_its_number(archives: Archives):
    wanted = int(ALL.number[5])
    first, second, third = (release.address for release in module.SINGLE["DR3"])

    found = module.star(wanted)

    assert found is not None
    assert found.number.tolist() == [wanted]
    assert found.epoch.tolist() == [2016.0]
    assert archives.asked == [first], "the fast archive comes first"
    assert module.star(wanted + 1) is None
    archives.change[first] = lambda _: (503, "busy")
    archives.asked.clear()
    assert module.star(wanted) is not None
    assert archives.asked == [first, second]
    archives.change[second] = lambda _: (500, "broken")
    assert module.star(wanted) is not None
    archives.change[third] = lambda _: (500, "tired")
    with pytest.raises(ArchiveError, match=r"busy.*broken.*tired"):
        module.star(wanted)


def test_the_place_in_another_year():
    star = Stars(*(np.array([v]) for v in (1, 10.0, 60.0, 3600.0, -7200.0, *[np.nan] * 5, 2016.0)))
    past = star.in_year(2000.0)
    assert past.epoch.tolist() == [2000.0]
    assert past.dec[0] == pytest.approx(60 + 16 * 7.2 / 3600, abs=1e-5)  # it follows a great circle
    assert past.ra[0] == pytest.approx(10 - 16 * 3.6 / 3600 / 0.5, abs=1e-4)
    again = past.in_year(2016.0)
    assert (again.ra[0], again.dec[0]) == pytest.approx((10, 60), abs=1e-6)
