import re

import numpy as np
import pytest
from test_target import world

from faintpath import cli, options
from faintpath import target as module
from faintpath.archive import ImageEntry
from faintpath.image_index import EXPOSURE, STRANGE, ImageList
from faintpath.motion import Viewpoints, dynamical_time, earth
from faintpath.names import Known
from faintpath.stars import Stars

VISITS = 60850.0, 61030.0, 61215.0
SMALL = "test/level2/2026W01_1A/l2b-v20-2026-001"


def images_around(
    path, counts: tuple[int, ...] = (30, 50, 40), days: float = 12, late: float = 1
) -> ImageList:
    """Return a list whose exposures look at places around a path, during three visits.

    With `late` below 1, most images are at the end of each visit.
    """
    times = np.concatenate(
        [
            visit + days * np.linspace(0, 1, count) ** late
            for visit, count in zip(VISITS, counts, strict=True)
        ]
    )
    table = np.zeros(len(times), EXPOSURE)
    ra, dec = path(times)
    steps = np.arange(len(times))
    table["period"], table["number"], table["mjd"] = "2026W01_1A", steps, times
    table["ra"], table["dec"] = ra + steps % 7 - 3, dec + steps % 5 - 2
    return ImageList("2026-12-27T00:00:00", (SMALL,), table, np.zeros(0, STRANGE))


def seen_from_earth(name: str):
    def path(mjd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tdb = dynamical_time(mjd)
        return world(name).seen_from(Viewpoints(tdb, earth(tdb)))[:2]

    return path


@pytest.fixture(autouse=True)
def eris(monkeypatch: pytest.MonkeyPatch) -> ImageList:
    """Let Eris be on the path of an invented world, with images around it."""
    whole = images_around(seen_from_earth("Eris"))
    monkeypatch.setattr(module, "known_world", world)
    monkeypatch.setattr(module, "today", lambda: 61401.0)
    monkeypatch.setattr(options, "today", lambda: 61401.0)
    monkeypatch.setattr(options, "current", lambda _: whole)
    monkeypatch.setattr("faintpath.index_update.current", lambda _: whole)
    return whole


def test_a_world_and_its_visits(capsys: pytest.CaptureFixture[str]):
    assert cli.main(["find", "Eris"]) == 0

    text = capsys.readouterr().out
    lines = text.splitlines()
    assert lines[0] == "136199 Eris: minor planet, place and motion from JPL"
    head = next(k for k, line in enumerate(lines) if line.startswith("Visit"))
    places = [line.split() for line in lines[head + 1 : head + 4]]
    assert [p[1] for p in places] == ["2025-06-24", "2025-12-21", "2026-06-24"]
    assert len({p[4] for p in places}) == 3, "it is somewhere else in every visit"
    assert all(48 < float(p[7]) < 52 for p in places)
    count = int(re.findall(r"(\d+) images show it", text)[0])
    assert count == sum(int(n) for p in places for n in p[8:])
    assert "(3 σ)" in text
    sizes = [int(n) for n in re.findall(r"′ +(\d+) AU", text)]
    assert sizes == sorted(sizes, reverse=True), "larger fields hold nearer bodies"
    assert len(sizes) > 3


def test_the_field_of_a_moving_target_follows_the_visit():
    parser = cli.argparse.ArgumentParser()
    options.add_place(parser)
    options.add_visit(parser, "")
    middles = []
    for number in ("1", "2", "3"):
        found = options.find(parser.parse_args(["Eris", "--visit", number]))
        assert (found.number, found.count, found.stays) == (int(number), 3, False)
        times = [found.entries[k].mjd for k in found.chosen]
        assert abs(np.mean(times) - VISITS[int(number) - 1]) < 15
        ra, dec = found.target.places(VISITS[int(number) - 1] + 6)
        assert max(np.abs(found.field.offsets(ra, dec)))[0] < 200
        middles.append(found.field.ra)
        # A slightly better orbit from JPL must not give another field.
        assert (found.field.ra, found.field.dec) == (
            round(found.field.ra, 4),
            round(found.field.dec, 4),
        )
    assert np.ptp(middles) > 0.5
    usual = options.find(parser.parse_args(["Eris"]))
    assert len(usual.chosen) > 0
    assert (
        usual.number
        == int(np.argmax([sum(abs(e.mjd - v) < 20 for e in usual.shown) for v in VISITS])) + 1
    )


def test_a_few_early_images_do_not_move_the_field(monkeypatch: pytest.MonkeyPatch, capsys):
    """The search counts from the average time. Half-way between first and last is another place."""
    late = images_around(seen_from_earth("Eris"), (300, 300, 300), days=36, late=0.2)
    monkeypatch.setattr(options, "current", lambda _: late)
    parser = cli.argparse.ArgumentParser()
    options.add_place(parser)
    options.add_visit(parser, "")

    found = options.find(parser.parse_args(["Eris", "--visit", "2"]))

    times = np.array([found.entries[k].mjd for k in found.chosen])
    average, half_way = times.mean(), times[[0, -1]].mean()
    assert average > half_way + 5
    away = np.hypot(*found.field.offsets(*found.target.places([average, half_way])))
    assert away[0] < 10
    assert away[1] > 60
    assert cli.main(["find", "Eris"]) == 0
    second = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("  2  "))
    place = np.array(second.split()[4:6], float)
    assert np.hypot(*found.field.offsets(*place))[()] < 10


def test_a_target_that_leaves_the_field_gets_a_note():
    parser = cli.argparse.ArgumentParser()
    options.add_place(parser)
    small = options.find(parser.parse_args(["Eris", "--size", "1"]))
    assert re.search(
        r"Note: 136199 Eris is in this field in only \d+ of \d+ images", options.where(small)
    )


def test_a_star_in_motion_stays_in_the_field(monkeypatch: pytest.MonkeyPatch):
    dwarf = images_around(lambda mjd: (133.757 + 0 * mjd, -7.243 + 0 * mjd))
    monkeypatch.setattr(options, "current", lambda _: dwarf)
    parser = cli.argparse.ArgumentParser()
    options.add_place(parser)
    found = options.find(parser.parse_args(["WISE", "0855"]))
    assert found.stays
    assert found.target.moves
    assert len(found.entries) >= len(found.shown) > 0


def test_a_star_without_the_list_of_images(monkeypatch: pytest.MonkeyPatch, capsys):
    asked = []
    entries = [ImageEntry(60900.0 + k, 1, f"image {k}") for k in range(3)]
    monkeypatch.setattr(options, "current", lambda _: None)
    monkeypatch.setattr(options.archive, "find_images", lambda f, **_: asked.append(f) or entries)

    assert cli.main(["images", "Barnard's star"]) == 0

    assert "3 images" in capsys.readouterr().out
    assert [field.size for field in asked] == [0, 600]
    assert cli.main(["images", "Eris"]) == 1
    assert "Without the list of all images" in capsys.readouterr().err


def test_impossible_questions(capsys: pytest.CaptureFixture[str]):
    assert cli.main(["find", "Halley"]) == 2
    assert "Type one of these" in capsys.readouterr().err
    assert cli.main(["find", "400", "10"]) == 2
    assert "This position cannot be read: 400° is more than" in capsys.readouterr().err
    assert cli.main(["images", "Eris", "--visit", "7"]) == 2
    assert "There are 3 visits." in capsys.readouterr().err


def test_nothing_shows_it(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    far = images_around(lambda mjd: (200 + 0 * mjd, 60 + 0 * mjd))
    monkeypatch.setattr(options, "current", lambda _: far)
    monkeypatch.setattr("faintpath.index_update.current", lambda _: far)
    for target in ("Eris", "10 -10"):
        assert cli.main(["find", *target.split()]) == 0
        assert "No image shows it yet." in capsys.readouterr().out


def test_a_position_and_its_precision(monkeypatch, capsys: pytest.CaptureFixture[str]):
    whole = images_around(lambda mjd: (10 + 0 * mjd, -7.24 + 0 * mjd), (30, 0, 0))
    monkeypatch.setattr("faintpath.index_update.current", lambda _: whole)
    assert cli.main(["find", "0h40m0s", "-07d14m24s"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("Position: right ascension 0h 40m 0s, declination -07° 14′ 24″ (J2000)")
    assert "precision of 15″" in text


def test_galaxies_and_unknown_uncertainties(monkeypatch, capsys: pytest.CaptureFixture[str]):
    whole = images_around(lambda mjd: (10.68 + 0 * mjd, 41.27 + 0 * mjd))
    monkeypatch.setattr("faintpath.index_update.current", lambda _: whole)
    monkeypatch.setattr(options, "current", lambda _: whole)
    assert cli.main(["find", "Andromeda", "Galaxy"]) == 0
    text = capsys.readouterr().out
    assert "Andromeda Galaxy: galaxy, place from Wikidata" in text
    assert "It has no known motion." in text

    star = module.of(Known(("X",), "star", 10.68, 41.27, 50.0, 0.0, 0.0, 0.0, "Wikidata"))
    assert isinstance(star.body, Stars)
    monkeypatch.setattr(options, "find_target", lambda _: star)
    assert cli.main(["find", "X"]) == 0
    assert "Wikidata does not tell how exact its place is." in capsys.readouterr().out


def test_a_near_world_is_seen_from_another_place(monkeypatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr("faintpath.find_command.off_centre", lambda d: 0 * d + 4.0)
    assert cli.main(["find", "Eris"]) == 0
    assert "From SPHEREx they differ by up to 4.0″" in capsys.readouterr().out
