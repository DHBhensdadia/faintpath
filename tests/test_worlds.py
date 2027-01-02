import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import Archive
from test_motion import ARCSECOND, JPL, path_from_jpl, seen_by_jpl

from faintpath import worlds
from faintpath.archive import ArchiveError
from faintpath.motion import Viewpoints, earth
from faintpath.square import SquareField
from faintpath.worlds import UnknownWorldError, far_worlds, known_world


@pytest.fixture
def jpl(archive: Archive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Archive:
    """Return a copy of JPL's service that knows Eris."""
    monkeypatch.setenv("FAINTPATH_DATA", str(tmp_path))
    archive.files["/names"] = (JPL / "eris.json").read_bytes()
    archive.files["/horizons"] = (JPL / "eris.txt").read_bytes()
    return archive


@pytest.mark.parametrize("name", ["Eris", "Eros"])
def test_worlds_are_where_jpl_sees_them_from_spherex(name: str):
    views, truth = seen_by_jpl()

    ra, dec, distance = path_from_jpl(name).seen_from(views)

    np.testing.assert_allclose(ra, truth[name][0], atol=0.005 * ARCSECOND)
    np.testing.assert_allclose(dec, truth[name][1], atol=0.005 * ARCSECOND)
    np.testing.assert_allclose(distance, truth[name][2], atol=1e-7)


def test_a_path_that_is_too_short_is_an_error():
    views, _ = seen_by_jpl()
    late = Viewpoints(views.mjd + 100, views.place)
    with pytest.raises(ValueError, match="does not cover"):
        path_from_jpl("Eris").seen_from(late)


def test_jpl_is_asked_only_once(jpl: Archive):
    views, truth = seen_by_jpl()

    first = known_world("Eris", views.mjd)
    asked = list(jpl.requests)
    again = known_world(" eris", views.mjd[1:])

    assert jpl.requests == asked
    assert len(asked) == 2
    assert "DES%3D20136199%3B" in asked[1]
    assert first.name == again.name == "136199 Eris"
    np.testing.assert_array_equal(again.place, first.place)
    np.testing.assert_allclose(first.seen_from(views)[0], truth["Eris"][0], atol=ARCSECOND / 1000)


def test_an_old_path_is_renewed_or_kept_if_jpl_is_silent(jpl: Archive, tmp_path: Path):
    views, _ = seen_by_jpl()
    known_world("Eris", views.mjd)
    (path,) = tmp_path.glob("worlds/*")
    old = time.time() - 40 * 86400
    os.utime(path, (old, old))

    jpl.fault = lambda *_: "503"
    assert known_world("Eris", views.mjd).name == "136199 Eris"
    assert path.stat().st_mtime == pytest.approx(old)

    jpl.fault = lambda *_: ""
    known_world("Eris", views.mjd)
    assert path.stat().st_mtime > old + 86400


def test_a_longer_path_covers_old_and_new_images(jpl: Archive):
    views, _ = seen_by_jpl()
    known_world("Eris", views.mjd)

    with pytest.raises(ArchiveError, match="not complete"):  # this copy has only one answer
        known_world("Eris", views.mjd + 30)

    assert "START_TIME=%27JD2461220.5%27" in jpl.requests[-1]
    assert "STOP_TIME=%27JD2461273.5%27" in jpl.requests[-1]


@pytest.mark.parametrize(
    ("place", "answer", "problem"),
    [
        ("/horizons", b"No ephemeris for target", "No ephemeris"),
        ("/horizons", None, "no path for 136199 Eris: an explanation"),
        ("/names", b"<html>", "list of names"),
        ("/names", None, "list of names"),
    ],
)
def test_damaged_answers_are_never_stored(
    jpl: Archive, tmp_path: Path, place: str, answer: bytes | None, problem: str
):
    if answer is None:
        del jpl.files[place]
    else:
        jpl.files[place] = answer
    views, _ = seen_by_jpl()
    with pytest.raises(ArchiveError, match=problem):
        known_world("Eris", views.mjd)
    assert not list(tmp_path.glob("worlds/*"))


def entry(name: str, kind: str, number: str, designation: str | None = None) -> dict:
    return {"name": name, "type": kind, "spkid": number, "pdes": designation, "alias": []}


TWICE = [entry("Hartley 2", "comet (integrated barycenter)", "1000041", "103P")] * 2

ASTEROID, COMET = "asteroid (integrated barycenter)", "comet (integrated barycenter)"
PLUTO = [
    entry("Pluto Barycenter", "barycenter", "9"),
    entry("Pluto", "planet", "999", "134340"),
    entry("134340 Pluto", ASTEROID, "20134340", "1930 BM"),
]
HALLEY = [
    entry("2688 Halley", ASTEROID, "20002688", "1982 HG1"),
    entry("Halley", COMET, "1000036", "1P"),
]
TX300 = [entry("55636 (2002 TX300)", ASTEROID, "20055636", "2002 TX300")]
VESTA = [entry("Vesta", "other", "2000004"), entry("4 Vesta", ASTEROID, "20000004", "A807 FA")]


@pytest.mark.parametrize(
    ("name", "found", "asked", "official", "command"),
    [
        ("pluto", PLUTO, "pluto", "Pluto", "999"),
        ("Vesta", VESTA, "Vesta", "4 Vesta", "DES=20000004;"),
        ("4 Vesta", VESTA, "vesta", "4 Vesta", "DES=20000004;"),
        ("4", VESTA, "4", "4 Vesta", "DES=20000004;"),
        ("55636", TX300, "55636", "55636 (2002 TX300)", "DES=20055636;"),
        ("2002 TX300", TX300, "2002 TX300", "55636 (2002 TX300)", "DES=20055636;"),
        ("55636 (2002 TX300)", TX300, "2002 tx300", "55636 (2002 TX300)", "DES=20055636;"),
        ("103P", TWICE, "103P", "Hartley 2", "DES=1000041;CAP;NOFRAG"),
        ("1P", HALLEY[1:], "1P", "Halley", "DES=1000036;CAP;NOFRAG"),
        (
            "2018 VG18",
            [entry("(2018 VG18)", ASTEROID, "50836941", "2018 VG18")],
            "2018 VG18",
            "2018 VG18",
            "DES=50836941;",
        ),
    ],
)
def test_names_find_the_right_world(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    found: list[dict],
    asked: str,
    official: str,
    command: str,
):
    questions = []

    def answer(_: str, *, fields: dict[str, str]) -> tuple[int, dict, bytes]:
        questions.append(fields["sstr"])
        return 200, {}, json.dumps({"count": len(found), "result": found}).encode()

    monkeypatch.setattr(worlds, "ask", answer)
    assert worlds.identify(name) == (official, command)
    assert questions == [asked]


@pytest.mark.parametrize(
    ("name", "found", "problem"),
    [
        ("Halley", HALLEY, r"2688 Halley \(1982 HG1\), Halley \(1P\)"),
        ("Titan", [entry("Titan", "natural satellite", "606")], "It has: Titan"),
        ("Vest", VESTA, "It has: Vesta, 4 Vesta"),
        ("Planet Nine", [], "nothing similar"),
    ],
)
def test_unclear_names_are_refused(
    monkeypatch: pytest.MonkeyPatch, name: str, found: list[dict], problem: str
):
    reply = json.dumps({"result": found} if found else {"count": "0"}).encode()
    monkeypatch.setattr(worlds, "ask", lambda *_, **__: (200, {}, reply))
    with pytest.raises(UnknownWorldError, match=problem):
        worlds.identify(name)


def bodies(*rows: list[str]) -> bytes:
    """Return an answer of JPL's list of small bodies."""
    found = {"data_second_pass": rows} if rows else {"warning": "no matching records"}
    return json.dumps({"observer": {"location": "Geocentric"}, **found}).encode()


ERIS = ["136199 Eris (2003 UB313)", "01:49:24.88", "-00 09'27.9\"", *4 * ["1."], "18.7", "1", "2"]
SMALL = ["(2016 NS214)", "01:49:30.00", "+00 10'00.0\"", *4 * ["1."], "n.a.", "1", "2"]


@pytest.fixture
def far_planets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put Eris in the place of Neptune, because the tests know its path."""
    monkeypatch.setattr(worlds, "FAR_PLANETS", ("Eris",))
    monkeypatch.setattr(worlds, "known_world", lambda name, _: path_from_jpl(name))


@pytest.mark.usefixtures("far_planets")
def test_far_worlds_in_a_field(archive: Archive):
    archive.files["/bodies"] = bodies(ERIS, SMALL)

    first, second = far_worlds(SquareField(200, -80.5, 600), 61230.25)

    assert (first.name, first.magnitude) == ("136199 Eris (2003 UB313)", 18.7)
    assert first.ra == pytest.approx(27.353667, abs=1e-6)
    assert first.dec == pytest.approx(-0.15775)
    assert (second.magnitude, second.dec) == (None, pytest.approx(1 / 6))
    question = archive.requests[-1]
    for part in (
        "fov-ra-center=13-20-00.0",
        "fov-dec-center=M80-30-00.0",
        "fov-ra-hwidth=0.5049",
        "fov-dec-hwidth=0.0833",
        "obs-time=2026-07-09_06%3A00%3A00",
        "sb-class=TNO%2CCEN",
    ):
        assert part in question


@pytest.mark.usefixtures("far_planets")
def test_far_planets_are_found_by_their_own_path(archive: Archive):
    archive.files["/bodies"] = bodies()
    views, truth = seen_by_jpl()
    ra, dec = truth["Eris"][0][0], truth["Eris"][1][0]
    mjd = float(views.mjd[0]) - 69.2 / 86400

    (world,) = far_worlds(SquareField(ra, dec, 100), mjd)

    assert world.name == path_from_jpl("Eris").name
    assert np.hypot(world.ra - ra, world.dec - dec) < 0.5 * ARCSECOND
    assert far_worlds(SquareField(ra + 0.1, dec, 100), mjd) == []


@pytest.mark.parametrize("answer", [b"<html>busy</html>", b'{"code": 400}'])
def test_a_broken_list_of_small_bodies_is_an_error(archive: Archive, answer: bytes):
    archive.files["/bodies"] = answer
    with pytest.raises(ArchiveError, match="small bodies"):
        far_worlds(SquareField(10, 10, 600), 60900)


SKYBOT = b"""# Flag: 1
# Ticket: 188625466871232908
# Num | Name | RA(h) | DE(deg) | Class | Mv | Err(arcsec) | d(arcsec) | dRA(arcsec/h)
 47508 | 2000 AQ58 | 01 45 23.0393 | -00 22 55.288 | MB>Middle | 19.4 | 0.003 | 205.308 | 17.1
 136199 | Eris | 01 45 19.6011 | -00 26 21.880 | KBO>Detached | 18.6 | 0.024 | 14.979 | -0.2
 - | 2025 UX21 | 01 45 14.2537 | -00 22 3.298 | Trojan | 23.1 | 153.000 | 257.407 | 6.7
"""
BROKEN = b"""# Flag: -1
# Ticket: 188625466800690002
SkyBoT asteroid conesearch: computeEphemeris: Connection closed by 145.238.80.2 port 22
"""


def skybot(monkeypatch: pytest.MonkeyPatch, *answers: tuple[int, bytes]) -> list[dict[str, str]]:
    """Let SkyBoT give these answers, one after the other. Return the questions."""
    questions, left = [], iter(answers)

    def answer(_: str, *, fields: dict[str, str], **__: object) -> tuple[int, dict, bytes]:
        questions.append(fields)
        status, data = next(left)
        return status, {}, data

    monkeypatch.setattr(worlds, "ask", answer)
    return questions


def test_every_known_body_near_a_place_the_nearest_one_first(monkeypatch: pytest.MonkeyPatch):
    skybot(monkeypatch, (200, SKYBOT))
    found = worlds.bodies_near(26.3288, -0.4364, 61045.5, 600)

    assert [world.name for world in found] == ["136199 Eris", "47508 2000 AQ58", "2025 UX21"]
    assert found[0].ra == pytest.approx(26.33167125, abs=1e-7)
    assert found[0].dec == pytest.approx(-0.4394111, abs=1e-6)
    assert found[0].magnitude == 18.6


def test_skybot_is_asked_again_if_it_fails(monkeypatch: pytest.MonkeyPatch):
    questions = skybot(monkeypatch, (200, BROKEN), (502, b""), (200, SKYBOT))
    assert len(worlds.bodies_near(26.3288, -0.4364, 61045.5, 600)) == 3
    assert questions[0] == questions[2]
    assert questions[0]["-ep"] == "2461046.000000"
    assert questions[0]["-rd"] == "0.166667"


def test_no_known_body_is_not_the_same_as_no_answer(monkeypatch: pytest.MonkeyPatch):
    skybot(monkeypatch, (204, b""))
    assert worlds.bodies_near(200, -85, 61036, 5) == []
    skybot(monkeypatch, *[(200, BROKEN)] * 3)
    with pytest.raises(ArchiveError, match="does not answer"):
        worlds.bodies_near(200, -85, 61036, 5)


@pytest.mark.network
def test_skybot_still_answers_in_the_same_way():
    found = worlds.bodies_near(26.3288, -0.4364, 61045.5, 60)
    assert [world.name for world in found] == ["136199 Eris"]


@pytest.mark.network
def test_jpl_still_answers_in_the_same_way(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FAINTPATH_DATA", str(tmp_path))
    views, truth = seen_by_jpl()
    for name in ("Eris", "Eros"):
        ra, dec, _ = known_world(name, views.mjd).seen_from(views)
        np.testing.assert_allclose(ra, truth[name][0], atol=0.05 * ARCSECOND)
        np.testing.assert_allclose(dec, truth[name][1], atol=0.05 * ARCSECOND)
    ra, dec, _ = (
        float(one[0])
        for one in known_world("Haumea", np.array([61221.0])).seen_from(
            Viewpoints(np.array([61221.0]), earth(np.array([61221.0])))
        )
    )
    (haumea,) = far_worlds(SquareField(ra, dec, 60), 61221.0)
    assert haumea.name.startswith("136108 Haumea")
    assert np.hypot(haumea.ra - ra, haumea.dec - dec) < ARCSECOND
