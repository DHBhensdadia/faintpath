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
from faintpath.motion import Viewpoints
from faintpath.worlds import UnknownWorldError, known_world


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
VESTA = [entry("Vesta", "other", "2000004"), entry("4 Vesta", ASTEROID, "20000004", "A807 FA")]


@pytest.mark.parametrize(
    ("name", "found", "asked", "official", "command"),
    [
        ("pluto", PLUTO, "pluto", "Pluto", "999"),
        ("Vesta", VESTA, "Vesta", "4 Vesta", "DES=20000004;"),
        ("4 Vesta", VESTA, "vesta", "4 Vesta", "DES=20000004;"),
        ("4", VESTA, "4", "4 Vesta", "DES=20000004;"),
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
    assert worlds._identify(name) == (official, command)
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
        worlds._identify(name)


@pytest.mark.network
def test_jpl_still_answers_in_the_same_way(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FAINTPATH_DATA", str(tmp_path))
    views, truth = seen_by_jpl()
    for name in ("Eris", "Eros"):
        ra, dec, _ = known_world(name, views.mjd).seen_from(views)
        np.testing.assert_allclose(ra, truth[name][0], atol=0.05 * ARCSECOND)
        np.testing.assert_allclose(dec, truth[name][1], atol=0.05 * ARCSECOND)
