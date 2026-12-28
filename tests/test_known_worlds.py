"""The examination with known bodies: a fair choice, a blind search, and an honest comparison."""

import csv
import io
import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from xml.etree.ElementTree import XML as read_xml

import numpy as np
import pytest
from artificial_sky import FIELD, PIXEL, moving, offer
from scipy.stats import binom
from test_find import VISITS, images_around, seen_from_earth
from test_results import example
from test_sky import SKY
from test_subtraction import path
from test_target import world

from faintpath import results, search
from faintpath.archive import ArchiveError
from faintpath.bench import world_command, world_report, world_search, worlds
from faintpath.bench.world_drawing import FAINT, brighter, draw
from faintpath.bench.world_report import Report, Row, expected_light, spread, unlikely, usual_range
from faintpath.bench.world_search import AlongPath, Truth, examine, read, store
from faintpath.bench.worlds import Appearance, Body, Plan, appearances, bodies, question
from faintpath.chance import Chance
from faintpath.cli import main
from faintpath.engine import Candidate
from faintpath.image_index import Differences, ImageList
from faintpath.limits import COLOURS, Limits, light_of_a_unit
from faintpath.measurement import Recipe
from faintpath.motion import Viewpoints, dynamical_time, earth
from faintpath.orbit_search import Found
from faintpath.outcome import Names
from faintpath.results import Result, ResultError
from faintpath.square import SquareField
from faintpath.study import NoStudyError
from faintpath.subtraction import candidates
from faintpath.tracks import Visit
from faintpath.worlds import World

pytestmark = pytest.mark.usefixtures("artificial")

NOW = 61200.0


def answers(monkeypatch: pytest.MonkeyPatch, status: int, text: str) -> None:
    monkeypatch.setattr(worlds, "ask", lambda *_, **__: (status, {}, text.encode()))


def test_bodies_that_are_bright_enough(monkeypatch: pytest.MonkeyPatch):
    # At 40 AU a body gets 16.02 magnitudes fainter than H.
    epoch = str(NOW + 2400000.5)
    lines = [
        ["bright", "4.9", "40", "0", "10", epoch],
        ["faint", "5.3", "40", "0", "10", epoch],
        ["near now", "4.0", "100", "0.8", "0", epoch],
        ["far now", "1.0", "100", "0.8", "180", epoch],
        ["too far now", "-1", "1000", "0.9", "180", epoch],
        # Half a turn ago it was at the near end of its orbit.
        ["far again", "1.0", "100", "0.8", "0", str(NOW + 2400000.5 - 180 / worlds.TURN * 1000)],
        ["dark", None, "40", "0", "0", epoch],
    ]
    answers(monkeypatch, 200, json.dumps({"data": lines}))

    found, dark = bodies(NOW)

    # At 180 AU: 1.0 + 22.6 = 23.6 is too faint for "far now", as long as nothing is wrong.
    assert [body.number for body in found] == ["bright"]
    assert dark == 1
    lines[3][1] = lines[5][1] = "-2"
    answers(monkeypatch, 200, json.dumps({"data": lines}))
    assert [body.number for body in bodies(NOW)[0]] == ["bright", "far now", "far again"]


@pytest.mark.parametrize(
    ("status", "text"), [(500, ""), (200, "{}"), (200, "no"), (200, '{"data":[]}')]
)
def test_no_answer_is_not_an_empty_list(monkeypatch: pytest.MonkeyPatch, status: int, text: str):
    answers(monkeypatch, status, text)
    with pytest.raises(ArchiveError, match="JPL's list of bodies failed"):
        bodies(NOW)


@pytest.fixture
def images(monkeypatch: pytest.MonkeyPatch) -> ImageList:
    """Return a list of images around an invented body, 50 AU away."""
    monkeypatch.setattr(worlds, "known_world", world)
    return images_around(seen_from_earth("Eris"), counts=(400, 15, 400))


def bright(magnitude: float) -> Body:
    """Return the body whose brightness at 50 AU is this one."""
    return Body("Eris", magnitude - 10 * np.log10(50))


def test_every_visit_is_searched_or_has_a_reason(images: ImageList):
    found = appearances(bright(20), images)

    assert len(found) == 3
    first, second, third = found
    assert not first.left_out
    assert first.images >= worlds.FEWEST
    assert abs(first.first - VISITS[0]) < 12
    assert first.sun == pytest.approx(50, abs=0.1)
    assert abs(first.distance - first.sun) < 1.02
    assert first.magnitude == pytest.approx(20, abs=0.1)
    assert first.unsure is not None
    assert second.left_out == f"only {second.images} images"
    assert third.left_out == "this visit is not finished"
    assert first.first < first.middle < first.last
    assert first.day == "2025-06-24"
    assert first.key == "eris-2025-06-24"


@pytest.mark.usefixtures("images")
def test_the_search_counts_from_the_average_time():
    late = images_around(seen_from_earth("Eris"), counts=(400, 15, 400), late=0.3)

    one = appearances(bright(20), late)[0]

    half_way = (one.first + one.last) / 2
    assert one.middle > half_way + 1.5
    fields = [
        np.array(question(replace(one, middle=when), world("Eris"), late)[:2], float)
        for when in (one.middle, half_way)
    ]
    moved = np.hypot(*SquareField(*fields[0], 0).offsets(*fields[1]))
    places = seen_from_earth("Eris")(np.array([one.middle, half_way]))
    steps = SquareField(places[0][0], places[1][0], 0).offsets(places[0][1], places[1][1])
    assert moved == pytest.approx(np.hypot(*steps), abs=0.7)


def test_faint_and_near_bodies_are_not_mentioned(
    images: ImageList, monkeypatch: pytest.MonkeyPatch
):
    assert appearances(bright(21.2), images) == []
    # The middle of the visit decides, and the distance is not the same in all of them.
    limits = sorted(one.magnitude for one in appearances(bright(20), images))
    between = bright(20 + worlds.FAINTEST - np.mean(limits[:2]))
    reasons = [one.left_out for one in appearances(between, images)]
    assert reasons.count("fainter than V 21") in {1, 2}
    monkeypatch.setattr(worlds, "NEAREST", 51.5)
    assert appearances(bright(20), images) == []


def test_a_body_whose_place_nobody_knows_is_left_out(
    images: ImageList, monkeypatch: pytest.MonkeyPatch
):
    def lost(name: str, *_: object) -> Any:
        one = world(name)
        return replace(one, error=one.error + np.array([2e-3, 0]))

    monkeypatch.setattr(worlds, "known_world", lost)
    first, *_ = appearances(bright(20), images)
    assert first.left_out == "its place is uncertain by 8″"


def test_the_question_does_not_tell_where_the_body_is(images: ImageList):
    found = appearances(bright(20), images)
    middles = []
    for one in (found[0], found[2]):
        asked = question(one, world("Eris"), images)
        assert asked == question(one, world("Eris"), images)
        ra, dec, *others = asked
        assert "Eris" not in asked
        assert others[:3] == ["--size", "8", "--visit"]
        middle = np.array([one.middle])
        place = SquareField(float(ra), float(dec), 0).offsets(*seen_from_earth("Eris")(middle))
        assert np.abs(place).max() < worlds.MOVED + 0.5
        assert np.abs(place).max() > 5
        middles.append(np.ravel(place))
    assert np.hypot(*(middles[0] - middles[1])) > 5, "it is somewhere else in every visit"


def test_the_visit_of_the_field_can_have_another_number():
    one = replace(SEEN, first=200.0, last=210.0)
    assert worlds._same_visit([1, 2, 100, 104, 199, 205, 211, 300], one) == 3


def test_a_plan_is_the_same_after_storing(
    images: ImageList, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(worlds, "bodies", lambda _: ([bright(20), bright(25)], 2))
    said: list[str] = []

    plan = Plan.made(images, said.append)

    plan.write(tmp_path / "new" / "plan.json")
    assert Plan.read(tmp_path / "new" / "plan.json") == plan
    assert said == ["2 bodies can be bright enough, and 1 are"]
    assert len(plan.searched) == 1
    text = plan.text()
    assert text.startswith("1 visits of 1 known bodies")
    assert "not Eris, 2026-06-24: this visit is not finished" in text
    assert "no brightness of 2 other bodies" in text


class OnPath(World):
    """The world of the artificial sky, as JPL would tell it."""

    def __init__(self) -> None:
        """Know nothing but the path."""

    def seen_from(self, views: Viewpoints) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return its place. The time in the images is a minute behind."""
        places = np.array([path(mjd) for mjd in views.mjd])
        return places[:, 0], places[:, 1], np.full(len(places), 95.0)


def roles(result: Result) -> list[str]:
    """Return what each image was used for."""
    return list(result.recipe.inputs.values())


SEEN = Appearance("1", "1 World", 60000.0, 60007.0, 60004.0, 30, 20.0, 95.0, 95.0, 0.1)
ASKED = [f"{FIELD.ra}", f"{FIELD.dec}", "--size", f"{FIELD.size / 60}", "--visit", "1"]
FAST = [*ASKED, "--distances", "80", "500", "--planets", "0"]


@pytest.fixture
def sky(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Return a function that decides which images exist."""
    monkeypatch.setattr(search, "far_worlds", lambda *_: [])
    monkeypatch.setattr(search, "PROCESSES", 1)
    return partial(offer, monkeypatch, SKY)


def test_a_body_is_searched_and_measured(sky, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    units: list[float] = []

    def remember(places: Any, distance: Any) -> np.ndarray:
        light = light_of_a_unit(places, distance)
        units.append(float(light[0].mean()))
        return light

    monkeypatch.setattr(world_search, "light_of_a_unit", remember)
    sky(moving(SKY.images(), path, 0.15))

    result, truth = examine(SEEN, OnPath(), FAST)

    assert truth.found == 0
    assert truth.away[0] < 3
    assert truth.same == (True,)
    own = result.outcome.signals[0]
    assert truth.signal == pytest.approx(own.signal, rel=0.2)
    # The model of the sky takes a part of the light away, and this is corrected.
    planted = 0.15 * PIXEL**2 * 23.504 / units[0]
    assert abs(truth.light - planted) < 3 * truth.error
    assert truth.light / truth.error == pytest.approx(truth.signal, rel=0.25)
    assert truth.shown == sum(name.startswith("searched") for name in roles(result))
    assert truth.hidden < 0.5
    assert truth.command == " ".join(["faintpath search", *FAST])

    file = tmp_path / "one.zip"
    store(file, result, truth)
    again = read(file)
    assert again[1] == truth
    assert again[0].outcome.numbers() == result.outcome.numbers()
    assert results.read(file).code == result.code, "it is an ordinary result"


def test_the_light_of_a_body_is_known_again(sky, monkeypatch: pytest.MonkeyPatch):
    kept: list[AlongPath] = []

    class Kept(AlongPath):
        def __init__(self, world: World) -> None:
            super().__init__(world)
            assert self.same([]) == ()
            kept.append(self)

    monkeypatch.setattr(world_search, "AlongPath", Kept)
    sky(moving(SKY.images(), path, 0.15))

    result, truth = examine(SEEN, OnPath(), FAST)

    own = result.outcome.candidates[0]
    beside = replace(own, dec=own.dec + 40 / 3600)
    assert truth.same[0] is True
    assert kept[0].same([beside, own]) == (False, True)
    assert Kept(OnPath()).same([own]) == (False,), "nothing was searched yet"


def test_a_candidate_is_followed_on_its_own_orbit():
    """The path from the numbers in the table is the path that the search has added up."""
    rng = np.random.default_rng(3)
    days = np.sort(rng.uniform(61000, 61030, 40))
    moments = dynamical_time(days)
    views = Viewpoints(moments, earth(moments) + rng.normal(0, 4e-5, (40, 3)))
    field = SquareField(219.5, 14.9, 600)
    visit = Visit(field, views, rng.uniform(0.5, 1, 40))
    bodies = np.array([[60, -40, 3, -2, 1 / 40], [-90, 20, 0, 0, 1 / 74], [0, 0, -1, 1, 1 / 400]])
    nothing = np.zeros(3)
    found = Found(nothing + 9, bodies.astype(float), bodies[:, [4, 4]], nothing, visit, 1)

    told = candidates(found, [SKY.images()[0].exposure])

    for one, true in zip(told, visit.paths(found.bodies), strict=True):
        way = np.stack(world_search._seen(one, field, views), axis=-1)
        assert np.abs(way - true).max() < 0.5


def test_an_empty_place_shows_no_light(sky):
    sky(SKY.images())

    _, truth = examine(SEEN, OnPath(), FAST)

    assert truth.found is None
    assert abs(truth.signal) < 4
    assert abs(truth.light) < 4 * truth.error


def test_nothing_is_measured_outside_of_the_images(sky):
    class Away(OnPath):
        def seen_from(self, views: Viewpoints) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            ra, dec, distance = super().seen_from(views)
            return ra, dec + 1, distance

    sky(SKY.images())

    _, truth = examine(SEEN, Away(), FAST)

    assert np.isnan([truth.light, truth.error, truth.signal]).all()
    assert truth.hidden == 1
    assert truth.shown == 0


def test_a_file_without_a_body_is_refused(tmp_path: Path):
    results.write(tmp_path / "other.zip", {"report.txt": b""})
    with pytest.raises(ResultError):
        read(tmp_path / "other.zip")
    results.write(tmp_path / "other.zip", {world_search.BODY: b"[]"})
    with pytest.raises(ResultError, match="no search of a known body"):
        read(tmp_path / "other.zip")


def test_the_exact_chance_of_a_number():
    np.testing.assert_allclose(spread(np.full(20, 0.3)), binom.pmf(np.arange(21), 20, 0.3))
    mixed = np.array([1, 0, 0.5, 0.5])
    np.testing.assert_allclose(spread(mixed), [0, 0.25, 0.5, 0.25, 0])
    assert unlikely(mixed, 2) == 1
    assert unlikely(mixed, 1) == pytest.approx(0.5), "one and three are equally far away"
    assert unlikely(mixed, 4) == 0
    assert usual_range(np.full(100, 0.5)) == tuple(binom.ppf([0.025, 0.975], 100, 0.5))


def seen(first: float = 60000.0, **other: Any) -> Truth:
    """Return what is known about a body in one visit."""
    values: dict[str, Any] = {
        "command": "faintpath search 1 2",
        "shown": 30,
        "light": 10.0,
        "error": 1.0,
        "signal": 6.0,
        "hidden": 0.0,
        "away": (),
    }
    other.setdefault("same", tuple(away < 15.4 for away in other.get("away", ())))
    own = {k: other.pop(k) for k in ("number", "sun", "distance", "magnitude") if k in other}
    return Truth(replace(SEEN, first=first, last=first + 9, **own), **(values | other))


def test_the_light_comes_from_the_other_visits():
    here = seen(light=99.0, sun=50.0, distance=50.0)
    assert np.isnan(expected_light(here, [])).all()
    assert np.isnan(expected_light(here, [seen(light=np.nan, error=np.nan)])).all()

    one = seen(sun=50.0, distance=50.0, light=20.0, error=1.0)
    assert expected_light(here, [one]) == pytest.approx((20, np.hypot(1, 2)))
    # A body that was twice as near to the Sun and to us had 16 times more light.
    near = seen(sun=25.0, distance=25.0, light=320.0, error=16.0)
    assert expected_light(here, [near]) == pytest.approx((20, np.hypot(1, 2)))
    bad = seen(sun=50.0, distance=50.0, light=40.0, error=3.0)
    assert expected_light(here, [one, bad])[0] == pytest.approx((20 * 9 + 40) / 10)


def searched(truth: Truth, needed: float = 10.0, **other: Any) -> tuple[Result, Truth]:
    """Return a search in which all planets need the same light, and chance reaches 5 σ."""
    distance = np.full(40, 95.0)
    limits = Limits(
        distance,
        np.zeros((40, 2)),
        np.full((len(COLOURS), 40), needed),
        (30.0, 500.0),
        np.ones(1, bool),
        np.ones(1, bool),
    )
    values: dict[str, Any] = {
        "limits": limits,
        "names": Names({}),
        "signals": (),
        "chance": Chance(5.0, -np.log(0.95), 1e-6),
    }
    recipe = Recipe("search", {}, dict.fromkeys(results.STARS, "DR4 1"), {"faintpath": "1.2.3"})
    outcome = example(**(values | other))
    return Result(recipe, outcome, made="2026-12-28 10:00"), truth


OWN = Candidate(9.0, 60000.0, 40.0, 5.0, 97.0, (90.0, 99.0))


def row(needed: float = 10.0, others: tuple[float, float] = (10.0, 1.0), **other: Any) -> Row:
    """Return one line of the comparison."""
    names = {k: other.pop(k) for k in ("limits", "names", "signals") if k in other}
    result, truth = searched(seen(**other), needed, **names)
    return Row(result, truth, others)


def test_the_chance_of_a_body():
    assert row().chance == pytest.approx(0.5)
    assert row(needed=8).chance == pytest.approx(0.977, abs=0.001)
    assert row(needed=np.inf).chance == 0
    assert np.isnan(row(others=(np.nan, np.nan)).chance)
    assert np.isnan(row(needed=np.nan).chance)
    assert np.isnan(row(limits=None).chance)


def test_only_planets_like_the_body_count():
    limits = searched(seen())[0].outcome.limits
    assert limits
    distance, places, needed = (
        np.array(one) for one in (limits.distance, limits.places, limits.needed)
    )
    needed[:, :20] = np.inf
    assert row(limits=replace(limits, needed=needed)).chance == pytest.approx(0.25)
    places[:20, 1] = world_report.INSIDE + 1
    changed = replace(limits, needed=needed, places=places)
    assert row(limits=changed).chance == pytest.approx(0.5), "the first ones are near the border"
    distance[:20] = 95 * np.exp(0.5)
    changed = replace(limits, needed=needed, distance=distance)
    assert row(limits=changed).chance == pytest.approx(0.5 / (1 + np.exp(-0.5)))


@pytest.mark.parametrize(
    ("measured", "words"),
    [
        ({"signal": 3.0}, "too faint: 3.0 σ on its path, 5.0 are needed"),
        ({"signal": -1.0}, "too faint: 0.0 σ on its path, 5.0 are needed"),
        ({"signal": 7.0}, "the search did not follow it, although its path has 7.0 σ"),
        (
            {"signal": 3.0, "hidden": 0.6},
            "3.0 σ on its path, 5.0 are needed. A star hides 60 % of it",
        ),
        (
            {"signal": 3.0, "light": 5.0, "error": 1.0},
            "3.0 σ on its path, 5.0 are needed. In its other visits it is brighter",
        ),
        ({"signal": np.nan}, "no image shows its path"),
        (
            {"signal": 7.0, "away": (99.0, 33.4), "same": (False, True), "signals": (OWN, OWN)},
            "its light is a candidate of 9.0 σ, but on a wrong orbit: 33″ off",
        ),
        ({"signal": 3.0, "away": (2.0,), "signals": (OWN,)}, ""),
    ],
)
def test_every_miss_has_a_reason(measured: dict[str, Any], words: str):
    assert row(**measured).why == words


def test_candidates_that_are_something_else():
    three = (OWN, OWN, OWN)
    known = Names({1: "another world"})
    one = row(away=(200.0, 100.0, 3.0), signals=three, names=known)
    assert one.found
    assert len(one.others) == 1
    assert one.away == 3
    assert one.right_distance is True
    turned = row(away=(200.0, 33.0), same=(False, True), signals=(OWN, OWN))
    assert not turned.found
    assert len(turned.others) == 1, "the light of the body on a wrong orbit is not something else"
    far = replace(OWN, distances=(96.0, 99.0))
    assert row(away=(3.0,), signals=(far,)).right_distance is False
    assert row(away=(3.0,), signals=(replace(OWN, distances=None),)).right_distance is None
    assert row().right_distance is None


NO_PLAN = Plan("2026-12-27", 0, ())


def examination() -> list[tuple[Result, Truth]]:
    """Return three bodies in several visits. The last search has nothing to compare with."""
    return [
        searched(seen(60000.0, number="2", light=30.0, away=(1.0,)), signals=(OWN,)),
        searched(seen(60200.0, number="2", light=30.0, signal=4.0)),
        searched(
            seen(60000.0, number="3", magnitude=19.0, light=5.0, away=(90.0,)), signals=(OWN,)
        ),
        searched(seen(60200.0, number="3", magnitude=19.1, light=5.0)),
        searched(seen(60000.0, number="4", magnitude=18.0, light=5.0)),
    ]


def test_the_report():
    left = replace(SEEN, name="somebody", left_out="only 3 images")
    absent = replace(SEEN, number="9", name="nobody yet")
    visits = [truth.appearance for _, truth in examination()]
    report = Report(
        world_report.rows(examination()), Plan("2026-12-27T00", 2, (*visits, left, absent))
    )

    assert [one.truth.appearance.number for one in report.rows] == ["4", "3", "3", "2", "2"]
    assert len(report.judged) == 4
    text = report.summary()
    assert "5 of 6 visits were searched, of 3 known bodies." in text
    assert "**1 were found, and 2.0 ± 0.0 were expected.**" in text
    assert "the real bodies are harder to find than our limits say." in text
    assert "| 0 to 10 % | 2 | 0.0 | 0 to 0 | 0 |" in text
    assert "| 90 to 100 % | 2 | 2.0 | 2 to 2 | 1 |" in text
    assert "within 1.0″" in text
    assert "68 % range for 1 of 1" in text
    assert "Other candidates: in 1 of 5 searches. " in text
    assert "Milky Way" not in text, "all fields are at the same place"

    page = report.page("drawing.svg")
    assert page.startswith("Known distant bodies, searched as if nobody knew them.")
    assert "up to 90″ beside the body" in page
    assert "with faintpath 1.2.3. The list of images is from 2026-12-27." in page
    assert "](drawing.svg)" in page
    assert "drawing" not in report.page()
    assert "- somebody, 2023-02-25: only 3 images" in page
    assert "Not searched yet:\n\n- nobody yet, " in page
    assert "no brightness of 2 other bodies" in page
    lines = [line for line in page.splitlines() if line.startswith("| 1 World")]
    assert "| 40.0000, +5.0000 | 9.0 σ | below 1 in 1,000 | 97 AU | " in lines.pop()
    assert len(lines) == 5
    assert "| ? | **no** |" in lines[0]
    assert "| 100 % | yes | 9.0 σ | 1.0″ | 97 AU (90 to 99) |  |" in lines[3]
    assert {line.count("|") for line in lines} == {11}

    first, *_ = csv.DictReader(io.StringIO(report.csv()))
    assert first["number"] == "4"
    assert first["chance"] == "nan"
    assert first["found"] == "no"
    every = list(csv.DictReader(io.StringIO(report.csv())))
    assert [line["off_by_arcsec"] for line in every] == ["", "", "", "1.00", ""]
    assert every[1]["other_candidates"] == "1"


def test_a_name_never_breaks_a_table():
    name = "229762 G!kun||'homdima"
    truth = seen(away=(200.0,))
    truth = replace(truth, appearance=replace(truth.appearance, name=name))
    report = Report(
        world_report.rows([searched(truth, signals=(OWN,))]),
        Plan("2026-12-27T00", 0, (truth.appearance,)),
    )
    lines = [line for line in report.page().splitlines() if line.startswith("| 229762")]

    assert len(lines) == 2, "one line for the search, one for the other candidate"
    assert all(r"G!kun\|\|'homdima | " in line for line in lines)
    assert name in report.csv()


def test_the_report_names_the_direction_of_a_difference():
    lucky = [row(needed=20.0, away=(1.0,), signals=(OWN,)) for _ in range(3)]
    usual = [row(away=(1.0,), signals=(OWN,)), row()]

    assert "bodies are easier to find than our limits say." in Report(lucky, NO_PLAN).summary()
    assert "the real bodies agree with our limits." in Report(usual, NO_PLAN).summary()


def test_fields_close_to_the_centre_of_the_milky_way_are_counted_apart():
    quiet, busy = row(), row(away=(90.0, 80.0), signals=(OWN, OWN))
    place = SquareField(270.0, -20.0, 480.0)
    outcome = replace(busy.result.outcome, field=place)
    centre = replace(busy, result=replace(busy.result, outcome=outcome))

    assert centre.from_centre == pytest.approx(9.52, abs=0.01)
    line = Report([quiet, quiet, centre], NO_PLAN).summary().splitlines()[-1]
    assert "in 1 of 3 searches" in line
    assert (
        "Closer than 20° to the centre of the Milky Way it is 1 of 1, everywhere else 0 of 2"
        in line
    )


def test_a_report_without_any_comparison():
    report = Report(world_report.rows(examination()[-1:]), Plan("2026-12-27", 0, ()))
    assert report.summary().endswith("There is nothing to compare yet.")
    empty = Report([], Plan("2026-12-27", 0, (SEEN,)))
    assert "Not searched yet" in empty.page()
    assert "brightness" not in empty.page()


def test_far_candidates_without_an_end():
    endless = replace(OWN, distances=(90.0, np.inf))
    report = Report([row(away=(3.0,), signals=(endless,))], NO_PLAN)
    assert "97 AU (over 90)" in report.page()


def test_the_drawing_shows_every_visit():
    many = [
        row(
            others=(10 * 10 ** (0.4 * k), 1.0),
            away=(1.0,) * int(k > 0),
            signals=(OWN,) * int(k > 0),
        )
        for k in np.linspace(-2, 3, 60).tolist()[1:]
    ]
    hopeless = row(needed=np.inf)
    assert brighter(hopeless) == brighter(row(limits=None)) == FAINT
    tree = read_xml(draw([*many, row(limits=None), hopeless]))
    titles = [title.text or "" for title in tree.iter("{http://www.w3.org/2000/svg}title")]
    assert sum(text.endswith(": found") for text in titles) == 36
    assert sum(text.endswith("not found") for text in titles) == 24
    assert [text for text in titles if " of " in text] == ["0 of 20", "16 of 20", "20 of 20"]
    assert read_xml(draw([])) is not None


@pytest.fixture
def bench(images: ImageList, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Examine an invented body, with a search that takes no time."""
    here = SimpleNamespace(asked=[], problem=None, listed=images)

    def quickly(one: Appearance, _: Any, asked: list[str]) -> tuple[Result, Truth]:
        here.asked.append((one.key, asked))
        if here.problem:
            raise here.problem
        found = len(here.asked) % 2 == 1
        truth = replace(seen(), appearance=one, away=(1.0,) * found, same=(True,) * found)
        return searched(truth, signals=(OWN,) * found)

    monkeypatch.setattr(worlds, "bodies", lambda _: ([bright(20)], 0))
    monkeypatch.setattr(worlds, "FINISHED", -1.0)
    monkeypatch.setattr(worlds, "FEWEST", 1)
    monkeypatch.setattr(world_command, "current", lambda _: here.listed)
    monkeypatch.setattr(world_command, "examine", quickly)
    return here


def test_one_command_does_everything(bench, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    folder = str(tmp_path / "worlds")

    assert main(["bench", "worlds", "run", folder]) == 0

    text = capsys.readouterr().out
    assert [key for key, _ in bench.asked] == [
        "eris-2025-06-24",
        "eris-2025-12-21",
        "eris-2026-06-24",
    ]
    assert "3 visits of 1 known bodies fulfil the rule." in text
    assert "Eris, 2025-06-24: found with 9.0 σ, " in text
    assert "Eris, 2025-12-21: not found, " in text
    assert "3 of 3 visits were searched, of 1 known bodies." in text

    assert main(["bench", "worlds", "run", folder]) == 0
    assert len(bench.asked) == 3, "everything is there already"
    assert main(["bench", "worlds", "show", folder, "--out", str(tmp_path / "out")]) == 0
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [
        "known-worlds.csv",
        "known-worlds.md",
        "known-worlds.svg",
    ]
    assert main(["bench", "worlds", "run", folder, "--again"]) == 0
    assert len(bench.asked) == 6


def test_several_computers_share_the_searches(bench, tmp_path: Path, capsys):
    folder = str(tmp_path)
    assert main(["bench", "worlds", "plan", folder]) == 0
    assert "\n3 searches to do\n" in capsys.readouterr().out
    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(tmp_path / world_command.PLAN, other)
    assert main(["bench", "worlds", "run", str(other), "--part", "1/2"]) == 0
    assert main(["bench", "worlds", "run", folder, "--part", "2/2"]) == 0
    assert len({key for key, _ in bench.asked}) == len(bench.asked) == 3
    for file in other.glob("*.zip"):
        shutil.copy(file, folder)
    assert "were searched" not in capsys.readouterr().out
    assert main(["bench", "worlds", "run", folder, "--part", "2/2"]) == 0
    assert len(bench.asked) == 3, "a part can be continued"
    assert main(["bench", "worlds", "plan", folder]) == 0
    assert "\n0 searches to do\n" in capsys.readouterr().out


@pytest.mark.parametrize("part", ["0/2", "3/2", "1", "a/b"])
def test_impossible_parts(part: str, capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit):
        main(["bench", "worlds", "run", "folder", "--part", part])
    assert "must be like 2/10" in capsys.readouterr().err


@pytest.mark.parametrize(
    "problem", [ArchiveError("no answer"), MemoryError(), NoStudyError(1), ValueError("x")]
)
def test_a_failed_search_does_not_stop_the_others(
    bench, tmp_path: Path, capsys, problem: Exception
):
    bench.problem = problem
    assert main(["bench", "worlds", "run", str(tmp_path)]) == 1
    assert len(bench.asked) == 3
    assert capsys.readouterr().err.count("failed: ") == 3
    assert not list(tmp_path.glob("*.zip"))


def test_a_search_is_done_again_if_its_images_are_not_the_same(
    bench, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    assert main(["bench", "worlds", "run", str(tmp_path)]) == 0
    first, second, third = sorted(tmp_path.glob("*.zip"))
    shutil.copy(third, tmp_path / "eris-2025-06-01.zip")
    first.write_bytes(b"damaged")
    assert main(["bench", "worlds", "show", str(tmp_path)]) == 0
    assert "2 of 3 visits were searched" in capsys.readouterr().out
    result, truth = read(second)
    store(second, replace(result, missing=("one image",)), truth)
    exchanged = Differences(["one image"], [], [])
    nothing = Differences([], [], [])

    assert main(["bench", "worlds", "plan", str(tmp_path)]) == 0
    assert "\n2 searches to do\n" in capsys.readouterr().out
    monkeypatch.setattr(ImageList, "differences", lambda *_: exchanged)
    assert main(["bench", "worlds", "plan", str(tmp_path)]) == 0
    assert "\n3 searches to do\n" in capsys.readouterr().out
    monkeypatch.setattr(ImageList, "differences", lambda *_: nothing)
    assert not world_command.outdated(tmp_path, read(third)[1].appearance, bench.listed)


def test_nothing_works_without_a_list_or_an_answer(
    bench, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    def silent(_: float) -> None:
        raise ArchiveError("JPL is silent")

    assert main(["bench", "worlds", "show", str(tmp_path)]) == 1
    assert main(["bench", "worlds", "run", str(tmp_path), "--part", "1/2"]) == 1
    monkeypatch.setattr(worlds, "bodies", silent)
    assert main(["bench", "worlds", "run", str(tmp_path)]) == 1
    assert "JPL is silent" in capsys.readouterr().err
    bench.listed = None
    assert main(["bench", "worlds", "run", str(tmp_path)]) == 1
