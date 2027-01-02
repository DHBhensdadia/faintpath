"""Everything that is asked about one candidate, from the stored search to the answer."""

import contextlib
import json
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from artificial_sky import moving, offer
from conftest import VISIT
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter
from test_possible import GROUND, candidate
from test_search import SEARCH
from test_subtraction import SKY, path

from faintpath import again, elsewhere, evidence_command, inquiry, results
from faintpath import search as module
from faintpath.again import Area
from faintpath.archive import ArchiveError
from faintpath.cli import main
from faintpath.elsewhere import OtherVisit, Part
from faintpath.engine import Candidate
from faintpath.environment import software_versions
from faintpath.evidence import Answer, Evidence
from faintpath.image_index import EXPOSURE, STRANGE, ImageList
from faintpath.inquiry import GoneError, Inquiry, inquire, number_of
from faintpath.motion import Viewpoints, dynamical_time, earth
from faintpath.orbit_search import Found, Ground
from faintpath.outcome import Names
from faintpath.results import Result
from faintpath.search import order_of as search_order
from faintpath.square import SquareField
from faintpath.study import NoStudyError
from faintpath.worlds import Seen

pytestmark = pytest.mark.usefixtures("artificial")

STEP, SIDE, WIDTH = 3.0, 301, 3.0
LISTED = ImageList("", (), np.zeros(0, EXPOSURE), np.zeros(0, STRANGE))
"""The tests decide what is in the other visits, so nobody reads this list."""


TRUE = "the right one"
USUAL = 2.5
"""Signal of the world in each image of another visit, if it is there."""


def area(name: str, first: float, strength: float, unit: float, seed: int = 1) -> Area:
    """Return images of ten days with noise, and the world with so many σ in each of them.

    A body with this light (`unit`) has `USUAL` σ there.
    """
    count = 16
    times = first + np.linspace(0, 10, count)
    field = SquareField(*path(float(times.mean())), SIDE * STEP)
    white = np.random.default_rng(seed).normal(size=(count, SIDE, SIDE))
    images = gaussian_filter(white, (0, WIDTH / STEP, WIDTH / STEP))
    images /= images.std()
    steps = STEP * (np.arange(SIDE) - SIDE // 2)
    for image, mjd in zip(images, times.tolist(), strict=True):
        ra, dec = path(mjd)
        north, west = (float(value) for value in field.offsets(np.array(ra), np.array(dec)))
        away = (north - steps[:, None]) ** 2 + (west - steps) ** 2
        image += strength * np.exp(-away / (4 * WIDTH**2))
    moments = dynamical_time(times)
    views = Viewpoints(moments, earth(moments))
    weight = np.full(images.shape, (USUAL / unit) ** 2)
    return Area(name, field, views, images * np.sqrt(weight), weight, STEP)


@pytest.fixture(scope="module")
def searched(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Result:
    """Return the stored search in which the world was found, in the artificial sky."""
    request.getfixturevalue("artificial")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("FAINTPATH_DATA", str(tmp_path_factory.mktemp("searched")))
        known(patch)
        assert main(SEARCH) == 0
        return results.every()[0][0]


def known(patch: pytest.MonkeyPatch) -> None:
    """Put the world into the images, and its name into JPL's list."""

    def worlds(_: SquareField, mjd: float) -> list[Seen]:
        return [Seen(TRUE, *path(mjd), None)]

    offer(patch, SKY, moving(SKY.images(), path, 0.15))
    patch.setattr(module, "far_worlds", worlds)
    patch.setattr(module, "PROCESSES", 1)


@pytest.fixture(scope="module")
def remains(searched: Result) -> elsewhere.Remains:
    """Return what is left of its images. This is calculated only once."""
    with pytest.MonkeyPatch.context() as patch:
        known(patch)
        return elsewhere.maps(search_order(searched))


@pytest.fixture
def world(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    searched: Result,
    remains: elsewhere.Remains,
) -> Callable[..., None]:
    """Return a function that decides what the other images show."""
    monkeypatch.setenv("FAINTPATH_DATA", str(tmp_path))
    known(monkeypatch)
    monkeypatch.setattr(inquiry, "maps", lambda *_: remains)
    monkeypatch.setattr(inquiry, "PAUSES", ())
    # Fewer orbits are faster. The tests of `again` use as many as the command.
    monkeypatch.setattr(again, "ORBITS", 8_000)
    monkeypatch.setattr(again, "KEPT", 50)
    unit = Inquiry(searched, 1).possible.light

    def decide(
        *,
        nights: float | str | Exception | None = None,
        months: tuple[float | Exception | None, ...] = (),
        passing: list[Seen] | Exception | None = None,
        careful: float = 1.0,
    ) -> None:
        """Say how bright the world is in ZTF and in each other visit, in σ for each image.

        A text or nothing stands for images that are not there. Careful images state this much more
        variance than they have.
        """

        def stated(images: Area) -> Area:
            return replace(images, light=images.light / careful, weight=images.weight / careful)

        def near(_: float, __: float, ___: float, radius: float) -> list[Seen]:
            if isinstance(passing, Exception):
                raise passing
            return passing or [] if radius == inquiry.PASSING else []

        def shots(*_: object) -> list[SimpleNamespace]:
            if isinstance(nights, Exception):
                raise nights
            return [] if nights is None else [SimpleNamespace(band="zr")] * 16

        def images(shown: list, *_: object) -> tuple[Area, list] | None:
            found = stated(area("ztf", VISIT - 5, float(str(nights)), unit, 3)) if shown else None
            return (found, shown) if found else None

        def visits(one: Inquiry, _: ImageList) -> list[OtherVisit]:
            return [
                OtherVisit(20.0 * k, f"visit {k}", 10.0 * k, (Part(one.field, 1.0),) * 2)
                for k in range(1, len(months) + 1)
            ]

        def load(_: Inquiry, visit: OtherVisit, number: int, __: ImageList) -> Area | None:
            light = months[int(visit.when[-1]) - 1]
            if isinstance(light, Exception):
                raise light
            if light is None or number:
                return None
            return stated(area(visit.when, VISIT + visit.after, light, unit, int(visit.after)))

        monkeypatch.setattr(inquiry, "bodies_near", near)
        monkeypatch.setattr(inquiry.ztf, "shots", shots)
        monkeypatch.setattr(inquiry.ztf, "area", images)
        monkeypatch.setattr(inquiry.ztf, "factors", lambda *_: np.ones(200))
        monkeypatch.setattr(Inquiry, "other_visits", visits)
        monkeypatch.setattr(Inquiry, "load", load)
        monkeypatch.setattr(evidence_command, "current", lambda _: LISTED)

    return decide


def hidden(result: Result) -> Result:
    """Return the same search, without the names of known worlds."""
    return replace(result, outcome=replace(result.outcome, names=Names({})))


def ask(result: Result, **more: Any) -> Evidence:
    """Collect the evidence for the strongest signal."""
    return inquire(hidden(result), 1, LISTED, lambda _: None, **more)


def test_a_known_world_is_recognised_by_its_path(world, searched: Result):
    def near(ra: float, dec: float, mjd: float, radius: float) -> list[Seen]:
        place = path(mjd)
        away = float(np.hypot(ra - place[0], dec - place[1])) * 3600
        return [Seen(f"only at {mjd}", ra, dec, 20.0)] + [Seen(TRUE, *place, 20.0)] * (
            away < radius
        )

    world()
    assert inquire(searched, 1, LISTED, print).known == TRUE
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inquiry, "bodies_near", near)
        found = ask(searched)
    assert (found.answer, found.known) == (Answer.KNOWN, TRUE)
    assert not found.looks


def test_a_real_world_is_there_again(world, searched: Result):
    world(nights=USUAL, months=(USUAL, USUAL))
    found = ask(searched, every=True)

    assert found.answer is Answer.THERE
    night, months = found.looks
    assert night.times > 100
    assert months.times > 100
    assert [row.name for row in months.rows] == ["SPHEREx, visit 1", "SPHEREx, visit 2"]
    for row in (*night.rows, *months.rows):
        assert row.found > 6
        middle = len(row.picture) // 2
        brightest = np.unravel_index(np.nanargmax(row.picture), row.picture.shape)
        assert np.hypot(*(np.array(brightest) - middle)) < 3
        assert row.picture[middle, middle] == pytest.approx(row.found, abs=1.5)
    assert found.candidate == searched.outcome.signals[0]
    assert {row.name for row in found.parts} >= {"first half of the visit"}
    assert found.size == searched.outcome.field.size


@pytest.mark.usefixtures("world")
def test_the_evidence_measures_signals_as_the_search_does(searched: Result):
    one = Inquiry(hidden(searched), 1)
    assert one.noise == pytest.approx(1, abs=0.1)
    assert one.possible.signal.max() == pytest.approx(one.candidate.signal, rel=0.05)
    assert one.shown.signal == pytest.approx(one.candidate.signal, rel=0.1)


def test_the_evidence_follows_the_orbit_that_has_the_signal(world, searched: Result):
    """The stored orbit was fitted once more. For a false candidate, it can be far away."""
    world()
    first = searched.outcome.signals[0]
    other = replace(hidden(searched).outcome, signals=(replace(first, dec=first.dec + 12 / 3600),))
    one = Inquiry(replace(searched, outcome=other), 1)

    assert one.signal == pytest.approx(first.signal, abs=0.01)
    assert one.possible.signal.max() == pytest.approx(first.signal, abs=0.1)
    found, usual = (x.path(x.single.views) for x in (one, Inquiry(searched, 1)))
    np.testing.assert_allclose(found, usual, atol=0.1)


def test_the_right_signal_is_taken_among_several():
    bodies = np.array([[40.0 * k, -40.0 * k, 1, 1, 1 / 90] for k in range(4)])
    fitted = bodies + np.array([20.0, 0, 0, 0, 0])
    signal = np.array([9.0, 8.0, 7.0, 6.0])
    found = Found(signal, fitted, bodies, fitted[:, [4, 4]], signal, GROUND.visit, 1)
    for k in range(4):
        assert number_of(candidate(GROUND, fitted[k]), found) == k
        assert number_of(candidate(GROUND, bodies[k]), found) == k
    with pytest.raises(GoneError):
        number_of(candidate(GROUND, bodies[0] - np.array([50.0, 0, 0, 0, 0])), found)


def test_a_signal_that_is_gone_is_no_question(
    world, searched: Result, capsys: pytest.CaptureFixture[str], tmp_path: Path
):
    world()
    first = searched.outcome.signals[0]
    other = replace(hidden(searched).outcome, signals=(replace(first, dec=first.dec + 60 / 3600),))
    gone = replace(searched, outcome=other)
    with pytest.raises(GoneError):
        Inquiry(gone, 1)

    file = tmp_path / "gone.zip"
    results.write(file, gone.files())
    assert main(["evidence", str(file), "1"]) == 1
    assert "does not find candidate 1 in its images any more" in capsys.readouterr().err


def test_a_wrong_stated_noise_changes_nothing(world, searched: Result, remains: elsewhere.Remains):
    """In a crowd all images state too much noise. The page has to measure it.

    Without that, all signals would be 41 % too high or too low. Some differ by up to 20 %, because
    the limit for a single image is in units of the stated noise, as in a search.
    """
    world(nights=USUAL, months=(USUAL,))
    right = ask(searched, every=True)
    world(nights=USUAL, months=(USUAL,), careful=2.0)
    wrong = replace(remains, light=remains.light / 2, weight=remains.weight / 2)
    found = ask(searched, every=True, remains=wrong)

    assert found.answer is right.answer
    for one, other in zip(found.looks, right.looks, strict=True):
        for row, same in zip(one.rows, other.rows, strict=True):
            assert row.found == pytest.approx(same.found, rel=0.2)
            assert row.expected == pytest.approx(same.expected, rel=0.2)
            middle = len(row.picture) // 2
            assert row.picture[middle, middle] == pytest.approx(row.found, rel=0.1)
    one, usual = (Inquiry(hidden(searched), 1, images) for images in (wrong, remains))
    assert one.noise == pytest.approx(usual.noise / np.sqrt(2), rel=0.02)
    assert one.shown.signal == pytest.approx(one.possible.signal.max(), rel=0.1)


def signal_along(ground: Ground, paths: NDArray[np.float64]) -> float:
    """Return how many σ there are along a path."""
    _, light, weight, _ = ground.along(paths)
    return float(light.sum() / np.sqrt(weight.sum()))


def test_a_very_bright_world_is_there_again(
    world, searched: Result, monkeypatch: pytest.MonkeyPatch
):
    """No image counts more than 4 σ, so close to a very bright body the signal is flat."""
    world()
    offer(monkeypatch, SKY, moving(SKY.images(), path, 30.0))
    bright = elsewhere.maps(search_order(searched))
    one = Inquiry(hidden(searched), 1, bright)
    assert one.dimmed > 20
    assert Inquiry(hidden(searched), 1).dimmed == 1
    path_in_images = one.path(one.single.views)
    for ground, along in (
        (one.ground, one.ground.visit.paths(one.possible.bodies[[one.possible.best]])),
        (one.single.ground(), path_in_images[None]),
    ):
        there, beside = (signal_along(ground, along + np.array([0, off])) for off in (0, 3))
        assert beside < 0.98 * there

    for later in (60, 150):
        images = area("later", VISIT + later, 100 * USUAL, one.possible.light / 100, later)
        found = one.look_again([images])
        assert found
        assert found.times > 1000
        assert found.rows[0].found == pytest.approx(found.rows[0].expected, rel=0.3)
        assert found.rows[0].picture[5:-5, 5:-5].max() == pytest.approx(
            found.rows[0].found, rel=0.2
        )


def test_what_is_not_there_again_is_no_body(world, searched: Result):
    world(nights=0.0, months=(0.0,))
    asked = []
    found = inquire(hidden(searched), 1, LISTED, asked.append)

    assert found.answer is Answer.NOTHING
    assert len(found.looks) == 1
    assert not any("visit" in line for line in asked)  # the answer was clear before


def test_the_page_knows_that_a_body_is_very_bright(
    world, searched: Result, monkeypatch: pytest.MonkeyPatch
):
    world(nights=0.0)
    found = ask(searched)
    assert found.dimmed == 1
    assert found.again == pytest.approx(found.candidate.signal, abs=0.01)
    monkeypatch.setattr(inquiry, "dimming", lambda *_: 2.0)
    assert ask(searched).dimmed == 2


def test_other_visits_are_asked_until_the_answer_is_clear(world, searched: Result):
    world(months=(None, 0.0, 0.0))
    asked = []
    found = inquire(hidden(searched), 1, LISTED, asked.append, fields=6)

    assert found.answer is Answer.NOTHING
    assert found.skipped == ("ZTF has no image of these nights",)
    assert [line for line in asked if "visit" in line] == [
        "Looking at the visit of visit 1, field 1 of 2",
        "Looking at the visit of visit 1, field 2 of 2",
        "Looking at the visit of visit 2, field 1 of 2",
        "Looking at the visit of visit 2, field 2 of 2",
    ]


def test_the_number_of_fields_is_limited(world, searched: Result):
    world(months=(None, 0.0))
    found = ask(searched, fields=1)
    assert found.answer is Answer.UNDECIDED
    assert found.skipped[-1] == "the places in all other visits need 4 fields, and 1 were loaded"


def test_services_that_do_not_answer_are_named(world, searched: Result):
    broken = ArchiveError("no answer")
    world(nights=broken, passing=broken)
    found = ask(searched)

    assert found.answer is Answer.UNDECIDED
    assert found.skipped == (
        "no answer, so passing asteroids are not known",
        "ZTF could not be asked: no answer",
        "SPHEREx has not seen this place in another visit yet",
    )
    assert not found.complete
    found = inquire(hidden(searched), 1, None, print, hidden={inquiry.NAMES, inquiry.NIGHTS})
    assert found.skipped[0] == "ZTF"
    assert found.skipped[1].startswith("the other visits of SPHEREx are not known")
    assert not found.complete
    world()
    assert ask(searched).complete


def test_a_visit_without_a_connection_does_not_end_the_work(world, searched: Result):
    world(months=(ArchiveError("no connection"), 0.0))
    found = ask(searched, every=True)
    assert [row.name for one in found.looks for row in one.rows] == ["SPHEREx, visit 2"]
    assert found.skipped[1] == "no connection, so the visit of visit 1 is not complete"
    assert len(found.skipped) == 2
    assert not found.complete


def test_an_archive_that_does_not_answer_is_asked_again(monkeypatch: pytest.MonkeyPatch):
    answers: list[Any] = [ArchiveError("busy"), "first", ArchiveError("busy"), "second"]
    waited, told = [], []
    monkeypatch.setattr(inquiry.time, "sleep", waited.append)

    def ask_it() -> str:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(inquiry, "PAUSES", (30.0, 120.0))
    patient = inquiry.Patience(told.append)
    assert [patient(ask_it), patient(ask_it)] == ["first", "second"]
    assert waited == [30, 120]
    assert told == [f"No answer. The same question again in {pause} s" for pause in (30, 120)]
    answers.append(ArchiveError("still busy"))
    with pytest.raises(ArchiveError, match="still busy"):
        patient(ask_it)


def test_an_answer_with_gaps_is_asked_for_again(
    world, searched: Result, capsys: pytest.CaptureFixture[str]
):
    results.keep(hidden(searched), print)
    code = hidden(searched).code
    world(nights=ArchiveError("no answer"))
    assert main(["evidence", code]) == 0
    assert "Not every archive has answered. Ask again later" in capsys.readouterr().out

    world(nights=0.0)
    assert main(["evidence", code]) == 0
    assert "ANSWER: no body" in capsys.readouterr().out

    world(nights=0.0, months=(ArchiveError("no answer"),))
    assert main(["evidence", code, "--all"]) == 0
    assert "the visit of visit 1 is not complete" in capsys.readouterr().out
    assert main(["evidence", code]) == 0
    assert "This is the answer from" in capsys.readouterr().err
    world(nights=0.0, months=(0.0,))
    assert main(["evidence", code, "--all"]) == 0
    assert "SPHEREx, visit 1" in capsys.readouterr().out


def test_a_field_with_too_many_stars_does_not_end_the_inquiry(
    world, searched: Result, capsys: pytest.CaptureFixture[str]
):
    results.keep(hidden(searched), print)
    code = hidden(searched).code
    world(nights=0.0, months=(MemoryError(),))
    assert main(["evidence", code, "--all"]) == 0
    told = capsys.readouterr().out
    assert "ANSWER: no body" in told
    assert "a field of the visit of visit 1 has too many stars for this computer's memory" in told
    assert "Ask again later" not in told


@pytest.mark.usefixtures("world")
@pytest.mark.parametrize("cause", [ArchiveError("no connection"), ValueError("too few")])
def test_only_a_missing_connection_is_worth_another_question(
    searched: Result, cause: Exception, monkeypatch: pytest.MonkeyPatch
):
    """A visit that did not arrive must not look like one that shows nothing."""

    def broken(*_: object) -> elsewhere.Remains:
        raise NoStudyError(1) from cause

    one = Inquiry(hidden(searched), 1)
    monkeypatch.setattr(inquiry, "maps", broken)
    monkeypatch.setattr(inquiry, "order", lambda *_: "an order")
    visit = OtherVisit(20.0, "visit 1", 10.0, (Part(one.field, 1.0),))
    if isinstance(cause, ArchiveError):
        with pytest.raises(ArchiveError, match="no connection"):
            one.load(visit, 0, LISTED)
    else:
        assert one.load(visit, 0, LISTED) is None


def test_new_images_of_ztf_may_come_later(world, searched: Result, monkeypatch: pytest.MonkeyPatch):
    world()
    monkeypatch.setattr(inquiry, "today", lambda: VISIT + 30)
    assert ask(searched).skipped[0] == "ZTF has no image of these nights that is public yet"
    monkeypatch.setattr(inquiry.ztf, "SOUTHEST", 80)
    assert ask(searched).skipped[0] == "ZTF does not see this part of the sky"


def test_an_asteroid_that_passes_is_named(world, searched: Result):
    world(passing=[Seen("433 Eros", 40, 5, 15.0)], nights=0.0)
    assert "433 Eros" in [reason.about for reason in ask(searched).reasons]
    world(passing=[Seen("433 Eros", 40, 5, 25.0)], nights=0.0)
    assert "433 Eros" not in [reason.about for reason in ask(searched).reasons]


def test_asteroids_are_looked_up_at_the_place_and_time_of_the_bright_moments(
    world, searched: Result, monkeypatch: pytest.MonkeyPatch
):
    world()
    asked = []

    def near(ra: float, dec: float, mjd: float, _: float) -> list[Seen]:
        asked.append(mjd)
        away = np.hypot(ra - path(mjd)[0], dec - path(mjd)[1]) * 3600
        return [Seen(f"at {mjd}", ra, dec, 15.0)] if away < inquiry.PASSING else []

    monkeypatch.setattr(inquiry, "bodies_near", near)
    one = Inquiry(hidden(searched), 1)
    found = one.passing()
    moments = one.shown.strongest(inquiry.MOMENTS)
    assert asked == [pytest.approx(one.times[own].mean()) for own in moments]
    assert [own.tolist() for _, own in found] == [own.tolist() for own in moments]


def test_a_star_beside_the_path_is_named(world, searched: Result):
    """The stars of the artificial sky have no brightness in Gaia, so they get one here."""
    world(nights=0.0)
    one = Inquiry(hidden(searched), 1)
    views = one.single.views
    ra, dec = one.field.places(*one.path(views).T)
    assert one._stars(views, ra, dec) == []
    sky = one.order.stars.field
    close = replace(
        sky,
        ra=np.full(len(sky), ra[0] + 4 / 3600),
        dec=np.full(len(sky), dec[0]),
        g=np.append(np.full(len(sky) - 1, 25.0), 12.3),
    )
    one.order = replace(one.order, stars=replace(one.order.stars, field=close))
    ((name, about, own),) = one._stars(views, ra, dec)
    assert name == "the rest of a star beside the path"
    assert re.fullmatch(r"magnitude 12\.3, \d″ from the path", about)
    assert own[0]


def test_a_field_that_cannot_be_studied_is_left_out(searched: Result, remains, monkeypatch):
    def impossible(*_: object) -> None:
        raise NoStudyError(1)

    known(monkeypatch)
    one = Inquiry(hidden(searched), 1, remains)
    visit = OtherVisit(20, "later", 10, (Part(one.field, 1.0),))
    monkeypatch.setattr(inquiry, "order", lambda *_: None)
    assert one.load(visit, 0, LISTED) is None
    monkeypatch.setattr(inquiry, "order", lambda *_: "an order")
    monkeypatch.setattr(inquiry, "maps", lambda *_: remains)
    loaded = one.load(visit, 0, LISTED)
    assert loaded
    assert loaded.name == "later"
    monkeypatch.setattr(inquiry, "maps", impossible)
    assert one.load(visit, 0, LISTED) is None


def test_the_command_tells_stores_and_draws(
    world,
    searched: Result,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    world(nights=0.0)
    results.keep(hidden(searched), print)
    code = hidden(searched).code
    assert main(["evidence", code, "1", "--save", str(tmp_path / "all.json")]) == 0

    told = capsys.readouterr()
    assert "ANSWER: no body" in told.out
    assert "ZTF: 16 images (red 16)" in told.out
    numbers = json.loads((tmp_path / "all.json").read_text())
    assert numbers["answer"] == "no body"
    drawn = results.folder() / f"evidence-{code}-1.svg"
    assert "No body" in drawn.read_text()

    world(nights=ArchiveError("must not be asked"))
    assert main(["evidence", code]) == 0
    again = capsys.readouterr()
    assert again.out.split("ANSWER")[1].split("/")[0] == told.out.split("ANSWER")[1].split("/")[0]
    assert "Ask for a new one with --again" in again.err
    other = {**software_versions(), "faintpath": "another version"}
    with monkeypatch.context() as changed:
        changed.setattr(evidence_command, "software_versions", lambda: other)
        assert main(["evidence", code]) == 0
    assert "ANSWER: undecided" in capsys.readouterr().out

    world(nights=0.0)
    assert main(["evidence", code, "--again"]) == 0
    assert "ANSWER: no body" in capsys.readouterr().out

    assert main(["results", "delete", code]) == 0
    assert not list(results.folder().glob("evidence-*"))


def test_a_search_says_how_to_test_what_nobody_knows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setenv("FAINTPATH_DATA", str(tmp_path))
    known(monkeypatch)
    assert main(SEARCH) == 0
    assert "faintpath evidence" not in capsys.readouterr().out
    monkeypatch.setattr(module, "far_worlds", lambda *_: [])
    assert main([*SEARCH, "--distances", "80", "499"]) == 0
    told = capsys.readouterr().out
    assert re.search(r"Is candidate 1 real\? Test it: faintpath evidence [0-9a-f]{12} 1", told)


@pytest.mark.parametrize(
    ("words", "problem"),
    [
        (["abc"], "There is no result abc"),
        (["CODE", "99"], "has the signals 1 to"),
        (["CODE", "0"], "has the signals 1 to"),
        (["CODE", "1", "--fields", "99"], "must be from 0 to 40"),
    ],
)
def test_wrong_questions_are_explained(
    world, searched: Result, words: list[str], problem: str, capsys: pytest.CaptureFixture[str]
):
    world()
    results.keep(searched, print)
    asked = ["evidence", *(word.replace("CODE", searched.code) for word in words)]
    with contextlib.suppress(SystemExit):
        assert main(asked) != 0
    assert problem in capsys.readouterr().err


def test_the_first_unknown_candidate_is_meant(searched: Result):
    strong = replace(searched.outcome, signals=(Candidate(9, 60000, 40, 5, 90),) * 3)
    assert evidence_command._number(replace(searched, outcome=strong), None) == 2
    nothing = replace(searched, outcome=replace(strong, signals=()))
    with pytest.raises(evidence_command.QuestionError, match="no signal at all"):
        evidence_command._number(nothing, None)
