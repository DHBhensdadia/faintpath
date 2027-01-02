"""The test of the evidence: cases whose truth is known, and the count of all mistakes."""

import csv
import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from artificial_sky import offer
from conftest import DEC, RA, VISIT
from test_evidence import evidence, look
from test_inquiry import TRUE, hidden, known, searched
from test_subtraction import SKY, WORLD, path

from faintpath import results
from faintpath.archive import ArchiveError
from faintpath.bench import evidence_cases, evidence_command
from faintpath.bench.evidence_cases import CHANCE, KNOWN, PLANTED, Body, Case, _own, cases
from faintpath.bench.evidence_report import page, table
from faintpath.bench.planets import draw
from faintpath.chance import Chance
from faintpath.cli import main
from faintpath.engine import Candidate
from faintpath.evidence import Evidence
from faintpath.exposure import Exposure
from faintpath.image_index import EXPOSURE, STRANGE, ImageList
from faintpath.inquiry import NAMES, NIGHTS, GoneError
from faintpath.light import TO_MICROJANSKY
from faintpath.motion import Orbits, Viewpoints, dynamical_time
from faintpath.outcome import Names
from faintpath.results import Result
from faintpath.study import NoStudyError

__all__ = ["searched"]

pytestmark = pytest.mark.usefixtures("artificial")

LISTED = ImageList("", (), np.zeros(0, EXPOSURE), np.zeros(0, STRANGE))


@pytest.fixture
def stored(
    searched: Result, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[dict[str, Any]]]:
    """Return a file with a search, and a list of all questions for evidence about it."""
    known(monkeypatch)
    asked: list[dict[str, Any]] = []

    def answer(result: Result, number: int, *_: object, **more: Any) -> Evidence:
        assert not result.outcome.names.known
        asked.append({"result": result, "number": number, **more})
        return evidence(look(1e-4), number=number, candidate=result.outcome.signals[number - 1])

    monkeypatch.setattr(evidence_cases, "inquire", answer)
    weak = Candidate(5.5, 59999.44, 40.02, 5.01, 120, (90, 200), (0.3, 0.1), 50.0)
    hopeless = replace(weak, signal=3.0)
    signals = (*searched.outcome.signals[:1], weak, hopeless)
    chance = Chance(3.9, 4.5, 0.2, (4.4, 4.5, 5.0))
    outcome = replace(searched.outcome, signals=signals, chance=chance, names=Names({}))
    file = tmp_path / "a-search.zip"
    results.write(file, replace(searched, outcome=outcome).files())
    return file, asked


def test_the_truth_about_each_signal_is_known(stored):
    file, asked = stored
    found = list(cases(file, 1, LISTED, print))

    assert [(case.kind, case.name) for case in found] == [(KNOWN, TRUE), (CHANCE, "")]
    assert [one["number"] for one in asked] == [1, 2]
    assert all(one["hidden"] == {NAMES} and one["every"] for one in asked)
    assert found[0].key == "a-search-known-1"


def test_a_planted_body_is_in_the_images_of_all_visits(stored, monkeypatch: pytest.MonkeyPatch):
    file, asked = stored
    offer(monkeypatch, SKY, SKY.images())

    *_, last = cases(file, 2, LISTED, print)

    assert last.kind == PLANTED
    assert last.planted
    assert 80 <= last.planted["distance"] <= 500
    question = asked[-1]
    assert question["hidden"] == {NAMES, NIGHTS}
    planted = question["result"].outcome.signals[question["number"] - 1]
    assert planted.signal > searched_level(question["result"])
    body = question["change"].__self__
    assert body.light == last.planted["light"]
    here = question["remains"].exposures
    ra, dec = body.orbit.seen_from(Viewpoints.of(here))
    away = np.hypot(ra[0] - planted.ra, dec[0] - planted.dec) * 3600
    assert away.min() < 15

    outcome = question["result"].outcome
    assert _own(outcome, body) == question["number"] - 1
    others = tuple(replace(one, dec=one.dec + 0.01) for one in outcome.signals)
    assert _own(replace(outcome, signals=others), body) is None


def test_a_signal_that_is_gone_is_no_case(
    stored, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    before = evidence_cases.inquire

    def answer(result: Result, number: int, listed: ImageList, *_: object, **__: Any) -> Evidence:
        if number == 1:
            raise GoneError
        return before(result, number, listed, print)

    monkeypatch.setattr(evidence_cases, "inquire", answer)
    assert [case.kind for case in cases(stored[0], 1, LISTED, print)] == [CHANCE]
    assert "does not find signal 1 any more" in capsys.readouterr().out


def test_planted_bodies_are_measured_in_real_noise(stored, monkeypatch: pytest.MonkeyPatch):
    """In a crowd the stated noise is too high, and bodies would be planted too bright."""
    offer(monkeypatch, SKY, SKY.images())
    lights = []
    for noise in (1.0, 1.25):
        monkeypatch.setattr(
            evidence_cases, "searched_again", lambda *_, noise=noise: SimpleNamespace(noise=noise)
        )
        *_, last = cases(stored[0], 2, LISTED, print)
        assert last.planted
        lights.append((last.planted["light"], last.planted["distance"]))
    assert lights[0][1] == lights[1][1]  # the same body
    assert lights[1][0] == pytest.approx(1.25 * lights[0][0])


def searched_level(result: Result) -> float:
    """Return the signal from which on something is a candidate."""
    return result.outcome.chance.level() - 1e-6


def light_of(body: Body, images: list[Exposure]) -> float:
    """Return the average light of a planted body in images without noise, in µJy."""
    sums = []
    for before, after in zip(images, body.put_into(images), strict=True):
        unit = before.pixel_areas().mean() * TO_MICROJANSKY
        sums.append(float((after.image - before.image).sum()) * unit)
    return float(np.mean(sums))


def test_a_body_has_its_light_and_changes_in_other_visits():
    images = [piece.exposure for piece in SKY.images(noise=0)]
    now, later = images[:8], images[8:]
    orbit = Orbits(float(dynamical_time(VISIT)), WORLD.position, WORLD.velocity)
    body = Body(orbit, 200.0, VISIT, 3)

    first = light_of(body, now)
    # The Sun is 0.30 magnitudes brighter between 0.75 and 1.1 µm than in V.
    assert first == pytest.approx(200 * 10**0.12, rel=0.05)
    ra, dec = orbit.seen_from(Viewpoints.of(now))
    for k, image in enumerate(now):
        assert ra[0, k] == pytest.approx(path(image.mjd)[0], abs=3 / 3600)
        assert dec[0, k] == pytest.approx(path(image.mjd)[1], abs=3 / 3600)

    there = draw("near-circular", 1, 4, ra=RA, dec=DEC, size=60, mjd=VISIT + 187, together=1)
    orbit = Orbits(float(dynamical_time(VISIT + 187)), there.position, there.velocity)
    factors = [light_of(replace(body, orbit=orbit, seed=seed), later) / first for seed in range(12)]
    assert 0.05 < np.std(factors) < 0.3
    assert 0.8 < np.mean(factors) < 1.2


def test_without_names_known_bodies_would_count_as_chance(stored, monkeypatch):
    monkeypatch.setattr(evidence_cases, "recognise", lambda *_: Names({}))
    with pytest.raises(ArchiveError, match="would count as chance"):
        list(cases(stored[0], 1, LISTED, print))


def test_without_every_answer_the_search_is_tested_again_later(stored, monkeypatch):
    monkeypatch.setattr(evidence_cases, "inquire", lambda *_, **__: evidence(complete=False))
    with pytest.raises(ArchiveError, match="an archive did not answer"):
        list(cases(stored[0], 1, LISTED, print))


def test_a_search_without_any_case_loads_nothing(searched, monkeypatch, tmp_path):
    empty = replace(hidden(searched).outcome, signals=())
    file = tmp_path / "empty.zip"
    results.write(file, replace(searched, outcome=empty).files())
    monkeypatch.setattr(evidence_cases, "studies", None)
    assert list(cases(file, 1, LISTED, print)) == []


def every() -> list[Case]:
    """Return one right, one undecided and one wrong case of each kind."""
    ztf = replace(look(1e4, 8), name="ZTF, another telescope")
    answers = {
        KNOWN: [evidence(ztf, look(1e4, 8)), evidence(ztf), evidence(look(1e-4))],
        CHANCE: [
            evidence(look(1e-4)),
            evidence(look(1e-3)),
            evidence(),
            evidence(look(1e4, 8), look(1e4, 8)),
        ],
        PLANTED: [evidence(look(1e-4, 1.0))],
    }
    return [
        Case(kind, f"search-{k}", "Eris" if kind == KNOWN else "", one)
        for kind, found in answers.items()
        for k, one in enumerate(found)
    ]


def test_all_mistakes_are_counted_and_named():
    text = page(every())
    assert "| Known bodies, without their names | everything | 3 | 1 | 1 | 1 | 33.3 % |" in text
    assert "| Known bodies, without their names | only ZTF | 2 | 0 | 2 | 0 | 0.0 % |" in text
    assert "| Signals that chance explains | everything | 3 | 1 | 0 | 2 | 33.3 % |" in text
    assert "1 of 8 cases have no other image at all" in text
    assert "Mistakes: 3" in text
    assert "- Eris (search-2, 7.5 σ): SPHEREx, March 2026 2.0 of 8.0 σ" in text


def test_every_number_is_in_the_table():
    rows = list(csv.DictReader(io.StringIO(table(every()))))
    assert len(rows) == 10
    assert {row["truth"] for row in rows} == {KNOWN, CHANCE, PLANTED}
    assert rows[0]["images"] == "SPHEREx, March 2026"
    assert [row["images"] for row in rows if row["answer"] == "undecided"] == [
        "SPHEREx, March 2026",
        "",
    ]


def test_the_command_continues_where_it_has_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    searches, answers = tmp_path / "searches", tmp_path / "answers"
    searches.mkdir()
    for name in "abcd":
        (searches / f"{name}.zip").touch()
    done, broken = [], {"c"}

    def answer(path: Path, number: int, *_: object) -> list[Case]:
        if path.stem in broken:
            raise NoStudyError(1)
        done.append((path.stem, number))
        return [Case(KNOWN, path.stem, "Eris", evidence(look(1e4, 8), look(1e4, 8)))]

    monkeypatch.setattr(evidence_command, "cases", answer)
    monkeypatch.setattr(evidence_command, "current", lambda _: LISTED)
    run = ["bench", "evidence", "run", str(searches), str(answers)]

    assert main([*run, "--part", "1/2"]) == 1
    assert done == [("a", 0)]
    broken.clear()
    assert main([*run, "--part", "1/2"]) == 0
    assert done == [("a", 0), ("c", 2)]
    assert main(run) == 0
    assert sorted(done) == [("a", 0), ("b", 1), ("c", 2), ("d", 3)]

    assert main(["bench", "evidence", "show", str(answers), "--out", str(tmp_path / "out")]) == 0
    assert "| 4 | 4 | 0 | 0 | 0.0 % |" in capsys.readouterr().out
    assert (tmp_path / "out" / "evidence.csv").exists()
    stored = json.loads((answers / "a-known-2.json").read_text())
    assert Case.of(stored).numbers() == stored


def test_nothing_to_show_and_no_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    assert main(["bench", "evidence", "show", str(tmp_path)]) == 1
    assert "There are no answers" in capsys.readouterr().err
    monkeypatch.setattr(evidence_command, "current", lambda _: None)
    assert main(["bench", "evidence", "run", str(tmp_path), str(tmp_path)]) == 1

    def silent(_: object) -> None:
        raise ArchiveError("no list today")

    monkeypatch.setattr(evidence_command, "current", silent)
    assert main(["bench", "evidence", "run", str(tmp_path), str(tmp_path)]) == 1
    assert "no list today" in capsys.readouterr().err
