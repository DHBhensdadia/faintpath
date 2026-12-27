import csv
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from artificial_sky import TIMES, moving, name_of, offer
from test_sky import COMMAND
from test_subtraction import SKY, path

from faintpath import outcome
from faintpath import search as module
from faintpath.archive import ArchiveError
from faintpath.chance import Chance
from faintpath.cli import main
from faintpath.engine import Candidate
from faintpath.square import SquareField
from faintpath.trial import Trial
from faintpath.worlds import Seen

pytestmark = pytest.mark.usefixtures("artificial")

MEASURE = ["search", *COMMAND[1:], "--visit", "1", "--distances", "80", "500"]
SEARCH = [*MEASURE, "--planets", "0"]


@pytest.fixture
def archive(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Return a function that decides which images exist. JPL knows two worlds."""

    def worlds(_: SquareField, mjd: float) -> list[Seen]:
        ra, dec = path(mjd)
        return [
            Seen("another world", ra + 0.02, dec, 23.9),
            Seen("the right one", ra, dec + 2 / 3600, None),
            Seen("a dark one", ra - 0.02, dec, None),
        ]

    monkeypatch.setattr(module, "far_worlds", worlds)
    monkeypatch.setattr(module, "PROCESSES", 1)
    return partial(offer, monkeypatch, SKY)


def test_a_world_is_found_and_named(archive, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    archive(moving(SKY.images(), path, 0.15))
    picture, file = tmp_path / "found.png", tmp_path / "found.csv"

    code = main([*SEARCH, "--picture", str(picture), "--save", str(file)])

    text = capsys.readouterr().out
    assert code == 0
    assert "orbits from 80 to 500 AU were tried at every place" in text
    (line,) = [line for line in text.splitlines() if re.match(r" 1 .* AU ", line)]
    assert line.endswith("the right one")
    assert "Known in this field, but not found: another world (V 23.9)" in text
    assert "Known in this field, but not found: a dark one\n" in text
    assert "below 1 in 1,000" in line
    assert " 1  Too strong for chance: below 1 in 1,000 searches." in text
    assert "in 1 of 20 searches" in text
    assert picture.read_bytes().startswith(b"\x89PNG")
    with file.open() as lines:
        first, *others = csv.DictReader(lines)
    assert first["known_as"] == "the right one"
    assert first["candidate"] == "yes"
    assert float(first["chance"]) == 0.001
    chances = [float(o["chance"]) for o in others]
    assert chances == sorted(chances)
    assert all(0.05 <= chance <= 1 for chance in chances)
    ra, dec = path(float(first["mjd_utc"]))
    assert float(first["ra_deg"]) == pytest.approx(ra, abs=3 / 3600)
    assert float(first["dec_deg"]) == pytest.approx(dec, abs=3 / 3600)
    assert all(float(o["signal"]) <= float(first["signal"]) for o in others)
    assert {o["candidate"] for o in others} <= {"no"}


def test_all_images_in_groups_find_what_a_part_of_them_misses(
    archive, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr("faintpath.study.MOST_IMAGES", (4, 90))
    archive(moving(SKY.images(), path, 0.09))

    main(SEARCH)
    told = capsys.readouterr()
    assert "4 of this visit and" in told.err
    assert "No candidate." in told.out

    main([*SEARCH, "--all-images"])
    told = capsys.readouterr()
    assert "studied in 2 groups" in told.err
    assert told.err.count("fixed sky explained") == 2
    assert "the right one" in told.out


def test_no_candidate_is_also_a_result(archive, capsys: pytest.CaptureFixture[str], tmp_path: Path):
    archive(SKY.images())
    file = tmp_path / "found.csv"

    assert main([*SEARCH, "--save", str(file), "--picture", str(tmp_path / "found.png")]) == 0

    text = capsys.readouterr().out
    assert "No candidate." in text
    assert re.search(r"chance alone reaches \d\.\d σ in 1 of 20 searches", text)
    assert "This place is unusual" not in text
    assert not (tmp_path / "found.png").exists()
    assert ",yes," not in file.read_text()


def test_every_search_ends_with_its_limits(
    archive, capsys: pytest.CaptureFixture[str], tmp_path: Path
):
    archive(SKY.images())
    file = tmp_path / "limits.csv"

    assert main([*MEASURE, "--planets", "20", "--limits", str(file)]) == 0

    told = capsys.readouterr()
    assert "No candidate." in told.out
    assert re.search(r"measured with \d+ synthetic planets", told.out)
    assert re.search(r"half of the planets with V \d\d\.\d\d ± 0\.\d\d", told.out)
    assert re.search(r"methane-ice .* AU", told.out)
    assert "the complete search ran again" in told.out
    assert "limits measured" in told.err
    assert file.read_text().startswith("kind,planet,share_found,distance_au,radius_earth")


def test_the_limits_as_a_drawing(archive, tmp_path: Path):
    archive(SKY.images())
    file = tmp_path / "limits.svg"

    assert main([*MEASURE, "--planets", "20", "--limits", str(file)]) == 0

    drawing = file.read_text()
    assert "What the search at 02:40:00.0 +05:00:00, 2023-02-21 to 2023-02-28" in drawing


@pytest.mark.parametrize(
    "wrong", [["--planets", "5"], ["--planets", "3000"], ["--planets", "x"], ["--limits", "a.png"]]
)
def test_impossible_wishes(wrong: list[str], capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit):
        main([*MEASURE, *wrong])
    assert wrong[0] in capsys.readouterr().err


def half_found(text: str) -> float:
    """Return the magnitude at which half of the planets are found."""
    found = re.search(r"half of the planets with V (\d\d\.\d\d)", text)
    assert found
    return float(found[1])


def test_limits_of_all_images_in_groups(
    archive, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    own_light, add = [], module.Trial.add

    def watched(trial: module.Trial, sky, images, light, weight) -> None:
        own_light.append(np.allclose(light, sky.for_search(images)[0], atol=1e-3))
        add(trial, sky, images, light, weight)

    archive(SKY.images())
    assert main([*MEASURE, "--planets", "20"]) == 0
    whole = half_found(capsys.readouterr().out)
    monkeypatch.setattr("faintpath.study.MOST_IMAGES", (4, 90))
    monkeypatch.setattr(module.Trial, "add", watched)

    assert main([*MEASURE, "--planets", "20", "--all-images"]) == 0

    told = capsys.readouterr()
    assert own_light == [True, True]
    assert told.err.count("synthetic planets added") == 2
    assert half_found(told.out) == pytest.approx(whole, abs=0.1)
    assert "What this search would have found" in told.out


def test_an_unusual_place_is_called_unusual(
    archive, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    archive(SKY.images())
    monkeypatch.setattr("faintpath.chance.Chance.unusual", lambda _: True)

    assert main(SEARCH) == 0

    assert "This place is unusual" in capsys.readouterr().out


def test_the_picture_shows_the_world_only_with_its_motion(
    archive, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    archive(moving(SKY.images(), path, 0.3))
    shown = []
    monkeypatch.setattr(module, "png", lambda rows, **_: shown.extend(rows) or b"PNG")

    main([*SEARCH, "--picture", str(tmp_path / "found.png")])

    with_motion, without = shown[0]
    middle = len(with_motion) // 2
    assert with_motion.shape == (41, 41)
    assert with_motion[middle, middle] == np.max(with_motion) == 1
    assert without[middle, middle] < 0.8


def test_names_are_not_necessary(
    archive, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    archive(moving(SKY.images(), path, 0.15), failed={name_of(TIMES[12]): "no answer"})

    def broken(*_: object) -> None:
        raise ArchiveError("JPL is silent")

    monkeypatch.setattr(module, "far_worlds", broken)

    assert main(SEARCH) == 1  # not all images could be loaded
    told = capsys.readouterr()
    assert "no names of known worlds: JPL is silent" in told.err
    assert "not known" in told.out


def test_impossible_questions(archive, capsys: pytest.CaptureFixture[str]):
    archive([])
    assert main(SEARCH) == 0
    assert "No image shows this place." in capsys.readouterr().out
    assert main([*MEASURE[:-2], "500", "80"]) == 2
    assert "must be smaller" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*MEASURE[:-2], "10", "80"])


def test_every_candidate_gets_a_plain_answer():
    def candidate(signal: float) -> Candidate:
        return Candidate(signal, 60000.0, 10.0, 20.0, 100.0)

    chance = Chance(5.2, 10, 0.04)
    strong = [candidate(9), candidate(chance.level(0.01))]

    text = outcome.answer(strong, chance)
    rows = outcome.table(strong, {}, chance).splitlines()

    assert "Too strong for chance: below 1 in 1,000 searches." in text
    assert (
        "This can be chance: 1 in 100 searches show such a signal although nothing moves." in text
    )
    assert "below 1 in 1,000" in rows[1]
    assert "1 in 100 " in rows[2]
    assert outcome.strongest([], chance) == ""
    assert "in 50 of 100 searches" in outcome.strongest([candidate(chance.level(0.5))], chance)


@pytest.mark.parametrize(
    ("ra", "dec", "place"),
    [
        (27.3775, -0.11833, "01:49:30.6 -00:07:06"),
        (187.70593, 12.39112, "12:30:49.4 +12:23:28"),
        (359.99999, -89.99999, "00:00:00.0 -90:00:00"),  # nothing like 23:59:60.0
        (14.99999, 5.9999, "01:00:00.0 +06:00:00"),
    ],
)
def test_places_in_hours_and_degrees(ra: float, dec: float, place: str):
    candidate = Candidate(9, 60000.0, ra, dec, 100.0)
    assert f" {place} " in outcome.table([candidate], {}, Chance(5.2, 10, 0.04))


def test_fields_without_room_for_a_search_are_refused(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit):
        main([*SEARCH, "--size", "3"])

    assert "3 is not between 4 and 15" in capsys.readouterr().err


def test_no_limits_are_stated_from_a_few_planets(
    archive, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(outcome, "ENOUGH", 21)
    archive(SKY.images())
    file = tmp_path / "limits.csv"

    assert main([*MEASURE, "--planets", "20", "--limits", str(file)]) == 0

    text = capsys.readouterr().out
    assert "Its limits are not known. Only " in text
    assert "What this search would have found" not in text
    assert not file.exists()


def test_planets_are_drawn_with_the_weights_of_the_search(archive, monkeypatch: pytest.MonkeyPatch):
    same = []

    class Watched(Trial):
        def __init__(self, field: Any, views: Any, weights: np.ndarray, *others: Any) -> None:
            super().__init__(field, views, weights, *others)
            self.weights = weights

        def add(self, sky: Any, exposures: Any, light: np.ndarray, weight: np.ndarray) -> None:
            same.append(np.allclose(self.weights, weight.sum(axis=(1, 2))))
            super().add(sky, exposures, light, weight)

    monkeypatch.setattr(module, "Trial", Watched)
    archive(SKY.images())

    assert main([*MEASURE, "--planets", "20"]) == 0
    assert same == [True]
