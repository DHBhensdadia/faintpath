import csv
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from artificial_sky import moving, offer
from test_sky import COMMAND
from test_subtraction import SKY, path

from faintpath import search as module
from faintpath.archive import ArchiveError
from faintpath.cli import main
from faintpath.square import SquareField
from faintpath.worlds import Seen

pytestmark = pytest.mark.usefixtures("artificial")

SEARCH = ["search", *COMMAND[1:], "--visit", "1", "--distances", "80", "500"]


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
    (line,) = [line for line in text.splitlines() if line.startswith(" 1 ")]
    assert line.endswith("the right one")
    assert " AU" in line
    assert "Known in this field, but not found: another world (V 23.9)" in text
    assert "Known in this field, but not found: a dark one\n" in text
    assert "in 1 of 21 cases" in text
    assert picture.read_bytes().startswith(b"\x89PNG")
    with file.open() as lines:
        first, *others = csv.DictReader(lines)
    assert first["known_as"] == "the right one"
    assert first["candidate"] == "yes"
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
    assert "searches with mixed-up times reached" in text
    assert not (tmp_path / "found.png").exists()
    assert ",yes," not in file.read_text()


def test_the_picture_shows_the_world_only_with_its_motion(
    archive, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    archive(moving(SKY.images(), path, 0.3))
    shown = []
    monkeypatch.setattr(module, "write_png", lambda _, rows, **_more: shown.extend(rows))

    main([*SEARCH, "--picture", str(tmp_path / "found.png")])

    with_motion, without = shown[0]
    middle = len(with_motion) // 2
    assert with_motion.shape == (41, 41)
    assert with_motion[middle, middle] == np.max(with_motion) == 1
    assert without[middle, middle] < 0.8


def test_names_are_not_necessary(
    archive, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    archive(moving(SKY.images(), path, 0.15), failed={"test/lost.fits": "no answer"})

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
    assert main([*SEARCH[:-2], "500", "80"]) == 2
    assert "must be smaller" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*SEARCH[:-2], "10", "80"])
