"""Stored results: the same recipe gives the same result, and any other recipe never does."""

import argparse
import csv
import io
import json
import re
import shutil
import zipfile
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from artificial_sky import FIELD, TIMES, moving, name_of, offer
from test_search import MEASURE, SEARCH
from test_sky import SKY
from test_subtraction import path

from faintpath import results, results_command
from faintpath import search as module
from faintpath.archive import ArchiveError, ImageEntry
from faintpath.chance import Chance
from faintpath.cli import main
from faintpath.engine import Candidate
from faintpath.field import Piece
from faintpath.image_index import Differences, code
from faintpath.limits import COLOURS, HALF, Limits
from faintpath.outcome import Compared, Names, Outcome, plain
from faintpath.results import Result
from faintpath.stars import Stars
from faintpath.study import StarLists
from faintpath.worlds import Seen

pytestmark = pytest.mark.usefixtures("artificial")


def with_versions(pieces: list[Piece], version: str = "first") -> list[Piece]:
    """Return images whose content has a name, as on NASA's server."""
    return [
        replace(piece, exposure=replace(piece.exposure, version=f'"{version} {k}"'))
        for k, piece in enumerate(pieces)
    ]


EMPTY = with_versions(SKY.images())
WITH_A_WORLD = with_versions(moving(SKY.images(), path, 0.15))


@pytest.fixture
def archive(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Return a function that decides which images exist. JPL knows one world."""

    def worlds(_: object, mjd: float) -> list[Seen]:
        ra, dec = path(mjd)
        return [Seen("the right one", ra, dec, None), Seen("another", ra + 0.02, dec, 23.9)]

    monkeypatch.setattr(module, "far_worlds", worlds)
    monkeypatch.setattr(module, "PROCESSES", 1)
    return partial(offer, monkeypatch, SKY)


@pytest.fixture
def forbidden(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Return a function after which nothing may be loaded, calculated or asked any more."""

    def never(*_: object, **__: object) -> None:
        raise AssertionError("this must not be needed")

    def forbid() -> None:
        for name in ("faintpath.search.studies", "faintpath.search.far_worlds"):
            monkeypatch.setattr(name, never)
        monkeypatch.setattr("faintpath.pieces.load_field", never)

    return forbid


def example(**other: Any) -> Outcome:
    """Return an outcome in which every special number appears."""
    needed = np.geomspace(1, 50, len(COLOURS) * 30).reshape(len(COLOURS), 30)
    needed[:, 3], needed[:, 7] = np.nan, np.inf
    rng = np.random.default_rng(1)
    values: dict[str, Any] = {
        "field": FIELD,
        "when": "2023-02-21 to 2023-02-28",
        "distances": (80.0, 500.0),
        "stays_from": 1 / 3,
        "orbits": 1234,
        "signals": (
            Candidate(9.1, 60000.1, 40.001, 5.002, 95.3, (90.1, np.inf), (0.1, -0.2), 12.3),
            Candidate(7.3, 60000.1, 39.999, 5.001, 120.0, (90.1, 150.5), (0.3, -0.1), 8.0),
            Candidate(4.2, 60000.1, 40.003, 4.999, 200.0),
        ),
        "chance": Chance(3.9, 4.5, 0.2, (4.4, 0.1 + 0.2, 5.0)),
        "limits": Limits(
            np.geomspace(80, 500, 30),
            rng.normal(size=(30, 2)),
            needed,
            (80.0, 500.0),
            np.array([True, False]),
            np.array([True, True]),
        ),
        "names": Names({0: "a world"}, (Seen("far", 40.1, 5.0, None),), "2026-12-27 10:00"),
    }
    return Outcome(**(values | other))


@pytest.mark.parametrize(("ra", "dec", "near"), [(274.058, -23.958, True), (266.4, -8.5, False)])
def test_near_the_centre_of_the_milky_way_the_chance_is_doubted(ra: float, dec: float, near: bool):
    """A known world needs no warning."""
    words = "closer than 20° to the centre"
    place = replace(FIELD, ra=ra, dec=dec)
    assert (words in example(field=place).text()) == near
    both = Names({0: "a world", 1: "another"}, asked="2026-12-27 10:00")
    assert words not in example(field=place, names=both).text()


def stored() -> list[Path]:
    return sorted(results.folder().glob("*"))


def test_the_same_search_is_shown_again_at_once(
    archive, forbidden, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    archive(WITH_A_WORLD)
    names = {"--picture": "found.png", "--save": "found.csv", "--limits": "limits.svg"}

    def search(folder: str) -> list[bytes]:
        (tmp_path / folder).mkdir()
        files = [tmp_path / folder / name for name in names.values()]
        wanted = [str(v) for pair in zip(names, files, strict=True) for v in pair]
        assert main([*MEASURE, "--planets", "20", *wanted]) == 0
        return [file.read_bytes() for file in files]

    first = search("first")
    text = capsys.readouterr()
    forbidden()

    second = search("second")

    again = capsys.readouterr()
    assert second == first
    assert again.out.replace("/second/", "/first/") == text.out
    assert "Nothing has changed since" in again.err
    assert "Nothing has changed since" not in text.err
    assert "the right one" in again.out
    (file,) = stored()
    assert f"Result {results.read(file).code}" in again.out


class Counted:
    """Stands for the calculation, and counts how often it was needed."""

    def __init__(self) -> None:
        self.codes: list[str] = []

    def __call__(self, order: Any, wish: Any) -> Result:
        recipe = module.recipe(order, wish)
        self.codes.append(recipe.code)
        outcome = example(field=order.field, when=order.when, distances=wish.distances)
        return Result(
            recipe,
            outcome,
            target=order.target,
            made=results.now(),
            shown=order.shown,
            limits=order.limits,
        )


@pytest.fixture
def counted(monkeypatch: pytest.MonkeyPatch) -> Counted:
    """Search quickly in an archive with many images of two detectors in two visits."""
    found = Counted()
    monkeypatch.setattr(module, "calculate", found)
    monkeypatch.setattr("faintpath.study.MOST_IMAGES", (3, 90))
    offer(monkeypatch, SKY, [])
    show(monkeypatch, IMAGES)
    return found


def entries(count: int = 10) -> list[ImageEntry]:
    """Return images of two detectors, from two visits."""
    times = [60000.0 + k for k in range(count)] + [60200.0 + k for k in range(count)]
    return [
        ImageEntry(mjd, detector, name_of(mjd).replace("_0D1", f"_{detector}D1"), 100 * k)
        for k, mjd in enumerate(times)
        for detector in (1, 2)
    ]


IMAGES = entries()


def show(monkeypatch: pytest.MonkeyPatch, images: list[ImageEntry]) -> None:
    """Decide which images are in the list."""

    def find(*_: object, detectors: Any, first: Any, last: Any, **__: object) -> list[ImageEntry]:
        days = first or 0, last or np.inf
        return [e for e in images if e.detector in detectors and days[0] <= e.mjd < days[1]]

    monkeypatch.setattr("faintpath.options.find_images", find)


PLACE = ["search", "40", "5", "--size", "5"]
OTHER_OPTIONS = {
    "target": ["search", "40", "5.0001", "--size", "5"],
    "size": ["search", "40", "5", "--size", "5.001"],
    "detectors": [*PLACE, "--detectors", "1"],
    "first": [*PLACE, "--from", "2023-02-27"],
    "last": [*PLACE, "--to", "2023-09-15"],
    "visit": [*PLACE, "--visit", "2"],
    "distances": [*PLACE, "--distances", "30", "501"],
    "planets": [*PLACE, "--planets", "51"],
    "all_images": [*PLACE, "--all-images"],
}
"""For each option that changes a result, the same search with another value."""
ONLY_FILES = {"help", "picture", "save", "limits"}


def test_every_option_of_the_search_is_part_of_the_recipe(
    counted: Counted, monkeypatch: pytest.MonkeyPatch
):
    parser = argparse.ArgumentParser()
    module.add_to(parser.add_subparsers())
    group = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    known = {action.dest for action in group.choices["search"]._actions}
    assert known - ONLY_FILES == set(OTHER_OPTIONS), "a new option needs a line in this test"
    monkeypatch.chdir(results.folder().parent)

    for repeated in range(2):  # the second time, all of them are stored
        for wanted in ([*PLACE], *OTHER_OPTIONS.values()):
            assert main(wanted) == 0
        assert len(set(counted.codes)) == len(counted.codes) == 1 + len(OTHER_OPTIONS), repeated

    # The names of files change nothing.
    assert main([*PLACE, "--save", "a.csv", "--picture", "a.png", "--limits", "a.svg"]) == 0
    assert len(counted.codes) == 1 + len(OTHER_OPTIONS)


def exchanged(images: list[ImageEntry]) -> list[ImageEntry]:
    return [replace(images[0], code=-5), *images[1:]]


@pytest.mark.parametrize(
    ("change", "told"),
    [
        (exchanged, "1 image is exchanged by NASA"),
        (lambda _: entries(11), "images are new"),
        (lambda images: images[1:], "images are not used any more"),
    ],
)
def test_other_images_give_another_result(
    change: Callable,
    told: str,
    counted: Counted,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    main([*PLACE, "--visit", "1"])
    show(monkeypatch, change(IMAGES))
    main([*PLACE, "--visit", "1"])

    assert len(set(counted.codes)) == 2
    error = capsys.readouterr().err
    assert f"Result {counted.codes[0]} from" in error
    assert told in error


@pytest.mark.parametrize("name", ["source", "numpy", "python"])
def test_other_software_gives_another_result(
    name: str,
    counted: Counted,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    main(PLACE)
    versions = module.Recipe.now("", {}, {}).software
    monkeypatch.setattr(
        "faintpath.measurement.software_versions", lambda: {**versions, name: "another"}
    )
    main(PLACE)

    assert len(set(counted.codes)) == 2
    told = "the code of faintpath" if name == "source" else f"{name} {versions[name]} is now"
    assert told in capsys.readouterr().err


@pytest.mark.parametrize(
    ("which", "release", "told"),
    [
        ("field_stars", "DR4", "the list of stars"),
        ("bright_stars", "DR4", "the list of bright stars"),
        ("bright_stars", "DR3", "the bright stars are from Gaia DR3 instead of DR4"),
    ],
)
def test_other_stars_give_another_result(
    which: str,
    release: str,
    told: str,
    counted: Counted,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    main(PLACE)
    stars = SKY.stars()
    moved = replace(stars, motion_east=np.full(len(stars), 1e-9))
    monkeypatch.setattr(f"faintpath.study.{which}", lambda *_: (moved, release))
    main(PLACE)

    assert len(set(counted.codes)) == 2
    assert told in capsys.readouterr().err


def test_without_the_list_of_images_nothing_is_reused(
    counted: Counted, monkeypatch: pytest.MonkeyPatch
):
    show(monkeypatch, [replace(entry, code=None) for entry in IMAGES])

    main(PLACE)
    main(PLACE)

    assert len(counted.codes) == 2


def test_other_places_are_not_mentioned(counted: Counted, capsys: pytest.CaptureFixture[str]):
    main(PLACE)
    main(["search", "40", "5.01", "--size", "5"])
    main([*PLACE, "--visit", "2"])

    assert len(counted.codes) == 3
    assert "is not shown" not in capsys.readouterr().err


def test_an_image_that_was_exchanged_after_the_list_was_made(
    archive, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """The result belongs to the image that was really loaded, not to the one in the list."""
    archive(EMPTY)
    newer = [
        replace(EMPTY[0], exposure=replace(EMPTY[0].exposure, version='"newer"')),
        *EMPTY[1:],
    ]
    listed = [ImageEntry(e.mjd, 1, e.name, code(e.version)) for e in (p.exposure for p in EMPTY)]
    archive(newer)
    show(monkeypatch, listed)

    main(SEARCH)
    main(SEARCH)
    assert "Nothing has changed" not in capsys.readouterr().err

    archive(newer)  # now the list knows it as well
    main(SEARCH)
    assert "Nothing has changed" in capsys.readouterr().err


def test_a_search_with_missing_images_is_not_the_complete_one(
    archive, capsys: pytest.CaptureFixture[str]
):
    lost = name_of(TIMES[12])
    archive(EMPTY, failed={lost: "no answer"})
    assert main(SEARCH) == 1
    (file,) = stored()
    assert results.read(file).missing == (lost,)
    assert f"Not loaded: {lost}" in results.read(file).report()

    archive(EMPTY)
    assert main(SEARCH) == 0
    assert "Nothing has changed" not in capsys.readouterr().err
    assert len(stored()) == 2

    # Later NASA withdraws this image. Now the first search was complete.
    archive([piece for piece in EMPTY if piece.exposure.name != lost])
    assert main(SEARCH) == 0
    assert "Nothing has changed" in capsys.readouterr().err


def test_all_digits_survive():
    outcome = example()

    text = json.dumps(outcome.numbers(), allow_nan=False)
    again = Outcome.of(json.loads(text))

    assert again.numbers() == outcome.numbers()
    assert Compared.of(outcome, again) == Compared(True, 0, 0, 0, 0)
    assert again.text() == outcome.text()
    assert again.table() == outcome.table()
    assert again.drawing() == outcome.drawing()
    assert outcome.limits
    assert again.limits
    np.testing.assert_array_equal(again.limits.needed, outcome.limits.needed)
    assert again.chance == outcome.chance
    assert again.signals[2] == outcome.signals[2]
    assert again.names == outcome.names


def test_a_result_can_be_read_without_faintpath(counted: Counted):  # noqa: ARG001
    main(PLACE)
    (file,) = stored()

    with zipfile.ZipFile(file) as opened:
        assert opened.testzip() is None
        content = {name: opened.read(name).decode() for name in opened.namelist()}

    assert set(content) == {
        "report.txt",
        "result.json",
        "signals.csv",
        "images.csv",
        "limits.csv",
        "limits.svg",
    }
    numbers = json.loads(content["result.json"], parse_constant=pytest.fail)
    assert numbers["recipe"]["settings"]["planets"] == module.PLANETS
    images = list(csv.DictReader(io.StringIO(content["images.csv"])))
    assert {image["used_for"] for image in images} == {"searched 1", "fixed sky"}
    assert images[0] == {"image": IMAGES[0].name, "used_for": "searched 1", "content": "00000000"}
    assert len(list(csv.DictReader(io.StringIO(content["signals.csv"])))) == 3
    assert "Result" not in content["report.txt"]
    assert "a world" in content["report.txt"]


def rewritten(file: Path, change: Callable[[dict[str, bytes]], None]) -> None:
    """Change what is inside of a stored result."""
    with zipfile.ZipFile(file) as opened:
        content = {name: opened.read(name) for name in opened.namelist()}
    change(content)
    with zipfile.ZipFile(file, "w") as opened:
        for name, data in content.items():
            opened.writestr(name, data)


def with_number(name: str, value: object) -> Callable[[dict[str, bytes]], None]:
    """Return a change of one number in a result."""

    def change(content: dict[str, bytes]) -> None:
        numbers = json.loads(content["result.json"])
        *path, last = name.split(".")
        part = numbers
        for step in path:
            part = part[step]
        part[last] = value
        content["result.json"] = json.dumps(numbers).encode()

    return change


def with_file(name: str, data: bytes) -> Callable[[Path], None]:
    """Return a damage: one file inside of a result has another content."""
    return lambda file: rewritten(file, lambda content: content.update({name: data}))


def without_numbers(file: Path) -> None:
    rewritten(file, lambda content: content.__delitem__("result.json"))


def cut(size: int) -> Callable[[Path], object]:
    return lambda file: file.write_bytes(file.read_bytes()[:size])


def wrong(name: str, value: object) -> Callable[[Path], None]:
    return lambda file: rewritten(file, with_number(name, value))


DAMAGES: dict[str, tuple[Callable[[Path], object], str]] = {
    "empty": (cut(0), "cannot be read"),
    "half": (cut(3000), "cannot be read"),
    "no numbers": (without_numbers, "has no result.json"),
    "a list": (with_file("result.json", b"[]"), "is not a result"),
    "no JSON": (with_file("result.json", b"{"), "is not a result"),
    "future": (wrong("format", 2), "another version"),
    "other settings": (wrong("recipe.settings.planets", 9), "is damaged"),
    "no signals": (wrong("outcome.signals", None), "is not a result"),
    "strange image": (wrong("recipe.inputs.x", "?"), "is damaged"),
    "changes the terminal": (wrong("target", "Eris\x1b[2J"), "is damaged"),
    "overwrites a line": (wrong("target", "Eris\rPluto"), "is damaged"),
    "changes the terminal directly": (with_file("result.json", b'{"a": "\x7f"}'), "is damaged"),
    "no text": (with_file("result.json", b'{"a": "\xff"}'), "is not a result"),
}


@pytest.mark.parametrize(("damage", "told"), DAMAGES.values(), ids=DAMAGES)
def test_a_damaged_file_is_never_shown(
    damage: Callable, told: str, counted: Counted, capsys: pytest.CaptureFixture[str]
):
    main(PLACE)
    (file,) = stored()
    sound = results.read(file).outcome.numbers()
    damage(file)
    with pytest.raises(results.ResultError, match=told):
        results.read(file)
    assert main(["results"]) == 0
    assert told in capsys.readouterr().err

    main(PLACE)

    assert len(counted.codes) == 2
    assert results.read(file).outcome.numbers() == sound


def test_a_file_that_would_fill_the_memory_is_refused(
    counted: Counted,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
):
    main(PLACE)
    monkeypatch.setattr(results, "LARGEST", 1000)

    with pytest.raises(results.ResultError, match="too large"):
        results.read(stored()[0])


def test_a_full_disk_does_not_lose_the_search(
    counted: Counted, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    def full(*_: object, **__: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("faintpath.results.zipfile.ZipFile.writestr", full)

    assert main(PLACE) == 0

    told = capsys.readouterr()
    assert "The result cannot be stored: [Errno 28] No space left on device" in told.err
    assert "a world" in told.out
    assert not stored()
    assert counted.codes


def test_a_folder_that_cannot_be_made_does_not_lose_the_search(
    counted: Counted,  # noqa: ARG001
    kept: Path,
    capsys: pytest.CaptureFixture[str],
):
    (kept / "results").write_text("a file with the name of the folder")

    assert main(PLACE) == 0

    assert "The result cannot be stored" in capsys.readouterr().err


def older(days: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%d %H:%M")


def test_jpl_is_asked_again_for_old_names(
    counted: Counted, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    asked = []

    def worlds(*_: object) -> list[Seen]:
        asked.append(1)
        if len(asked) == 1:
            raise ArchiveError("JPL is silent")
        return [Seen("a new name", 40.001, 5.002, None)]

    monkeypatch.setattr(module, "far_worlds", worlds)
    main(PLACE)
    (file,) = stored()
    for days, name in ((29, "a world"), (31, "a world"), (31, "a new name"), (0, "a new name")):
        if days:
            rewritten(file, with_number("outcome.names.asked", older(days)))
        capsys.readouterr()
        assert main(PLACE) == 0
        told = capsys.readouterr()
        assert name in told.out
        assert ("The names are from" in told.err) == (days == 31 and name == "a world")
    assert len(asked) == 2
    assert len(counted.codes) == 1
    assert results.read(file).outcome.names.known == {0: "a new name"}


def test_the_list_says_what_has_changed(
    counted: Counted, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    assert main(["results"]) == 0
    assert "There are no results yet" in capsys.readouterr().out
    listed = List()
    monkeypatch.setattr(results_command, "current", lambda _: listed)
    main(PLACE)
    capsys.readouterr()

    main(["results"])
    text = capsys.readouterr().out
    assert text.startswith(f"{counted.codes[0]}  02:40:00.0 +05:00:00  5′  2023-02-25")
    assert "2 candidates: a world, not known, limit V" in text
    assert "nothing has changed since" in text
    assert "1 result in" in text

    listed.exchanged, listed.shown = [IMAGES[0].name], 42
    monkeypatch.setattr(results_command, "software_versions", lambda: {"faintpath": "9"})
    main(["results"])
    text = capsys.readouterr().out
    assert "NASA has exchanged 1 of its images; 2 more images show this place now" in text
    assert "made by other software" in text

    monkeypatch.setattr(results_command, "current", lambda _: None)
    main(["results"])
    assert "nobody knows whether NASA has exchanged images" in capsys.readouterr().out


class List:
    """Stands for the list of all images."""

    def __init__(self) -> None:
        self.exchanged: list[str] = []
        self.shown = 40

    def differences(self, images: list[tuple[str, int]]) -> Any:
        assert images[0] == (IMAGES[0].name, 0)
        return Differences(self.exchanged, [], [])

    def find(self, _: object, **limits: object) -> Any:
        assert limits == {"detectors": [1, 2, 3], "first": None, "last": None}
        return argparse.Namespace(exposure=np.zeros(self.shown))


def test_a_result_is_shown_exactly_as_it_was(
    counted: Counted,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    main(PLACE)
    (file,) = stored()
    rewritten(file, lambda c: c.update({"report.txt": "old text \x1b[2J″\r\n".encode()}))
    rewritten(file, lambda c: c.update({"signals.csv": b"old table"}))
    monkeypatch.setattr("faintpath.measurement.software_versions", dict)
    capsys.readouterr()

    table = tmp_path / "table.csv"
    for name in (counted.codes[0], counted.codes[0][:4], str(file)):
        assert main(["results", "show", name, "--save", str(table)]) == 0
        # Nothing in a file from somebody else can change the terminal.
        assert capsys.readouterr().out.startswith("old text [2J″\n")
        assert table.read_bytes() == b"old table"


@pytest.mark.parametrize("name", ["abcdef", "missing.zip", "123", "../x"])
def test_unknown_results(name: str, counted: Counted, capsys: pytest.CaptureFixture[str]):
    main(PLACE)
    assert name not in counted.codes[0]

    for task in ("show", "repeat", "delete"):
        assert main(["results", task, name]) == 2
        assert f"There is no result {name}" in capsys.readouterr().err


def test_the_start_of_a_code_must_be_clear(capsys: pytest.CaptureFixture[str]):
    results.folder().mkdir()
    for name in ("abc111111111", "abc222222222"):
        (results.folder() / f"faintpath-{name}.zip").write_bytes(b"")

    assert main(["results", "delete", "abc"]) == 2

    assert "start with abc: abc111111111, abc222222222" in capsys.readouterr().err
    assert len(stored()) == 2


def test_only_the_named_results_are_deleted(
    counted: Counted, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    main(PLACE)
    main([*PLACE, "--planets", "100"])
    main([*PLACE, "--planets", "200"])
    mine = tmp_path / "mine.zip"
    mine.write_bytes(results.path_of(counted.codes[0]).read_bytes())

    assert main(["results", "delete", counted.codes[0], str(mine)]) == 2
    assert "Only stored results are deleted" in capsys.readouterr().err
    assert len(stored()) == 3
    assert mine.exists()

    assert main(["results", "delete", counted.codes[0], counted.codes[2], counted.codes[0]]) == 0
    assert stored() == [results.path_of(counted.codes[1])]


def test_a_search_can_be_repeated(
    archive, kept: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr("faintpath.study.MOST_IMAGES", (4, 90))
    archive(WITH_A_WORLD)
    assert main([*MEASURE, "--planets", "20", "--all-images"]) == 0
    (file,) = stored()
    before, data = results.read(file), file.read_bytes()
    capsys.readouterr()

    assert main(["results", "repeat", before.code]) == 0
    text = capsys.readouterr().out
    assert "Every number is the same in every digit." in text
    assert "Other than before" not in text
    assert file.read_bytes() == data

    # An image is not the same any more, and the light in it is another one.
    first = WITH_A_WORLD[0].exposure
    archive(
        [
            replace(
                WITH_A_WORLD[0], exposure=replace(first, image=first.image * 1.01, version='"new"')
            ),
            *WITH_A_WORLD[1:],
        ]
    )
    # As long as the old one is stored on this computer, nothing changes.
    assert main(["results", "repeat", before.code]) == 0
    assert "Every number is the same in every digit." in capsys.readouterr().out
    shutil.rmtree(kept / "pieces")

    main(["results", "repeat", before.code])
    text = capsys.readouterr().out
    assert "Other than before: 1 image is exchanged by NASA." in text
    assert "largest difference" in text
    assert len(stored()) == 2


def test_a_search_is_only_repeated_with_the_same_release_of_gaia(
    archive, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    asked = []

    def answer(release: str) -> Callable:
        def stars(*question: object) -> tuple[Stars, str]:
            asked.append(question[-1])
            return SKY.stars(), release

        return stars

    archive(EMPTY)
    monkeypatch.setattr("faintpath.study.bright_stars", answer("DR3"))
    main(SEARCH)
    (file,) = stored()
    assert results.read(file).releases == ("DR4", "DR3")

    assert main(["results", "repeat", str(file)]) == 0
    assert asked == ["DR4", "DR3"], "the release of the old result is wanted"

    monkeypatch.setattr("faintpath.study.bright_stars", answer("DR4"))
    capsys.readouterr()
    assert main(["results", "repeat", str(file)]) == 1
    said = capsys.readouterr()
    assert "same release of Gaia does not answer" in said.err
    assert "NOT THE SAME" not in said.out
    assert len(stored()) == 1


def test_images_that_are_gone_are_named(archive, kept: Path, capsys: pytest.CaptureFixture[str]):
    archive(EMPTY)
    main(SEARCH)
    (file,) = stored()
    shutil.rmtree(kept / "pieces")
    archive(EMPTY, failed={piece.exposure.name: "status 404" for piece in EMPTY})

    assert main(["results", "repeat", str(file)]) == 1

    assert "status 404" in capsys.readouterr().err


def test_how_far_two_results_differ(capsys: pytest.CaptureFixture[str]):
    recipe = module.Recipe(
        "search",
        SETTINGS,
        {"stars": "DR4 1", "bright stars": "DR4 2"},
        {"faintpath": "0.2", "python": "3.14"},
    )
    commit, file = "0123456789" * 4, Path("a file.zip")
    old = Result(recipe, example(), commit=commit)
    first, second, weak = old.outcome.signals
    assert old.outcome.candidates == [first, second]
    limits = old.outcome.limits
    assert limits

    def result(*signals: Candidate, **other: Any) -> Result:
        software = {"faintpath": "0.3", "python": "3.14"}
        outcome = replace(old.outcome, signals=signals or (first, second, weak), **other)
        return Result(replace(recipe, software=software), outcome)

    def with_light(factor: float) -> Result:
        return result(limits=replace(limits, needed=factor * limits.needed))

    moved = replace(first, signal=9.1000001, ra=40.001 + 1e-6)
    assert results_command.verdict(old, result(moved, second, weak), file) == 0
    text = capsys.readouterr().out
    assert "Other than before: faintpath 0.2 is now 0.3." in text
    assert "1e-07 σ, 0.0036″" in text
    assert "The result is the same: every difference is smaller" in text

    doubt = limits.magnitude(HALF)[1]
    for same in (
        result(first, second),  # noise that is a little too weak for the list now
        result(first, second, replace(weak, ra=40.05)),
        result(second, first, weak),  # in the other order
        with_light(10 ** (0.4 * 0.5 * doubt)),
    ):
        assert results_command.verdict(old, same, file) == 0
        assert "Every number is the same" not in capsys.readouterr().out

    for other in (
        result(replace(first, signal=9.4), second, weak),
        result(first, replace(second, dec=5.0014), weak),
        result(first, weak),
        result(first, second, replace(weak, signal=7.2)),
        result(limits=None),
        with_light(10 ** (0.4 * 1.5 * doubt)),
        result(chance=Chance(4.1, 4.5, 0.2)),
    ):
        assert results_command.verdict(old, other, file) == 1
        text = capsys.readouterr().out
        assert "THE RESULT IS NOT THE SAME." in text
        assert f"faintpath@{commit} faintpath results repeat 'a file.zip'" in text
    results_command.verdict(old, result(limits=None), file)
    assert re.search(r"half of the planets found +V [0-9.]+ +- +-\n", capsys.readouterr().out)
    assert results_command.verdict(old, replace(old, outcome=other.outcome), file) == 1
    assert "uvx" not in capsys.readouterr().out, "the software is the same already"

    for state in ("", "main; rm -rf ~"):
        assert results_command.verdict(replace(old, commit=state), other, file) == 1
        text = capsys.readouterr().out
        assert "never published" in text
        assert "uvx" not in text


SETTINGS = {"ra": 40.0, "dec": 5.0, "size": 246.0, "distances": [80.0, 500.0], "planets": 50}


def test_two_searches_at_the_same_time_leave_one_complete_file():
    recipe = module.Recipe("search", SETTINGS, {"stars": "DR4 1", "bright stars": "DR4 2"}, {})
    with pytest.MonkeyPatch.context() as patch:
        # The other program stores the same result while this one is still writing.
        write = zipfile.ZipFile.writestr

        def twice(file: zipfile.ZipFile, name: str, content: bytes) -> None:
            patch.setattr("faintpath.results.zipfile.ZipFile.writestr", write)
            results.keep(Result(recipe, example(), made="second"), pytest.fail)
            write(file, name, content)

        patch.setattr("faintpath.results.zipfile.ZipFile.writestr", twice)
        results.keep(Result(recipe, example(), made="first"), pytest.fail)

    (file,) = stored()
    assert results.read(file).made == "first"


def test_the_code_of_the_stars_depends_on_every_value():
    stars = SKY.stars()
    usual = StarLists(stars, stars[:3]).codes
    others = [
        StarLists(stars[:3], stars).codes,
        StarLists(replace(stars, ra=stars.ra + 1e-12), stars[:3]).codes,
        StarLists(stars, stars[:4]).codes,
        StarLists(stars, stars[:3], ("DR4", "DR3")).codes,
    ]
    assert len({usual, *others}) == 5
    assert StarLists(SKY.stars(), SKY.stars()[:3]).codes == usual


def test_where_results_are_kept(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.undo()
    monkeypatch.delenv("FAINTPATH_DATA", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert results.folder() == tmp_path / ".local/share/faintpath/results"
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    assert results.folder() == tmp_path / "data/faintpath/results"
    monkeypatch.setenv("FAINTPATH_DATA", str(tmp_path / "own"))
    assert results.folder() == tmp_path / "own/results"


def test_numbers_that_json_does_not_know():
    values = {"a": np.array([1.5, np.nan, -np.inf]), 2: (np.float32(0.5), True, None, "text")}

    assert plain(values) == {"a": [1.5, None, "-inf"], "2": [0.5, True, None, "text"]}


def test_the_published_result_can_still_be_read(capsys: pytest.CaptureFixture[str]):
    file = Path(__file__).parent.parent / "benchmarks" / "results" / "eris.zip"

    result = results.read(file)

    assert result.outcome.candidates[0].signal > 15
    assert "Eris" in result.outcome.summary()
    assert re.fullmatch("[0-9a-f]{40}", result.commit), "anybody can install the same software"
    assert main(["results", "show", str(file)]) == 0
    assert "136199 Eris" in capsys.readouterr().out
