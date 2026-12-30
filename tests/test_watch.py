import re
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pytest
from artificial_sky import FIELD, PIXEL, TIMES, name_of, offer, place, planted
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from conftest import DEC, RA, VISIT
from test_comparing import calm
from test_overfull import camera
from test_painting import FIRST, LAST, UNIT, few_stars, without_middle
from test_watch_drawing import images

from faintpath import options, watch
from faintpath.archive import ImageEntry
from faintpath.cli import main
from faintpath.comparing import Change, Comparison, Look
from faintpath.deep import DeepImage
from faintpath.field import Piece
from faintpath.overfull import HALF_FULL
from faintpath.target import Target

pytestmark = pytest.mark.usefixtures("artificial")

SKY = replace(few_stars(), light=3 * few_stars().light)
WHERE = [str(RA), str(DEC)]
HERE = ["watch", *WHERE, "--size", str(FIELD.size / 60)]
BOTH = ["--detectors", "12"]
LATEST = [VISIT + 360 + k for k in range(8)]
"""Images of a third visit."""


def both(pieces: list[Piece]) -> list[Piece]:
    """Return the images, and the same from a second detector."""
    second = [
        replace(
            piece,
            exposure=replace(
                piece.exposure, detector=2, name=piece.exposure.name.replace("D1_", "D2_")
            ),
        )
        for piece in pieces
    ]
    return sorted(pieces + second, key=lambda piece: piece.exposure.mjd)


class EveryImage:
    """A list of all images, in which each image shows every place."""

    def follow(self, _: object, **limits: Any) -> list[ImageEntry]:
        return options.find_images(FIELD, **limits)

    find = follow

    def entries(self, found: list[ImageEntry]) -> list[ImageEntry]:
        return found


@pytest.fixture
def archive(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Return a function that decides which images exist."""
    monkeypatch.setattr("faintpath.options.current", lambda _: EveryImage())
    return partial(offer, monkeypatch, SKY)


@pytest.fixture
def aim(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Return a function that decides what the target is: a star of the sky, with its motion."""

    def choose(star: int, motion_north: float = 0) -> None:
        body = SKY.stars()[star : star + 1]
        still = np.zeros(1)
        body = replace(
            body, motion_east=still, motion_north=still + motion_north, epoch=still + 2023.16
        )
        target = Target("Test star", "star", "a test", body)
        monkeypatch.setattr("faintpath.options.find_target", lambda _: target)

    return choose


def test_a_calm_place_stays_calm(archive, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    archive(both(SKY.images()))
    movie, picture = tmp_path / "movie.svg", tmp_path / "picture.svg"

    code = main([*HERE, *BOTH, "--movie", str(movie), "--picture", str(picture)])

    text = capsys.readouterr().out
    assert code == 0
    assert re.search(r"1  2023-02-21 to 2023-02-28 +8   8\n", text)
    assert re.search(r"2  2023-08-24 to 2023-09-06 +14  14\n", text)
    assert "From visit 1 to visit 2:\n  nothing changed by more than 5 σ." in text
    assert re.search(r"D1  2\d\.\d mag with 22 images", text)
    assert "Note:" not in text
    ElementTree.parse(picture)  # noqa: S314
    shown = images(movie.read_text(encoding="utf-8"))
    earlier, later = (shown[f"d0r0v{visit}"].astype(int) for visit in (0, 1))
    star = np.unravel_index(np.argmax(earlier), earlier.shape)
    assert abs(earlier[star] - later[star]) <= 3  # the same light has the same shade
    assert np.abs(earlier - later).mean() < 12


def test_a_change_is_listed_marked_and_saved(
    archive, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    archive(both(planted(SKY.images(), 4, -5, 0.3)))
    picture, file = tmp_path / "picture.svg", tmp_path / "place.fits"

    assert main([*HERE, *BOTH, "--picture", str(picture), "--save", str(file)]) == 0

    row = next(line for line in capsys.readouterr().out.splitlines() if "unknown" in line)
    ra, dec = place(4, -5)
    number, seen_ra, seen_dec, what, *_ = row.split(maxsplit=3)
    assert number == "1"
    assert float(seen_dec) == pytest.approx(dec, abs=1.5 / 3600)
    assert float(seen_ra) == pytest.approx(ra, abs=1.5 / 3600)
    assert what.startswith("unknown, fainter")
    assert len(re.findall(r"-\d+ \(-\d+\.\d σ\)", row)) == 2
    assert ">1</text>" in picture.read_text(encoding="utf-8")

    with fits.open(file) as layers:
        first = layers[0].header
        assert (first["EARLIER"], first["LATER"]) == (1, 2)
        names = [(layer.name, layer.ver) for layer in layers[1:-2]]
        assert len(set(names)) == len(names) == 2 * 2 * 3 + 2 * 2 + 2 * 2
        light = {visit: layers["LIGHT", 10 * visit + 1] for visit in (1, 2)}
        change, noise = layers["CHANGE", 1], layers["CHANGE_NOISE", 1]
        np.testing.assert_allclose(change.data, light[2].data - light[1].data, atol=1e-5)
        assert light[1].header["BUNIT"] == "MJy/sr"
        assert layers["DEPTH", 2].header["BUNIT"] == "uJy"
        x, y = WCS(change.header).all_world2pix(ra, dec, 0)
        column, line = round(float(x)), round(float(y))
        assert change.data[line, column] / noise.data[line, column] < -8
        assert layers["IMAGES", 11].data[line, column] == pytest.approx(8, abs=1)
        table = Table(layers["CHANGES"].data)
        assert table["KIND"].tolist() == ["gone", "gone"]
        assert table["CONFIRMED"].all()
        assert sorted(table["DETECTOR"]) == [1, 2]
        assert (table["CHANGE"] < -0.4 * 0.3 * UNIT).all()
        for name, usual in (("LIGHT", light[1].data), ("NOISE", layers["NOISE", 11].data)):
            assert layers[name, 12].data.shape == usual.shape
        assert 0 < np.nanmax(layers["NOISE", 11].data) < 0.1 * np.nanmax(light[1].data)
        times = Table(layers["VISITS"].data)
        assert times["VISIT"].tolist() == [1, 2]
        np.testing.assert_allclose(times["TARGET_RA"], RA, atol=1e-6)
        assert times["FIRST"][0] == pytest.approx(TIMES[0])


def test_a_target_that_moves(
    archive, aim, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch
):
    speed = 9.0  # arcseconds in a year
    motion = np.where(np.arange(len(SKY.ra)) == 0, speed, 0)
    parts = []
    for times, days in ((TIMES[:8], 0), (TIMES[8:], 187.5), (LATEST, 364.5)):
        moved = replace(SKY, dec=SKY.dec + motion * days / 365.25 / 3600)
        parts += moved.images([*TIMES, *LATEST])[len(parts) : len(parts) + len(times)]
    archive(both(parts))
    aim(0, 1000 * speed)
    zero = np.zeros(len(SKY.ra))
    stars = replace(SKY.stars(), motion_east=zero, motion_north=1000 * motion, epoch=zero + 2023.16)
    monkeypatch.setattr("faintpath.study.field_stars", lambda *_: (stars, "DR4"))
    monkeypatch.setattr("faintpath.study.bright_stars", lambda *_: (stars, "DR4"))
    movie = tmp_path / "movie.svg"
    command = ["watch", "Test star", "--size", "4.1", *BOTH]

    assert main([*command, "--compare", "2", "1", "--movie", str(movie)]) == 0

    text = capsys.readouterr().out
    assert "From visit 1 to visit 2:" in text
    assert re.search(r"star, G nan, moved 4\.[5-7]″ \(the target is here\)", text)
    drawing = movie.read_text(encoding="utf-8")
    assert drawing.count("<polyline") == 2 * 2  # its path, for each detector, moving and still
    assert "Test star at 3 visits" in drawing

    assert main(command) == 0
    assert "From visit 1 to visit 3:" in capsys.readouterr().out


def test_the_middle_of_a_very_bright_star(archive, aim, capsys: pytest.CaptureFixture[str]):
    first = SKY.images()
    blind = both(without_middle(first, 1))
    # In detector 2, only the later visit is without it.
    archive(
        [p for p in blind if p.exposure.detector == 1 or p.exposure.mjd > TIMES[8] - 1]
        + [p for p in both(first) if p.exposure.detector == 2 and p.exposure.mjd < TIMES[8] - 1]
    )
    aim(0)

    assert main(["watch", "Test star", "--size", "4.1", *BOTH]) == 0

    told = capsys.readouterr().out
    assert "the middle of Test star is not seen by detector 1, detector 2 in visit 2: " in told
    assert "It is painted with its usual light there." in told


def test_a_star_that_spills(archive, aim, capsys: pytest.CaptureFixture[str]):
    bright = replace(SKY, light=np.append(60 * HALF_FULL[1] / 0.23, SKY.light[1:]))
    archive(both([camera(piece) for piece in bright.images()]))
    aim(0)

    assert main(["watch", "Test star", "--size", "4.1", *BOTH]) == 0

    told = capsys.readouterr().out
    assert "the middle of Test star is too bright for detector 1, detector 2. It is" in told
    assert "faintpath spectrum can measure stars that are not much too bright." in told


def test_a_detector_that_sees_the_place_on_other_days(archive, capsys: pytest.CaptureFixture[str]):
    first = SKY.images([*TIMES, *LATEST])
    second = [piece for piece in both(first) if piece.exposure.detector == 2]
    archive([*first[:8], *second[8:22], *first[22:]])

    assert main([*HERE, *BOTH, "--visit", "1"]) == 0

    text = capsys.readouterr().out
    assert "Note: detector 2 did not see this place in the chosen visit. With --detectors 2" in text
    assert "D2" not in text


def test_a_visit_in_pieces(archive, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    archive(both(SKY.images()))
    movie = tmp_path / "movie.svg"

    code = main([*HERE, *BOTH, "--visit", "1", "--every", "3", "--movie", str(movie)])

    text = capsys.readouterr().out
    assert code == 0
    rows = re.findall(r"Detector (\d)  (\S+ to \S+) +(\d) images", text)
    assert sum(int(count) for *_, count in rows) == 16
    assert len(rows) == 2 * 3  # 7 days in pieces of at most 3 days
    assert {detector for detector, *_ in rows} == {"1", "2"}
    drawing = movie.read_text(encoding="utf-8")
    assert "Detectors 1, 2 in turn" in drawing
    assert f"at {len(rows)} visits" in drawing


@pytest.mark.parametrize(
    ("more", "message"),
    [
        (["--compare", "1", "3"], "Compare two different visits out of 1, 2."),
        (["--compare", "2", "2"], "Compare two different visits out of 1, 2."),
        (["--every", "3", "--save", "x.fits"], "--every shows the pieces of one visit as a film."),
    ],
)
def test_questions_that_have_no_answer(
    archive, more: list[str], message: str, capsys: pytest.CaptureFixture[str]
):
    archive(SKY.images())

    assert main([*HERE, "--detectors", "1", *more]) == 2
    assert message in capsys.readouterr().err


def test_visits_and_detectors_with_too_few_images(archive, capsys: pytest.CaptureFixture[str]):
    first = SKY.images([*TIMES, *LATEST[:3]])
    second = [piece for piece in both(first) if piece.exposure.detector == 2]
    archive(sorted([*first, *second[:4], *second[8:]], key=lambda piece: piece.exposure.mjd))

    assert main([*HERE, *BOTH]) == 0

    text = capsys.readouterr().out
    assert "Not shown, because a detector has too few images: 3 (2024-02-20 to 2024-02-22)" in text
    assert "Without detector 2, which has too few images in most visits" in text


def test_a_place_with_a_single_good_visit(archive, capsys: pytest.CaptureFixture[str]):
    archive(SKY.images(TIMES[:3] + TIMES[8:]))

    assert main([*HERE, "--detectors", "1"]) == 1
    assert "There are not two visits with enough images to compare." in capsys.readouterr().err


def test_a_detector_that_cannot_be_compared(
    archive, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    archive(SKY.images())
    monkeypatch.setattr(watch, "why_not", lambda *_: "a good reason")
    picture = tmp_path / "picture.svg"

    assert main([*HERE, "--detectors", "1", "--picture", str(picture)]) == 0

    told = capsys.readouterr()
    assert "Detector 1 cannot be compared: a good reason." in told.err
    assert "From visit" not in told.out
    assert not picture.exists()


def test_no_images_at_all(archive, capsys: pytest.CaptureFixture[str]):
    archive([])

    assert main([*HERE, "--detectors", "1"]) == 0
    assert "Visit" not in capsys.readouterr().out


def entries(counts: dict[int, int]) -> list[ImageEntry]:
    """Return images of one detector, some for each visit."""
    return [
        ImageEntry(60000 + 180 * visit + 0.01 * k, 1, name_of(60000 + 180 * visit + k), None)
        for visit, count in counts.items()
        for k in range(count)
    ]


def test_all_images_are_used_if_there_are_not_too_many():
    listed = entries({0: 20, 1: 30})

    assert watch.evenly(listed, np.arange(20)) == list(range(50))


def test_a_place_with_thousands_of_images():
    listed = entries(dict.fromkeys(range(12), 150))
    chosen = np.arange(3 * 150, 4 * 150)

    used = np.array(watch.evenly(listed, chosen))

    per_visit = np.bincount(used // 150, minlength=12)
    assert np.count_nonzero(per_visit) == watch.MOST_VISITS
    assert per_visit[[0, 3, 11]].min() > 6  # the first, the chosen and the last one
    assert len(used) <= sum(watch.MOST_IMAGES)
    assert np.ptp(per_visit[per_visit > 0]) == 0
    assert (np.diff(used) > 0).all()


def watched(path: Callable[[float], tuple[float, float]], visits: int = 2) -> watch.Watched:
    """Return a place with a target. The function gives where it is, in pixels, at a time."""

    class Moving(Target):
        def places(self, mjd: Any) -> tuple[np.ndarray, np.ndarray]:
            ra, dec = np.array([place(*path(time)) for time in np.asarray(mjd).tolist()]).T
            return ra, dec

    target = Moving("Test world", "world", "a test", SKY.stars()[:1])
    found = options.Found(target, FIELD, [], [], np.arange(1), 1, visits, stays=False, limits={})
    times = (np.array(TIMES[:8]), np.array(TIMES[8:]), np.array(LATEST))
    images = (FIRST, LAST, LAST)
    shown = [watch.Visit(k + 1, times[k], (images[k],)) for k in range(visits)]
    return watch.Watched(found, FIELD, [calm().painter], shown, [], [])


def test_a_target_that_is_smeared_is_mentioned():
    fast = watched(lambda time: ((time - VISIT) / 2, 0))

    (note,) = fast.notes()

    # 7 days with half a pixel each. In the later visit it is outside.
    assert "Test world moves by 22″ within visit 1" in note
    assert "With --every 2" in note
    assert watched(lambda _: (0, 0)).notes() == []


@pytest.mark.parametrize(
    ("inside", "wanted"),
    [({1, 2, 3}, (1, 3)), ({1}, (1, 3)), ({3}, (1, 3)), ({2}, (1, 2)), (set(), (1, 3))],
)
def test_the_visits_with_the_target_are_compared(inside: set[int], wanted: tuple[int, int]):
    def path(time: float) -> tuple[float, float]:
        number = 1 + int(time > VISIT + 100) + int(time > VISIT + 300)
        return (0, 0) if number in inside else (50, 0)

    earlier, later = watched(path, 3).pair(None)

    assert (earlier.number, later.number) == wanted


def one(kind: str, *signals: float, **more: Any) -> Change:
    looks = tuple(Look(k + 1, 0, signal, 1) for k, signal in enumerate(signals))
    return Change(kind, 30, 30, looks, detectors=2, **more)


def test_the_words_for_changes():
    here, away = watched(lambda _: (0, 0)), watched(lambda _: (30 / PIXEL, 30 / PIXEL))
    pair = here.shown[0], here.shown[1]
    changes = [
        one("moved", 9, 8, distance=21.4),
        one("new", 9, 8),
        one("star", -9, -8, stars=(1,)),
        one("star", 9, 8, stars=(1, 2)),
        one("motion", stars=(3,), distance=4.61),
    ]

    words = [watch.describe(here, pair, change) for change in changes]

    assert words == [
        "unknown, moved 21″",
        "unknown, brighter",
        "star, G nan, fainter",
        "2 stars, G nan, brighter",
        "star, G nan, moved 4.6″",
    ]
    assert watch.describe(away, pair, changes[1]) == "unknown, brighter (the target is here)"
    # A slow target is close to both places. The nearer one counts.
    slow = watched(lambda time: (0, 0 if time < VISIT + 90 else 8 / PIXEL))
    for west, word in ((1.0, "was"), (6.0, "is")):
        text = watch.describe(slow, pair, replace(changes[1], north=0.0, west=west))
        assert text == f"unknown, brighter (the target {word} here)"


def report(changes: list[Change], steady: np.ndarray) -> str:
    here = watched(lambda _: (0, 0))
    comparison = calm()
    difference = replace(comparison.difference, steady=steady)
    comparisons: list[Comparison] = [replace(comparison, difference=difference)]
    return watch.report(here, (here.shown[0], here.shown[1]), comparisons, changes)


def test_what_only_one_detector_shows_is_counted():
    sure, alone = one("new", 9, 8), one("new", 9)

    text = report([sure, alone], np.zeros(0))
    assert "   1   " in text
    assert "  1 change is left out, because only one detector shows it." in text
    text = report([alone, alone], np.zeros(0))
    assert "  nothing changed by more than 5 σ." in text
    assert "  2 changes are left out" in text
    assert "bright stars" not in text


def test_the_report_says_how_steady_the_stars_are():
    steady = np.array([0.001, -0.004, 0.005, -0.006, 0.01, 0.012, -0.02, 0.03, 0.05])

    text = report([], steady)

    assert "Half of the 9 bright stars changed by less than 1.0 %, nine of ten by" in text
    assert "less than 3.4 %." in text


def test_a_depth_that_more_images_do_not_help():
    image = DeepImage.of(calm().painter)
    noise = float(np.nanmedian(image.noise))

    texts = [watch.depths([replace(image, crowd=share * noise)]) for share in (0.1, 2, 9)]

    assert "hardly" not in texts[0]
    assert "crowd" not in texts[0]
    assert "22 images, more than 6 hardly help" in texts[1]
    assert "22 images, more than 1 hardly help" in texts[2]
    assert "They show the same crowd again" in texts[2]


def test_a_change_without_a_measurement_is_saved():
    here = watched(lambda _: (0, 0))

    table = watch._change_table(here, [one("motion", stars=(3,), distance=4.6)])

    assert len(table) == 1
    assert (table["KIND"][0], table["GAIA"][0], table["DETECTOR"][0]) == ("motion", 3, 0)
    assert np.isnan(table["CHANGE"][0])
