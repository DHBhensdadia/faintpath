import re
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from artificial_sky import FIELD, PIXEL, TIMES, VISIT, offer, place
from astropy.io import fits
from astropy.wcs import WCS
from conftest import DEC, RA
from test_overfull import camera
from test_painting import few_stars, without_middle
from test_watch import EveryImage, both
from test_watch_drawing import images

from faintpath.cli import main
from faintpath.detectors_drawing import SIDE, UNSEEN, Look, draw_detectors
from faintpath.overfull import HALF_FULL
from faintpath.stack import STEP
from faintpath.study import StarLists
from faintpath.target import Target

pytestmark = pytest.mark.usefixtures("artificial")

SKY = replace(few_stars(), light=3 * few_stars().light)
UNIT = PIXEL**2 * 23.504
HERE = ["detectors", str(RA), str(DEC), "--size", str(FIELD.size / 60), "--detectors", "12"]


@pytest.fixture
def archive(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Return a function that decides which images exist."""
    monkeypatch.setattr("faintpath.options.current", lambda _: EveryImage())
    return partial(offer, monkeypatch, SKY)


@pytest.fixture
def aim(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Return a function that decides what the target is: a star of the sky, with its motion."""

    def choose(star: int, motion_north: float = 0) -> None:
        zero = np.zeros(1)
        body = replace(
            SKY.stars()[star : star + 1],
            motion_east=zero,
            motion_north=zero + motion_north,
            epoch=zero + 2023.16,
        )
        target = Target("Test star", "star", "a test", body)
        monkeypatch.setattr("faintpath.options.find_target", lambda _: target)

    return choose


@pytest.mark.usefixtures("archive")
@pytest.mark.parametrize("bright", [True, False])
def test_the_light_of_a_close_neighbour_is_not_that_of_the_target(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], bright: bool
):
    north, west = 0.5, 0.9  # one pixel away
    light = SKY.light[0] * np.array([0.4, 1])[int(bright)]
    sky = replace(SKY, light=np.append(light, SKY.light[1:])).add(north, west, 0.7 * SKY.light[0])
    zero = np.zeros(1)
    body = replace(sky.stars()[:1], motion_east=zero, motion_north=zero, epoch=zero + 2023.16)
    target = Target("Test star", "star", "a test", body)
    monkeypatch.setattr("faintpath.options.find_target", lambda _: target)
    offer(monkeypatch, sky, both(sky.images()))

    main(["detectors", "Test star", "--size", "4.1", "--detectors", "12"])

    lights = re.findall(r"D\d .* ([\d,]+) ± (\d+) µJy", capsys.readouterr().out)
    assert len(lights) == 2
    for found, error in lights:
        away = float(found.replace(",", "")) - light * UNIT
        assert abs(away) < 0.05 * light * UNIT
        assert abs(away) < 3 * float(error)
        assert float(error) < 0.05 * SKY.light[0] * UNIT


@pytest.mark.parametrize(("away", "year"), [(8.0, "2000"), (2.0, None), (500.0, None)])
def test_a_star_that_has_left_the_position(
    archive,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    away: float,
    year: str | None,
):
    archive(both(SKY.images()))
    stars = SKY.stars()
    first, still = np.arange(len(stars)) == 0, np.zeros(len(stars))
    then = 2000 if year or away < 4 else 1900
    motion = np.where(first, 1000 * away / (2023.16 - then), 0)
    moving = replace(stars, motion_east=still, motion_north=motion, epoch=still + 2023.16)
    monkeypatch.setattr("faintpath.study.field_stars", lambda *_: (moving, "DR4"))

    main(["detectors", str(RA), str(DEC - away / 3600), *HERE[3:]])

    text = capsys.readouterr().out
    if year:
        assert f"Note: Gaia 0 was at this place in {year}. Now it is 8″ away." in text
    else:
        assert "was at this place" not in text


def test_detectors_that_look_on_other_days(archive, aim, capsys: pytest.CaptureFixture[str]):
    first, second = (
        [piece for piece in both(SKY.images()) if piece.exposure.detector == detector]
        for detector in (1, 2)
    )
    # The longest visit is the one 180 days later. The second detector sees nothing then.
    second = [piece for piece in second if piece.exposure.mjd < VISIT + 90]
    early = [
        replace(piece, exposure=replace(piece.exposure, mjd=piece.exposure.mjd - 100))
        for piece in second[:4]
    ]
    archive(sorted(first + early + second[4:], key=lambda piece: piece.exposure.mjd))
    aim(0)

    code = main(["detectors", "Test star", "--size", "4.1", "--detectors", "12"])

    text = capsys.readouterr()
    assert code == 0
    lights = re.findall(r"D(\d) .* ([\d,]+) ± \d+ µJy", text.out)
    assert [detector for detector, _ in lights] == ["1", "2"]
    for _, light in lights:
        assert float(light.replace(",", "")) == pytest.approx(SKY.light[0] * UNIT, rel=0.05)
    assert "30 images from 3 visits" in text.out
    assert "has not seen" not in text.out


def test_a_moving_target_is_on_the_list_of_stars_once():
    stars = SKY.stars()
    zero = np.zeros(1)
    # In 2016 it is where the listed star is, and ten years later 100″ north of it.
    motion = {"motion_east": zero, "motion_north": zero + 10000}
    moving = replace(stars[:1], **motion, epoch=zero + 2016)
    target = Target("Test star", "star", "a test", moving)
    then = 57388.5 + 365.25 * np.array([0, 10])  # 2016 and 2026
    lists = [StarLists(stars, stars[:0]).including(target, mjd) for mjd in then.tolist()]
    still = replace(target, body=stars[:1])

    assert [len(each.field) for each in lists] == [len(stars), len(stars) + 1]
    assert lists[1].field.motion_north[-1] == 10000
    assert len(StarLists(stars, stars[:0]).including(still, then[1]).field) == len(stars)


def test_a_place_in_two_detectors(archive, aim, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    archive(both(SKY.images()))
    aim(0)
    picture, file = tmp_path / "place.svg", tmp_path / "place.fits"
    size = ["--size", "4.1", "--detectors", "12"]

    code = main(["detectors", "Test star", *size, "--picture", str(picture), "--save", str(file)])

    text = capsys.readouterr().out
    assert code == 0
    rows = re.findall(
        r"D(\d) +\d\.\d\d to \d\.\d\d µm +(\d+) +(\d+) of 17 +(\d\d\.\d) mag \((\d+) µJy\) +"
        r"([\d,]+) ± (\d+) µJy",
        text,
    )
    assert [row[0] for row in rows] == ["1", "2"]
    for _, count, channels, _, depth, light, error in rows:
        assert int(count) == len(TIMES)
        assert 1 <= int(channels) <= 17
        true = SKY.light[0] * UNIT
        assert float(light.replace(",", "")) == pytest.approx(true, rel=0.04)
        assert 0 < float(error) < float(depth)
    assert "The light is the average of the images" in text
    assert "Note" not in text
    assert f"\n{2 * len(TIMES)} images from 2 visits\n" in text

    drawing = picture.read_text(encoding="utf-8")
    assert set(images(drawing)) == {"d1", "d2"}
    assert f"4.1′ of sky in {2 * len(TIMES)} images, all visits" in drawing
    with fits.open(file) as layers:
        assert [layer.name for layer in layers[1:]] == ["LIGHT1", "NOISE1", "LIGHT2", "NOISE2"]
        light, noise = layers["LIGHT1"], layers["NOISE1"]
        assert light.header["BUNIT"] == "MJy/sr"
        assert light.header["IMAGES"] == len(TIMES)
        x, y = WCS(light.header).all_world2pix(SKY.ra[0], SKY.dec[0], 0)
        near = light.data[round(float(y)) - 6 : round(float(y)) + 7][
            :, round(float(x)) - 6 : round(float(x)) + 7
        ]
        assert near[6, 6] == pytest.approx(np.nanmax(near), rel=0.05)
        assert 0 < np.nanmedian(noise.data) < 0.05 * near[6, 6]


@pytest.mark.usefixtures("archive")
def test_a_faint_star_that_moves_and_is_on_no_list(
    monkeypatch: pytest.MonkeyPatch, aim, capsys: pytest.CaptureFixture[str]
):
    # 3 arcseconds, half a pixel, between two visits that are half a year apart.
    motion = 3 / (TIMES[-1] - TIMES[0]) * 365.25
    aim(0, 1000 * motion)
    away = [(mjd - 60000) / 365.25 * motion / 3600 for mjd in TIMES]
    pieces = [
        replace(SKY, dec=SKY.dec + north * (np.arange(len(SKY.dec)) == 0)).image(k, mjd)
        for k, (mjd, north) in enumerate(zip(TIMES, away, strict=True))
    ]
    listed = replace(SKY, ra=SKY.ra[1:], dec=SKY.dec[1:], light=SKY.light[1:])
    offer(monkeypatch, listed, both(pieces))

    assert main(["detectors", "Test star", *HERE[3:]]) == 0

    found = re.findall(r"([\d,]+) ± (\d+) µJy\n", capsys.readouterr().out)
    assert len(found) == 2
    for light, _ in found:
        assert float(light.replace(",", "")) == pytest.approx(SKY.light[0] * UNIT, rel=0.04)


def test_places_without_a_star(archive, capsys: pytest.CaptureFixture[str]):
    archive(both(SKY.images()))
    ra, dec = place(-9, 12)  # nothing is there

    assert main(["detectors", str(ra), str(dec), *HERE[3:]]) == 0

    assert len(re.findall(r"not seen, -?\d+ ± \d+ µJy", capsys.readouterr().out)) == 2


def test_the_middle_of_a_very_bright_star(archive, aim, capsys: pytest.CaptureFixture[str]):
    archive(both(without_middle(SKY.images(), 1)))
    aim(0)

    assert main(["detectors", "Test star", *HERE[3:]]) == 0

    text = capsys.readouterr().out
    assert text.count("not measured") == 2
    assert "The light is" not in text
    assert re.search(r"Note: in detectors \d and \d, no pixel of Test star is good in enough", text)
    assert "The usual reason: " in text
    assert "faintpath spectrum can" not in text


def test_a_star_that_spills(archive, aim, capsys: pytest.CaptureFixture[str]):
    bright = replace(SKY, light=np.append(60 * HALF_FULL[1] / 0.23, SKY.light[1:]))
    archive(both([camera(piece) for piece in bright.images()]))
    aim(0)

    assert main(["detectors", "Test star", *HERE[3:]]) == 0

    text = capsys.readouterr().out
    assert (
        "The usual reason: it fills its own pixels. faintpath spectrum can use a part of them."
        in text
    )


def test_a_target_that_moves_is_shown_in_one_visit(
    archive, aim, capsys: pytest.CaptureFixture[str]
):
    archive(both(SKY.images()))
    aim(0, 400_000.0)  # 400 arcseconds in a year, 14 in the second visit

    assert main(["detectors", "Test star", *HERE[3:], "--visit", "2"]) == 0

    text = capsys.readouterr().out
    assert len(re.findall(r"D\d .* µm +14 ", text)) == 2
    assert "Visit 2 of 2: 2023-08-24 to 2023-09-06, 28 of 44 images" in text
    moved = re.search(r"Note: Test star moves by (\d+)″ in these images, so its picture is", text)
    assert moved
    assert float(moved[1]) == pytest.approx(400 * 13 / 365.25, abs=1)


def test_a_detector_with_too_few_images(archive, capsys: pytest.CaptureFixture[str]):
    first = SKY.images()
    second = [piece for piece in both(first) if piece.exposure.detector == 2]
    archive(sorted([*first, *second[:2]], key=lambda piece: piece.exposure.mjd))

    main(HERE)

    assert "Note: detector 2 has not seen this place in enough images." in capsys.readouterr().out


def test_no_images_at_all(archive, capsys: pytest.CaptureFixture[str]):
    archive([])

    assert main(HERE) == 0
    assert "Detector" not in capsys.readouterr().out


def look(detector: int, light: float, noise: float = 10.0) -> Look:
    """Return what a detector sees: a star in the north-east of the middle, and a hole."""
    rows, columns = (np.indices((80, 80)) - 40) * STEP
    away = np.hypot(rows - 12 * STEP, columns + 10 * STEP)  # columns grow to the west
    picture = light * np.exp(-0.5 * (away / 3.5) ** 2)
    picture[:6, :6] = np.nan
    return Look(detector, picture, noise, [1.0, 1.05, 9.9], f"words {detector}")


def test_the_same_light_has_the_same_shade_in_all_detectors():
    text = draw_detectors(
        "Test & star", "About it.", [look(1, 100), look(2, 100, 20), look(6, 5000)], None
    )

    shown = images(text)
    peak = {name: int(picture.max()) for name, picture in shown.items()}
    assert abs(peak["d1"] - peak["d2"]) <= 1
    assert peak["d6"] > peak["d1"] + 40
    row, column = np.unravel_index(np.argmax(shown["d1"]), shown["d1"].shape)
    assert row < 40  # north is up
    assert column < 40  # east is left
    assert shown["d1"][-1, 0] == UNSEEN


def test_the_target_is_never_brighter_than_white():
    place = (12 * STEP, -10 * STEP)
    looks = [look(1, 1e5), look(2, 100)]

    marked, plain = (images(draw_detectors("Star", "", looks, at)) for at in (place, None))

    assert np.count_nonzero(marked["d1"] == 255) <= 2
    assert np.count_nonzero(plain["d1"] == 255) > 5


def test_detectors_stand_as_in_the_telescope():
    text = draw_detectors("Star", "", [look(k, 100) for k in range(1, 7)], (0, 0))

    ElementTree.fromstring(text)  # noqa: S314
    windows = re.findall(r"words (\d)", text)
    assert windows == ["1", "2", "3", "4", "5", "6"]
    assert text.count(">3 images</text>") == 6
    rulers = re.findall(r"<path d='((?:M[\d.]+ [\d.]+v9)*)' stroke", text)
    # The first detector sees two of the three wavelengths. The rest are outside of its ruler.
    assert [line.count("v9") for line in rulers] == [2, 0, 0, 0, 0, 0]
    lower = draw_detectors("Star", "", [look(4, 100)], None)
    heights = [float(re.findall(r"viewBox='0 0 \d+ (\d+)'", part)[0]) for part in (text, lower)]
    assert heights[0] - heights[1] > SIDE  # one row less
