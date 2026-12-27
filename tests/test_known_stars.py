import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from conftest import DEC, RA, photo
from test_light import SHAPES
from test_shapes import NONE, table

from faintpath import cli, known_stars, options
from faintpath.archive import ArchiveError, ImageEntry
from faintpath.catalogues import BANDS
from faintpath.field import FieldImages, Piece
from faintpath.known_stars import compare
from faintpath.motion import Viewpoints
from faintpath.shapes import WINDOW, StarShapes
from faintpath.square import SquareField
from faintpath.stars import Stars

FIELD = SquareField(RA, DEC, 600)
LIGHT = np.array([90_000.0, 30_000, 12_000])
"""Brightness of the three stars in µJy, the same at all wavelengths."""
MAGNITUDE = np.array([11.0, 12, 13])


def three_stars() -> Stars:
    zero = np.zeros(3)
    ra, dec = RA + np.array([0.05, -0.05, 0.0]), DEC + np.array([0.02, -0.06, 0.07])
    epoch = np.full(3, 2016.0)
    moving = zero, zero, zero, zero, MAGNITUDE, MAGNITUDE, MAGNITUDE
    return Stars(np.array([7, 8, 9]) * 10**15, ra, dec, *moving, epoch)


def images(detectors: tuple[int, ...] = (1, 2, 3)) -> FieldImages:
    """Return 25 images for each detector with the three stars and no noise."""
    rng, pieces = np.random.default_rng(1), []
    for detector in detectors:
        for k in range(25):
            empty = photo(60300 + k, k, detector, turn=float(rng.uniform(0, 360)))
            true = np.zeros(empty.image.shape)
            ra, dec = three_stars().seen_from(Viewpoints.of([empty]))
            chosen, places = empty.inside(ra[:, 0], dec[:, 0])
            shares = SHAPES.shares(places + np.array([empty.row, empty.column]))
            unit = empty.pixel_areas().mean() * 23.504
            for star, (row, column), share in zip(
                chosen, np.rint(places).astype(int), shares, strict=True
            ):
                area = np.ix_(row + WINDOW, column + WINDOW)
                true[area] += LIGHT[star] / unit * share
            here = replace(empty, image=true.astype(np.float32), name=f"{detector}-{k}")
            pieces.append(Piece(here, np.zeros(true.shape, np.float32), 0.0))
    return FieldImages(FIELD, pieces)


@pytest.fixture(autouse=True)
def surroundings(monkeypatch: pytest.MonkeyPatch) -> dict[str, float]:
    """Put artificial wavelengths, shapes, stars and catalogues into the place of the real ones."""
    ranges = {1: (0.75, 1.12), 2: (1.05, 1.65), 3: (1.6, 2.45)}
    catalogue = {band.name: 1.0 for band in BANDS}

    def exact(exposure):
        low, high = ranges[exposure.detector]
        wave = low + (high - low) * int(exposure.name.split("-")[1]) / 24
        return np.full((*exposure.image.shape, 2), [wave, wave / 40], np.float32)

    def known(_ra, _dec, bands):
        found = {b.name: LIGHT / catalogue[b.name] for b in bands if b.name in catalogue}
        return found, {} if len(catalogue) == len(BANDS) else {"Gaia": "busy"}

    monkeypatch.setattr("faintpath.light.exact_wavelengths", exact)
    monkeypatch.setattr(StarShapes, "of", lambda _: SHAPES)
    monkeypatch.setattr(known_stars, "known_brightness", known)
    monkeypatch.setattr(known_stars, "field_stars", lambda _: (three_stars(), {"DR4"}))
    entries = [ImageEntry(60300.0, 1, "1-0")]
    monkeypatch.setattr(options, "find_images", lambda *_, **__: entries)
    monkeypatch.setattr(known_stars, "load_field", lambda *_: images())
    return catalogue


def test_differences_to_the_catalogues(surroundings: dict[str, float]):
    surroundings["H"] = 1.1  # this catalogue says that the stars are fainter

    compared, missing = compare(images(), three_stars())

    assert not missing
    assert [c.band.name for c in compared] == ["z", "y", "J", "H", "Ks"]  # W1 needs detector 4
    for c in compared:
        expected = 0.1 if c.band.name == "H" else 0.0
        np.testing.assert_allclose(c.difference, expected, atol=0.004)
        assert c.middle[0] == pytest.approx(expected, abs=0.004)
        assert c.middle[2] == 3


def test_wrong_star_shapes_are_noticed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(StarShapes, "of", lambda _: StarShapes(table(0.9, 1.0), NONE))

    compared, _ = compare(images((2,)), three_stars())

    assert not compared  # J needs detector 1 too
    compared, _ = compare(images((1, 2)), three_stars())
    assert min(c.middle[0] for c in compared) > 0.04


def test_command_prints_and_stores_the_comparison(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    target = tmp_path / "stars.csv"

    assert cli.main(["stars", str(RA), str(DEC), "--save", str(target)]) == 0

    text = capsys.readouterr().out
    assert "typical star" in text
    assert text.splitlines()[4].split()[:2] == ["7000000000000000", "11.00"]
    with target.open() as file:
        lines = list(csv.DictReader(file))
    assert len(lines) == 15
    assert float(lines[0]["measured_ujy"]) == pytest.approx(90_000, rel=0.01)
    assert (lines[0]["band"], lines[0]["catalogue"], lines[0]["gaia"]) == (
        *("z", "Gaia"),
        "7000000000000000",
    )


def test_command_tells_what_is_missing(
    surroundings: dict[str, float],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    del surroundings["z"], surroundings["y"]
    failed = replace(images(), failed={"an-image": "status 404"})
    monkeypatch.setattr(known_stars, "load_field", lambda *_: failed)

    assert cli.main(["stars", str(RA), str(DEC)]) == 1

    told = capsys.readouterr()
    assert "No comparison with Gaia: busy" in told.err
    assert "an-image: status 404" in told.err
    assert "2MASS" in told.out


def test_command_without_images_stars_or_archive(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(known_stars, "load_field", lambda *_: FieldImages(FIELD))
    assert cli.main(["stars", str(RA), str(DEC)]) == 0
    assert "No band of a catalogue" in capsys.readouterr().out

    monkeypatch.setattr(known_stars, "field_stars", lambda _: (three_stars()[:0], {"DR4"}))
    assert cli.main(["stars", str(RA), str(DEC)]) == 0
    assert "no isolated star" in capsys.readouterr().out

    monkeypatch.setattr(options, "find_images", lambda *_, **__: [])
    assert cli.main(["stars", str(RA), str(DEC)]) == 0
    assert "No image shows this place" in capsys.readouterr().out

    def broken(*_: object, **__: object) -> None:
        raise ArchiveError("the archive is closed")

    monkeypatch.setattr(options, "find_images", broken)
    assert cli.main(["stars", str(RA), str(DEC)]) == 1
    assert "the archive is closed" in capsys.readouterr().err
