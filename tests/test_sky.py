import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from artificial_sky import FIELD, PIXEL, TIMES, Sky, moving, place
from astropy.io import fits
from astropy.wcs import WCS
from conftest import DEC, RA

from faintpath import sky as module
from faintpath.archive import ArchiveError, ImageEntry
from faintpath.cli import main
from faintpath.field import FieldImages, Piece
from faintpath.square import SquareField

pytestmark = pytest.mark.usefixtures("artificial")

SKY = Sky.random(50, brightest=10)
COMMAND = ["sky", str(RA), str(DEC), "--size", str(FIELD.size / 60)]


@pytest.fixture
def archive(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[Piece]], None]:
    """Return a function that decides which images exist."""

    def make(pieces: list[Piece], failed: dict[str, str] | None = None) -> None:
        entries = [ImageEntry(p.exposure.mjd, 1, p.exposure.name) for p in pieces]

        def load(
            names: list[str], field: SquareField, report: Callable[[int], None]
        ) -> FieldImages:
            report(len(names))
            shown = [piece for piece in pieces if piece.exposure.name in names]
            assert [piece.exposure.name for piece in shown] == names
            return FieldImages(field, shown, failed or {})

        monkeypatch.setattr(module, "find", lambda _: (FIELD, entries))
        monkeypatch.setattr(module, "load_field", load)
        monkeypatch.setattr(module, "field_stars", lambda *_: (SKY.stars(), set()))

    return make


def test_stars_disappear(archive, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    archive(SKY.images())
    picture, file = tmp_path / "sky.png", tmp_path / "sky.fits"

    code = main([*COMMAND, "--visit", "1", "--picture", str(picture), "--save", str(file)])

    text = capsys.readouterr().out
    assert code == 0
    assert "Visit 1 of 2: 2023-02-21 to 2023-02-28, 8 of 22 images" in text
    row = text.splitlines()[2].split()
    assert row[:3] == ["1", "22", "48"]  # two stars are too far outside
    assert float(row[5]) == pytest.approx(1, abs=0.05)
    assert row[7] == "0.00"
    assert "A faint planet loses" in text
    assert picture.stat().st_size > 1000
    with fits.open(file) as layers:
        assert [layer.name for layer in layers[1:]] == ["BEFORE", "AFTER", "NOISE"]
        before, after, noise = (layer.data for layer in layers[1:])
        wcs = WCS(layers["BEFORE"].header)
        assert layers["BEFORE"].header["BUNIT"] == "uJy"
    assert np.nanmax(before / noise) > 200
    assert np.nanmax(np.abs(after / noise)) < 5
    # The brightest star inside the field is where the file says it is.
    north, west = (np.abs(offset) / PIXEL for offset in FIELD.offsets(SKY.ra, SKY.dec))
    inside = np.flatnonzero(np.maximum(north, west) < 18)
    row, column = np.unravel_index(np.nanargmax(before), before.shape)
    x, y = wcs.all_world2pix(SKY.ra[inside[0]], SKY.dec[inside[0]], 0)
    assert (x, y) == pytest.approx((column, row), abs=0.8)


def test_the_light_of_a_point_has_the_right_size():
    pieces = moving(Sky.empty().images(), lambda _: place(2, 3), 0.5)
    fixed = module.FixedSky.fit(
        FIELD, pieces, {p.exposure.name for p in pieces[:8]}, SKY.stars()[:0]
    )

    (picture,) = fixed.pictures()

    expected = 0.5 * PIXEL**2 * 23.504  # 1 MJy/sr is 23.504 µJy on a square arcsecond
    assert picture.before[22, 23] == pytest.approx(expected, rel=0.05)


def test_a_slow_planet_loses_some_light():
    pieces = SKY.images()
    searched = {p.exposure.name for p in pieces[:8]}
    fixed = module.FixedSky.fit(FIELD, pieces, searched, SKY.stars())

    kept = module.kept_light(fixed, FIELD, [p.exposure for p in pieces[:8]])

    assert len(kept) == module.PLANETS
    assert 0.6 < np.median(kept) < 1
    assert max(kept) < 1.05


def test_the_visit_with_the_most_images_is_chosen(archive, capsys: pytest.CaptureFixture[str]):
    archive(SKY.images(TIMES[:6] + TIMES[8:]))

    assert main(COMMAND) == 0
    assert "Visit 2 of 2" in capsys.readouterr().out


def test_only_as_many_images_as_fit_into_memory(
    archive, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    archive(SKY.images())
    monkeypatch.setattr(module, "MOST_IMAGES", (5, 10))

    assert main([*COMMAND, "--visit", "1"]) == 0

    told = capsys.readouterr()
    assert "8 of 22 images" in told.out
    assert "15 are used" in told.err
    assert told.out.splitlines()[2].split()[1] == "15"


def test_images_are_taken_evenly(monkeypatch: pytest.MonkeyPatch):
    entries = [ImageEntry(float(k), 1 + k % 2, str(k)) for k in range(40)]
    monkeypatch.setattr(module, "MOST_IMAGES", (3, 4))

    used = module.spread(entries, np.arange(10, 20))

    assert used == [0, 1, 10, 11, 14, 15, 18, 19, 20, 21, 28, 29, 38, 39]
    assert module.spread(entries[:6], np.arange(3)) == [0, 1, 2, 3, 4, 5]


def test_a_place_that_cannot_be_explained_is_named(
    archive, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    archive(SKY.images())
    monkeypatch.setattr(module, "beyond", lambda _: 12.3)

    assert main(COMMAND) == 0

    text = capsys.readouterr().out
    assert "Detector 1 does not work well here" in text
    assert "12.30 %" in text
    assert "loses" not in text


def test_problems_are_explained(archive, capsys: pytest.CaptureFixture[str], monkeypatch):
    archive([])
    assert main(COMMAND) == 0
    assert "No image shows this place." in capsys.readouterr().out

    archive(SKY.images(TIMES[:8]))
    assert main(COMMAND) == 1
    assert "only known after a second one" in capsys.readouterr().err

    archive(SKY.images(TIMES[6:]))
    assert main([*COMMAND, "--visit", "3"]) == 2
    assert "There are 2 visits." in capsys.readouterr().err

    archive(SKY.images(TIMES[6:10]))
    assert main([*COMMAND, "--visit", "1"]) == 1
    assert "too few images of other visits" in capsys.readouterr().err

    def broken(_: argparse.Namespace) -> None:
        raise ArchiveError("the server does not answer")

    monkeypatch.setattr(module, "find", broken)
    assert main(COMMAND) == 1
    assert "the server does not answer" in capsys.readouterr().err


def test_missing_images_and_detectors_are_named(archive, capsys: pytest.CaptureFixture[str]):
    archive(SKY.images(), failed={"test/lost.fits": "no answer"})

    assert main(COMMAND) == 1
    assert "not loaded: test/lost.fits: no answer" in capsys.readouterr().err


def test_large_fields_are_refused(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit):
        main(["sky", "10", "10", "--size", "20"])
    assert "20 is not between 1 and 15" in capsys.readouterr().err
