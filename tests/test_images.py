from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from conftest import IMAGE, PLACE, Archive, complete_image, fingerprint_of

from faintpath import cli, images, options
from faintpath.archive import ArchiveError, ImageEntry
from faintpath.field import load_field
from faintpath.flags import HARMLESS
from faintpath.images import visits_table
from faintpath.square import SquareField

FIELD = SquareField(*PLACE, 600)
OTHER = IMAGE.replace("0001", "0002")
MISSING = IMAGE.replace("0001", "0003")


@pytest.fixture
def filled(archive: Archive, stored: bytes) -> Archive:
    archive.put(IMAGE, stored)
    archive.put(OTHER, complete_image(2))
    return archive


@pytest.mark.usefixtures("filled")
def test_one_bad_image_does_not_stop_the_others():
    steps = []
    result = load_field([IMAGE, MISSING, OTHER], FIELD, steps.append)

    assert [p.exposure.name for p in result.pieces] == [IMAGE, OTHER]
    assert list(result.failed) == [MISSING]
    assert "404" in result.failed[MISSING]
    assert steps == [1, 2, 3]


@pytest.mark.usefixtures("filled")
def test_the_glow_is_gone_and_untrusted_pixels_have_no_value():
    (piece,) = load_field([IMAGE], FIELD).pieces

    good = np.isfinite(piece.clean)
    np.testing.assert_array_equal(good, piece.exposure.usable())
    bad_flag = (piece.exposure.flags & ~int(HARMLESS)) != 0
    assert not good[bad_flag].any()
    assert abs(np.median(piece.clean[good])) < 0.001
    assert piece.clean[good].std() == pytest.approx(0.01, rel=0.05)
    assert piece.unevenness < 0.2


@pytest.mark.usefixtures("filled")
def test_images_that_show_nothing_useful_are_listed():
    beside = SquareField(PLACE[0] + 5, PLACE[1], 600)

    result = load_field([IMAGE], beside)

    assert not result.pieces
    assert "does not show" in result.unusable[IMAGE]


@pytest.mark.parametrize("flag", ["1", "2", "missing"])
def test_images_with_bad_positions_are_left_out(archive: Archive, stored: bytes, flag: str):
    card = b"FINAST  =                    0"
    assert stored.count(card) == 1
    changed = b"FINASTX =                    0" if flag == "missing" else card[:-1] + flag.encode()
    archive.put(IMAGE, stored.replace(card, changed))

    result = load_field([IMAGE], FIELD)

    assert not result.pieces
    assert "could not measure the positions" in result.unusable[IMAGE]


@pytest.mark.usefixtures("filled")
def test_images_with_a_bent_sky_map_are_left_out(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("faintpath.field.bend", lambda e: 1.5 if e.name == OTHER else 0.3)

    result = load_field([IMAGE, OTHER], FIELD)

    assert [p.exposure.name for p in result.pieces] == [IMAGE]
    assert "could not measure the positions" in result.unusable[OTHER]


def test_visits_are_separated_by_long_gaps():
    days = [60000, 60001, 60180, 60181.5]
    entries = [ImageEntry(d, 1 + k % 2, "") for k, d in enumerate(days)]

    lines = visits_table(entries).splitlines()

    assert lines[1].split() == ["2023-02-25", "to", "2023-02-26", "1", "1", "0", "0", "0", "0"]
    assert lines[2].split() == ["2023-08-24", "to", "2023-08-25", "1", "1", "0", "0", "0", "0"]
    assert lines[3] == "4 images"
    assert visits_table([]) == "No image shows this place."


@pytest.fixture
def found(monkeypatch: pytest.MonkeyPatch) -> list[ImageEntry]:
    entries = [ImageEntry(60900.5, 2, IMAGE), ImageEntry(60901.5, 2, OTHER)]
    monkeypatch.setattr(options, "find_images", lambda *_, **__: entries)
    return entries


@pytest.mark.usefixtures("filled", "found")
def test_command_stores_the_field_with_its_place_in_the_sky(
    tmp_path: Path, stored: bytes, capsys: pytest.CaptureFixture[str]
):
    target = tmp_path / "field.fits"

    assert cli.main(["images", "150", "2", "--save", str(target)]) == 0

    assert "2 pieces" in capsys.readouterr().out
    (piece, _) = load_field([IMAGE, OTHER], FIELD).pieces
    with fits.open(target) as file:
        assert [layer.name for layer in file][:5] == ["PRIMARY", "LIST", "IMAGE", "NOISE", "FLAGS"]
        assert file["LIST"].data["NAME"].tolist() == [IMAGE, OTHER]
        assert file["LIST"].data["VERSION"][0] == fingerprint_of(stored)
        assert file[0].header["DATE"].startswith("20")
        assert file["LIST"].data["WAVELENGTH"][0] == pytest.approx(1.31, abs=0.02)
        np.testing.assert_array_equal(file["IMAGE", 1].data, piece.clean)
        np.testing.assert_array_equal(file["FLAGS", 1].data, piece.exposure.flags)
        np.testing.assert_allclose(file["NOISE", 1].data ** 2, piece.exposure.variance, rtol=1e-5)
        place = WCS(file["IMAGE", 1].header).all_world2pix(150.01, 2.02, 0)
    row, column = piece.exposure.pixel(np.array([150.01]), np.array([2.02]))[0]
    assert (float(place[1]), float(place[0])) == pytest.approx((row, column), abs=1e-6)


@pytest.mark.usefixtures("filled", "found")
def test_command_stores_exact_wavelengths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    target = tmp_path / "field.fits"
    monkeypatch.setattr(images, "exact_wavelengths", lambda e: np.ones((*e.image.shape, 2)))

    assert cli.main(["images", "150", "2", "--wavelengths", "--save", str(target)]) == 0

    with fits.open(target) as file:
        assert file["WAVELENGTH", 2].header["BUNIT"] == "um"
        assert file["BANDWIDTH", 2].data.shape == file["IMAGE", 2].data.shape


def test_command_reports_what_failed(
    filled: Archive,
    found: list[ImageEntry],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    call = ["images", "150", "2", "--save", str(tmp_path / "field.fits")]
    filled.fault = lambda path, _: "404" if OTHER in path else ""
    assert cli.main(call) == 1
    assert f"not loaded: {OTHER}" in capsys.readouterr().err

    assert cli.main([*call, "--wavelengths"]) == 1  # there is no calibration in this archive
    assert "404" in capsys.readouterr().err

    monkeypatch.setattr(images, "MOST_IMAGES", len(found) - 1)
    assert cli.main(call) == 2
    assert "too many" in capsys.readouterr().err

    def broken(*_: object, **__: object) -> None:
        raise ArchiveError("out of order")

    monkeypatch.setattr(options, "find_images", broken)
    assert cli.main(call) == 1
    assert "out of order" in capsys.readouterr().err


def test_command_asks_for_what_the_user_wants(monkeypatch: pytest.MonkeyPatch):
    asked = {}

    def find(field: SquareField, **limits: object) -> list[ImageEntry]:
        del limits["say"]
        asked.update(limits, field=field)
        return []

    monkeypatch.setattr(options, "find_images", find)

    cli.main(
        [
            "images",
            "10",
            "-5",
            "--size",
            "30",
            "--detectors",
            "31",
            "--from",
            "2026-01-01",
            "--to",
            "2026-01-31",
        ]
    )

    assert asked == {
        "field": SquareField(10, -5, 1800),
        "detectors": (1, 3),
        "first": 61041,
        "last": 61072,  # the end of the last day
    }


@pytest.mark.parametrize("wrong", ["400 2", "10 -91", "10 -91d 5m", "-07d14m 10"])
def test_command_refuses_impossible_places(wrong: str, capsys: pytest.CaptureFixture[str]):
    assert cli.main(["images", *wrong.split()]) == 2
    assert capsys.readouterr().err.strip()


@pytest.mark.parametrize("wrong", ["10 2 --size 90", "10 2 --detectors 7", "10 2 --from soon"])
def test_command_refuses_impossible_questions(wrong: str, capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit):
        cli.main(["images", *wrong.split()])
    assert "error" in capsys.readouterr().err
