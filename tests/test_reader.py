import io
from collections.abc import Callable

import numpy as np
import pytest
from astropy.io import fits
from conftest import IMAGE, PLACE, SIDE, Archive

from faintpath import reader
from faintpath.archive import ArchiveError, find_images
from faintpath.exposure import Exposure
from faintpath.flags import Flag
from faintpath.reader import field_area, read_piece
from faintpath.square import SquareField

FIELD = SquareField(150.01, 2.02, 300)


@pytest.fixture
def filled(archive: Archive, stored: bytes) -> Archive:
    archive.put(IMAGE, stored)
    return archive


def assert_identical(piece: Exposure, stored: bytes) -> None:
    height, width = piece.image.shape
    area = np.s_[piece.row : piece.row + height, piece.column : piece.column + width]
    with fits.open(io.BytesIO(stored)) as file:
        np.testing.assert_array_equal(piece.image, file["IMAGE"].data[area])
        np.testing.assert_array_equal(piece.flags, file["FLAGS"].data[area])
        np.testing.assert_array_equal(piece.variance, file["VARIANCE"].data[area])
        np.testing.assert_array_equal(piece.wavelengths, file["WCS-WAVE"].data["VALUES"][0])


def changed(stored: bytes, change: Callable[[fits.HDUList], None]) -> bytes:
    """Return the file after a change of its layers."""
    result = io.BytesIO()
    with fits.open(io.BytesIO(stored), disable_image_compression=True) as file:
        change(file)
        file.writeto(result)
    return result.getvalue()


def test_piece_is_identical_to_the_complete_file(filled: Archive, stored: bytes):
    piece = read_piece(IMAGE, FIELD, extra_rows=5, extra_columns=12)

    assert piece is not None
    assert piece.image.shape == (61, 75)
    assert_identical(piece, stored)
    row, column = piece.pixel(np.array([FIELD.ra]), np.array([FIELD.dec]))[0]
    with fits.open(io.BytesIO(stored)) as file:
        table = file["EPSF"].data
        away = np.hypot(
            table["XCENTER"] - column - piece.column, table["YCENTER"] - row - piece.row
        )
        shape = table["EPSF"][away.argmin()]
    np.testing.assert_allclose(piece.star_shape, shape / shape.sum())
    assert (piece.detector, piece.mjd, piece.pixel_area) == (2, 60900.5, 37.9)
    assert filled.sent < len(stored) / 2
    assert piece.version


def test_tables_are_read_only_once(filled: Archive):
    first = read_piece(IMAGE, FIELD)
    before = len(filled.requests)
    second = read_piece(IMAGE, FIELD)

    assert first is not None
    assert second is not None
    np.testing.assert_array_equal(first.wavelengths, second.wavelengths)
    np.testing.assert_array_equal(first.star_shape, second.star_shape)
    assert len(filled.requests) - before < before


def test_field_beyond_the_edge_is_only_read_on_request(filled: Archive, stored: bytes):
    edge = SquareField(PLACE[0] + 0.15, PLACE[1], 300)
    assert read_piece(IMAGE, edge) is None

    piece = read_piece(IMAGE, edge, partly=True)

    assert piece is not None
    assert piece.column == 0
    assert_identical(piece, stored)
    assert read_piece(IMAGE, SquareField(152, 2, 300), partly=True) is None
    assert filled.requests[-1].startswith("/cloud/")


def test_the_field_is_found_inside_a_larger_piece(filled: Archive):  # noqa: ARG001
    wide = read_piece(IMAGE, FIELD, extra_rows=7, extra_columns=30)
    narrow = read_piece(IMAGE, FIELD)

    assert wide is not None
    assert narrow is not None
    part = wide.part(*field_area(wide, FIELD))
    np.testing.assert_array_equal(part.image, narrow.image)
    assert (part.row, part.column) == (narrow.row, narrow.column)


def test_missing_file_is_reported(archive: Archive):
    with pytest.raises(ArchiveError, match=rf"404 for .*/cloud/{IMAGE}; .*404 for .*/nasa/{IMAGE}"):
        read_piece(IMAGE, FIELD)
    assert len(archive.requests) == 2


def test_the_server_of_nasa_is_used_if_the_cloud_copy_fails(filled: Archive, stored: bytes):
    filled.fault = lambda path, _: "503" if path.startswith("/cloud/") else ""

    piece = read_piece(IMAGE, FIELD)

    assert piece is not None
    assert_identical(piece, stored)


def damage_flags(file: fits.HDUList) -> None:
    table = file["FLAGS"].data["COMPRESSED_DATA"]
    for row in range(SIDE):
        table[row][:] = np.random.default_rng(row).integers(0, 255, len(table[row]))


def rename_flag(file: fits.HDUList) -> None:
    file["FLAGS"].header["MSKN0019"] = "GOOD"


def forget_flags(file: fits.HDUList) -> None:
    for flag in Flag:
        file["FLAGS"].header.remove(f"MSKN{flag.bit_length() - 1:04d}", ignore_missing=True)


def header(layer: str, key: str, value: object) -> Callable[[fits.HDUList], None]:
    return lambda file: file[layer].header.set(key, value)


DAMAGE: dict[str, Callable[[fits.HDUList], None]] = {
    "another second layer": header("FLAGS", "EXTNAME", "MASK"),
    "packed flags": damage_flags,
    "a flag with a new meaning": rename_flag,
    "flags without meaning": forget_flags,
    "another unit of the brightness": header("IMAGE", "BUNIT", "Jy"),
    "no time": lambda file: file["IMAGE"].header.remove("MJD-AVG"),
    "another first layer": header("IMAGE", "EXTNAME", "PICTURE"),
    "another unit of the noise": header("VARIANCE", "BUNIT", "MJy / sr"),
    "no star shapes": header("EPSF", "EXTNAME", "PSF"),
    "empty star shapes": lambda file: file["EPSF"].data["EPSF"].fill(np.nan),
    "star shapes in another order": lambda file: file["EPSF"].data["XCENTER"].fill(0),
    "flags packed in another way": header("FLAGS", "ZTILE2", 7),
}


@pytest.mark.parametrize("change", DAMAGE.values(), ids=DAMAGE)
def test_a_damaged_or_unknown_file_gives_an_error_and_no_pixels(
    archive: Archive, stored: bytes, change: Callable[[fits.HDUList], None]
):
    damaged = changed(stored, change)
    archive.put(IMAGE, damaged)

    with pytest.raises(ArchiveError):
        read_piece(IMAGE, FIELD)

    archive.files[f"/nasa/{IMAGE}"] = stored
    piece = read_piece(IMAGE, FIELD)
    assert piece is not None
    assert_identical(piece, stored)


@pytest.mark.filterwarnings("ignore")
def test_a_position_that_is_not_a_number_is_an_error_and_not_only_a_warning(
    archive: Archive, stored: bytes
):
    # The library would take 0 instead, and the image would seem to show another place.
    archive.put(IMAGE, changed(stored, header("IMAGE", "CRVAL2", "north")))

    with pytest.raises(ArchiveError, match="sky map"):
        read_piece(IMAGE, FIELD)


@pytest.mark.parametrize("share", [0, 0.001, 0.1, 0.3, 0.5, 0.7, 0.9])
def test_a_file_that_ends_too_early_is_an_error(archive: Archive, stored: bytes, share: float):
    archive.put(IMAGE, stored[: int(share * len(stored))])

    with pytest.raises(ArchiveError):
        read_piece(IMAGE, FIELD)


def test_a_file_without_end_of_header_is_an_error(archive: Archive):
    archive.put(IMAGE, b"SIMPLE  =".ljust(80) + b" " * 3_000_000)

    with pytest.raises(ArchiveError, match="not a FITS file"):
        read_piece(IMAGE, FIELD)


def test_numbers_in_an_unknown_format_are_an_error(archive: Archive, stored: bytes):
    archive.put(IMAGE, changed(stored, lambda f: f["VARIANCE"].header.set("BSCALE", 2.0)))
    archive.put(
        IMAGE,
        archive.files[f"/cloud/{IMAGE}"].replace(
            b"BITPIX  =                  -32", b"BITPIX  =                   32"
        ),
    )

    with pytest.raises(ArchiveError, match="unknown way"):
        read_piece(IMAGE, FIELD)


def test_random_failures_never_give_wrong_pixels(filled: Archive, stored: bytes):
    """Every request fails with a chance, in every possible way, and files are exchanged."""
    dice = np.random.default_rng(5)
    faults = ["drop", "half", "500", "503", "404", "complete", "other part", "exchanged"]
    faults += ["silently exchanged"]
    good = bad = 0
    for _ in range(80):
        chance = dice.uniform(0, 0.6)
        filled.fault = lambda *_, c=chance: str(dice.choice(faults)) if dice.random() < c else ""
        reader._tables.clear()
        try:
            piece = read_piece(IMAGE, FIELD)
        except ArchiveError:
            bad += 1
        else:
            assert piece is not None
            assert_identical(piece, stored)
            good += 1
    assert good > 10
    assert bad > 10


def test_every_flag_of_the_file_is_known(stored: bytes):
    with fits.open(io.BytesIO(stored)) as file:
        assert {v for k, v in file["FLAGS"].header.items() if k.startswith("MSKN")} == {
            flag.name for flag in Flag
        }


@pytest.mark.network
def test_real_image_can_be_read():
    field = SquareField(150.1, 2.2, 120)
    pieces = ((image, read_piece(image.name, field)) for image in find_images(field))

    image, piece = next((image, piece) for image, piece in pieces if piece)

    assert piece.detector == image.detector
    assert piece.mjd == pytest.approx(image.mjd, abs=0.01)
    assert np.isfinite(piece.image).mean() > 0.9
    assert piece.star_shape.sum() == pytest.approx(1)
