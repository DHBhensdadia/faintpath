import io
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from conftest import IMAGE, SIDE, Archive, wavelength_table

from faintpath.archive import ArchiveError
from faintpath.calibration import (
    CALIBRATION,
    STAR_SHAPES,
    exact_wavelengths,
    star_shape_table,
)
from faintpath.exposure import Exposure
from faintpath.reader import read_piece
from faintpath.square import SquareField

NAME = f"dr1/spectral_wcs/{CALIBRATION}/2/spectral_wcs_D2_spx_{CALIBRATION}.fits"
SHAPES = f"dr1/epsf/{STAR_SHAPES[2]}/2/epsf_D2_spx_{STAR_SHAPES[2]}.fits"
WAVES = np.random.default_rng(3).random((2, SIDE, SIDE)).astype(np.float32)


@pytest.fixture
def piece(
    archive: Archive, stored: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Exposure:
    monkeypatch.setenv("FAINTPATH_DATA", str(tmp_path))
    archive.put(IMAGE, stored)
    piece = read_piece(IMAGE, SquareField(150.01, 2.02, 300))
    assert piece is not None
    return piece


def calibration(table: fits.BinTableHDU) -> bytes:
    file = io.BytesIO()
    layers = [fits.ImageHDU(w, name=n) for w, n in zip(WAVES, ("CWAVE", "CBAND"), strict=True)]
    fits.HDUList([fits.PrimaryHDU(), *layers, table]).writeto(file)
    return file.getvalue()


def test_exact_wavelengths_belong_to_the_same_pixels(archive: Archive, piece: Exposure):
    archive.put(NAME, calibration(wavelength_table()))

    waves = exact_wavelengths(piece)

    height, width = piece.image.shape
    area = np.s_[:, piece.row : piece.row + height, piece.column : piece.column + width]
    np.testing.assert_array_equal(np.moveaxis(waves, -1, 0), WAVES[area])
    before = len(archive.requests)
    exact_wavelengths(piece)
    assert len(archive.requests) == before


def test_a_calibration_that_does_not_belong_to_the_image_is_refused(
    archive: Archive, piece: Exposure
):
    other = wavelength_table()
    other.data["VALUES"][0, 1, 1, 0] += 0.001
    archive.put(NAME, calibration(other))

    with pytest.raises(ArchiveError, match="another calibration"):
        exact_wavelengths(piece)


def star_shapes(stored: bytes) -> fits.BinTableHDU:
    """Return the table of star shapes that belongs to the artificial image."""
    with fits.open(io.BytesIO(stored)) as file:
        return file["EPSF"].copy()


def as_file(table: fits.BinTableHDU) -> bytes:
    file = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(file)
    return file.getvalue()


def test_star_shapes_of_the_whole_detector(archive: Archive, piece: Exposure, stored: bytes):
    archive.put(SHAPES, as_file(star_shapes(stored)))

    table = star_shape_table(piece)

    middle = np.array([piece.row, piece.column]) + np.array(piece.image.shape) / 2
    zone = np.abs(table.rows - middle[0]).argmin(), np.abs(table.columns - middle[1]).argmin()
    np.testing.assert_allclose(table.shapes[zone], piece.star_shape)
    assert table.shapes.shape == (21, 21, 33, 33)
    assert table.rows[0] == table.columns[0] == 4.5  # the first zone has the pixels 0 to 9
    before = len(archive.requests)
    star_shape_table(piece)
    assert len(archive.requests) == before


def test_star_shapes_of_another_version_are_refused(
    archive: Archive, piece: Exposure, stored: bytes
):
    other = star_shapes(stored)
    other.data["EPSF"][:, 16, 16] *= 1.1
    archive.put(SHAPES, as_file(other))

    with pytest.raises(ArchiveError, match="other star shapes"):
        star_shape_table(piece)


def test_star_shapes_in_another_order_are_refused(archive: Archive, piece: Exposure, stored: bytes):
    other = star_shapes(stored)
    other.data["XCENTER"], other.data["YCENTER"] = (
        other.data["YCENTER"].copy(),
        other.data["XCENTER"].copy(),
    )
    archive.put(SHAPES, as_file(other))

    with pytest.raises(ArchiveError, match="unknown order"):
        star_shape_table(piece)
