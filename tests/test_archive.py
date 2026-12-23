import io

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from faintpath import archive
from faintpath.archive import ArchiveError, find_images, read_piece

SIDE = 210


def complete_file() -> bytes:
    """Return an image with the same layers as a real one, but smaller."""
    rng = np.random.default_rng(1)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 2.0]
    wcs.wcs.crpix = [105.5, 105.5]
    wcs.wcs.cdelt = [-6.15 / 3600, 6.15 / 3600]
    header = wcs.to_header()
    header["DETECTOR"] = 2
    header["MJD-AVG"] = 60900.5
    header["HIERARCH OMEGA_MEDIAN"] = 37.9
    for axis in "XYZ":
        header[f"{axis}_SC"] = 7000.0
    for k in range(150):  # as long as a real header
        header[f"K{k}"] = k
    zones = np.arange(441)
    width = SIDE / 21
    shapes = fits.BinTableHDU.from_columns(
        [
            fits.Column("XCENTER", "E", array=(zones % 21 + 0.5) * width),
            fits.Column("YCENTER", "E", array=(zones // 21 + 0.5) * width),
            fits.Column("XWIDTH", "E", array=np.full(441, width)),
            fits.Column("YWIDTH", "E", array=np.full(441, width)),
            fits.Column("EPSF", "1089D", dim="(33,33)", array=rng.random((441, 33, 33))),
        ],
        name="EPSF",
    )
    waves = fits.BinTableHDU.from_columns(
        [
            fits.Column("X", "13J", array=np.arange(13)[None]),
            fits.Column("Y", "20J", array=np.arange(20)[None]),
            fits.Column("VALUES", "520E", dim="(2,13,20)", array=rng.random((1, 20, 13, 2))),
        ],
        name="WCS-WAVE",
    )
    noise = rng.normal(size=(3, SIDE, SIDE)).astype(np.float32)
    noise[0, 100, 100] = np.nan
    flags = rng.integers(0, 2**22, (SIDE, SIDE), dtype=np.int32)
    file = fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(noise[0], header, name="IMAGE"),
            fits.CompImageHDU(flags, name="FLAGS", compression_type="RICE_1"),
            fits.ImageHDU(noise[1], name="VARIANCE"),
            fits.ImageHDU(noise[2], name="ZODI"),
            shapes,
            waves,
        ]
    )
    stored = io.BytesIO()
    file.writeto(stored)
    return stored.getvalue()


@pytest.fixture(scope="module")
def stored() -> bytes:
    return complete_file()


class Bucket:
    """Stands in for NASA's cloud copy and counts what is read."""

    def __init__(self, data: bytes, status: int = 206):
        self.data, self.status, self.sent = data, status, 0

    def request(self, _method: str, _url: str, *, headers: dict[str, str], **_):
        first, last = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        self.sent += last + 1 - first
        return type("Answer", (), {"status": self.status, "data": self.data[first : last + 1]})


def test_piece_is_identical_to_the_complete_file(stored: bytes, monkeypatch: pytest.MonkeyPatch):
    bucket = Bucket(stored)
    monkeypatch.setattr(archive, "_http", bucket)

    piece = read_piece("some/image.fits", 150.01, 2.02, 300, extra_rows=5, extra_columns=12)

    assert piece is not None
    height, width = piece.image.shape
    assert (height, width) == (61, 75)
    area = np.s_[piece.row : piece.row + height, piece.column : piece.column + width]
    with fits.open(io.BytesIO(stored)) as file:
        np.testing.assert_array_equal(piece.image, file["IMAGE"].data[area])
        np.testing.assert_array_equal(piece.flags, file["FLAGS"].data[area])
        np.testing.assert_array_equal(piece.variance, file["VARIANCE"].data[area])
        waves = file["WCS-WAVE"].data["VALUES"][0]
        np.testing.assert_array_equal(piece.wavelengths, waves)
        row, column = piece.pixel(np.array([150.01]), np.array([2.02]))[0]
        table = file["EPSF"].data
        away = np.hypot(
            table["XCENTER"] - column - piece.column, table["YCENTER"] - row - piece.row
        )
        shape = table["EPSF"][away.argmin()]
        np.testing.assert_allclose(piece.star_shape, shape / shape.sum())
    assert (piece.detector, piece.mjd, piece.pixel_area) == (2, 60900.5, 37.9)
    assert bucket.sent < len(stored) / 2


def test_field_beyond_the_edge_is_not_read(stored: bytes, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(archive, "_http", Bucket(stored))

    assert read_piece("some/image.fits", 150.15, 2.0, 300) is None


def test_missing_file_is_reported(stored: bytes, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(archive, "_http", Bucket(stored, status=404))

    with pytest.raises(ArchiveError, match=r"404 for .*some/image.fits"):
        read_piece("some/image.fits", 150, 2, 300)


def test_images_of_all_collections_are_listed_once_and_in_order(monkeypatch: pytest.MonkeyPatch):
    path = "https://irsa.ipac.caltech.edu/ibe/data/spherex/dr1/level2_2025W41_1A_0144_1D{}_spx.fits"

    class Service:
        def request(self, _method: str, _url: str, fields: dict[str, str]):
            assert fields["POS"] == "circle 10.0 -5.0 0.01"
            lines = ["t_min,access_url", f"60002.5,{path.format(4)}", f"60001.5,{path.format(1)}"]
            return type("Answer", (), {"status": 200, "data": "\n".join(lines).encode()})

    monkeypatch.setattr(archive, "_http", Service())

    images = find_images(10.0, -5.0)

    assert [(i.mjd, i.detector) for i in images] == [(60001.5, 1), (60002.5, 4)]
    assert images[0].name == "dr1/level2_2025W41_1A_0144_1D1_spx.fits"


@pytest.mark.network
def test_real_image_can_be_read():
    pieces = ((image, read_piece(image.name, 150.1, 2.2, 120)) for image in find_images(150.1, 2.2))

    image, piece = next((image, piece) for image, piece in pieces if piece)

    assert piece.detector == image.detector
    assert piece.mjd == pytest.approx(image.mjd, abs=0.01)
    assert np.isfinite(piece.image).mean() > 0.9
    assert piece.star_shape.sum() == pytest.approx(1)
