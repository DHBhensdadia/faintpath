"""Find SPHEREx images and read small pieces of them from NASA's public cloud copy.

A complete image has about 66 MB. For a small field we ask only for the rows that show it.
"""

import csv
import io
import re
from dataclasses import dataclass

import numpy as np
import urllib3
from astropy.io import fits
from astropy.wcs import WCS
from numpy.typing import NDArray

from faintpath.exposure import Exposure

CLOUD_COPY = "https://nasa-irsa-spherex.s3.us-east-1.amazonaws.com/"
IMAGE_SEARCH = "https://irsa.ipac.caltech.edu/SIA"
COLLECTIONS = ("spherex_dr1", "spherex_qr3")
"""The first data release, and the weekly images that came after it."""

BLOCK = 2880
"""FITS files are divided into blocks of this many bytes."""

_http = urllib3.PoolManager(
    maxsize=32,
    timeout=urllib3.Timeout(connect=10, read=60),
    retries=urllib3.Retry(total=5, backoff_factor=0.5, status_forcelist=(500, 502, 503, 504)),
)


class ArchiveError(RuntimeError):
    """NASA's archive did not answer as expected."""


@dataclass(frozen=True, order=True)
class ImageEntry:
    """One image in the archive."""

    mjd: float
    """Start of the exposure, UTC."""
    detector: int
    name: str
    """Path in the cloud copy."""


def find_images(ra: float, dec: float) -> list[ImageEntry]:
    """List all images that show a position, in the order in which they were taken."""
    found = {}
    for collection in COLLECTIONS:
        query = {"COLLECTION": collection, "POS": f"circle {ra} {dec} 0.01"}
        answer = _http.request("GET", IMAGE_SEARCH, fields={**query, "RESPONSEFORMAT": "CSV"})
        if answer.status != 200:
            raise ArchiveError(f"the image search answered with status {answer.status}")
        for line in csv.DictReader(io.StringIO(answer.data.decode())):
            name = line["access_url"].partition("/ibe/data/spherex/")[2]
            detector = re.search(r"_\dD([1-6])_", name)
            if not detector:
                raise ArchiveError(f"unknown kind of image: {line['access_url']}")
            found[name] = ImageEntry(float(line["t_min"]), int(detector[1]), name)
    return sorted(found.values())


@dataclass(frozen=True)
class _Layer:
    """Where one layer of a file is."""

    header: fits.Header
    start: int

    @property
    def end(self) -> int:
        h = self.header
        size = abs(h["BITPIX"]) // 8 * (h.get("PCOUNT", 0) + h["NAXIS1"] * h["NAXIS2"])
        return self.start + -(-size // BLOCK) * BLOCK


class _RemoteFile:
    """A file in the cloud copy, read piece by piece."""

    def __init__(self, name: str) -> None:
        self.url = CLOUD_COPY + name

    def read(self, start: int, size: int) -> bytes:
        wanted = {"Range": f"bytes={start}-{start + size - 1}"}
        answer = _http.request("GET", self.url, headers=wanted)
        if answer.status != 206:
            raise ArchiveError(f"status {answer.status} for {self.url}")
        return answer.data

    def layer(self, start: int, blocks: int) -> _Layer:
        """Read the header that begins at a position. Most of them have a known length."""
        data = self.read(start, blocks * BLOCK)
        while (end := _end_of_header(data)) is None:
            data += self.read(start + len(data), 4 * BLOCK)
        return _Layer(fits.Header.fromstring(data[:end].decode("ascii")), start + end)

    def rows(self, layer: _Layer, rows: slice, columns: slice) -> NDArray[np.float32]:
        """Read some rows of an uncompressed layer, and keep some columns."""
        width = layer.header["NAXIS1"] * 4
        data = self.read(layer.start + rows.start * width, (rows.stop - rows.start) * width)
        return np.frombuffer(data, ">f4").reshape(-1, width // 4)[:, columns].astype(np.float32)

    def packed_rows(self, layer: _Layer, rows: slice, columns: slice) -> NDArray[np.int32]:
        """Read some rows of a layer in which every row is compressed on its own."""
        header = layer.header
        if (header["ZTILE1"], header["ZTILE2"], header["NAXIS1"]) != (header["ZNAXIS1"], 1, 8):
            raise ArchiveError(f"the flags are packed in an unknown way in {self.url}")
        count = rows.stop - rows.start
        table = np.frombuffer(self.read(layer.start + rows.start * 8, count * 8), ">i4")
        sizes, offsets = table.reshape(-1, 2).T
        first = int(offsets.min())
        heap = layer.start + header.get("THEAP", header["NAXIS2"] * 8)
        packed = self.read(heap + first, int((offsets + sizes).max()) - first)

        # The same rows as a small complete file, so that the library can unpack them.
        small = header.copy()
        small["NAXIS2"] = small["ZNAXIS2"] = count
        small["PCOUNT"] = len(packed)
        small.pop("THEAP", None)
        places = np.stack([sizes, offsets - first], axis=1).astype(">i4").tobytes()
        text = fits.PrimaryHDU().header.tostring() + small.tostring()
        data = text.encode("ascii") + places + packed
        with fits.open(io.BytesIO(data + bytes(-len(data) % BLOCK))) as file:
            return np.asarray(file[1].data, np.int32)[:, columns]

    def table_row(self, layer: _Layer, row: int) -> np.void:
        """Read one row of a binary table."""
        header = layer.header
        names = [header[f"TTYPE{i + 1}"] for i in range(header["TFIELDS"])]
        forms = [header[f"TFORM{i + 1}"].strip() for i in range(header["TFIELDS"])]
        kinds = {"J": ">i4", "E": ">f4", "D": ">f8"}
        parts = [(n, kinds[f[-1]], int(f[:-1] or 1)) for n, f in zip(names, forms, strict=True)]
        data = self.read(layer.start + row * header["NAXIS1"], header["NAXIS1"])
        return np.frombuffer(data, np.dtype(parts))[0]


def _end_of_header(data: bytes) -> int | None:
    for start in range(0, len(data), BLOCK):
        if re.search(rb"(?:^|.{80})END {77}", data[start : start + BLOCK], re.DOTALL):
            return start + BLOCK
    return None


def read_piece(
    name: str,
    ra: float,
    dec: float,
    size: float,
    *,
    extra_rows: int = 0,
    extra_columns: int = 0,
) -> Exposure | None:
    """Read the piece of an image that shows a square field.

    Parameters
    ----------
    name
        Path of the image in the cloud copy.
    ra, dec
        Centre of the field in degrees.
    size
        Side length of the field in arcseconds. North is up.
    extra_rows, extra_columns
        Pixels to add on each side, as far as the detector reaches.

    Returns
    -------
    Exposure or None
        None if a part of the field is outside of the detector.
    """
    file = _RemoteFile(name)
    image = file.layer(file.layer(0, 10).start, 10)
    header = image.header
    height, width = header["NAXIS2"], header["NAXIS1"]

    half = size / 2 / 3600 * np.linspace(-1, 1, 9)
    decs = dec + np.repeat(half, 9)
    ras = ra + np.tile(half, 9) / np.cos(np.radians(decs))
    x, y = WCS(header).celestial.all_world2pix(ras, decs, 0, quiet=True)
    if not (x.min() >= 1 and y.min() >= 1 and x.max() <= width - 2 and y.max() <= height - 2):
        return None
    rows = slice(max(0, int(y.min()) - extra_rows), min(height, int(y.max()) + 2 + extra_rows))
    columns = slice(
        max(0, int(x.min()) - extra_columns), min(width, int(x.max()) + 2 + extra_columns)
    )

    flags = file.layer(image.end, 7)
    variance = file.layer(flags.end, 4)
    glow = file.layer(variance.end, 5)
    shapes = file.layer(glow.end, 2)
    waves = file.layer(shapes.end, 1)
    if [layer.header["EXTNAME"] for layer in (image, flags, variance, shapes, waves)] != [
        "IMAGE",
        "FLAGS",
        "VARIANCE",
        "EPSF",
        "WCS-WAVE",
    ]:
        raise ArchiveError(f"the layers are in an unknown order in {file.url}")

    middle = float(np.median(x)), float(np.median(y))
    shape = _nearest_shape(file, shapes, middle, (width, height))
    wave = file.table_row(waves, 0)
    return Exposure(
        name=name,
        detector=int(header["DETECTOR"]),
        mjd=float(header["MJD-AVG"]),
        image=file.rows(image, rows, columns),
        flags=file.packed_rows(flags, rows, columns),
        variance=file.rows(variance, rows, columns),
        row=rows.start,
        column=columns.start,
        header=header.tostring(),
        spacecraft=np.array([header[f"{axis}_SC"] for axis in "XYZ"], float),
        pixel_area=float(header["OMEGA_MEDIAN"]),
        star_shape=shape,
        wavelength_columns=wave["X"].astype(np.int32),
        wavelength_rows=wave["Y"].astype(np.int32),
        wavelengths=wave["VALUES"].reshape(len(wave["Y"]), len(wave["X"]), 2).astype(np.float32),
    )


def _nearest_shape(
    file: _RemoteFile, shapes: _Layer, place: tuple[float, float], detector: tuple[int, int]
) -> NDArray[np.float64]:
    """Return the star shape of the detector zone that contains a pixel."""
    zones = {441: (21, 21), 451: (11, 41)}  # detector 3 has narrower zones along the spectrum
    across, along = zones[shapes.header["NAXIS2"]]
    column, row = place
    number = int(row / detector[1] * along) * across + int(column / detector[0] * across)
    zone = file.table_row(shapes, number)
    away = (
        abs(zone["XCENTER"] - column) * 2 / zone["XWIDTH"],
        abs(zone["YCENTER"] - row) * 2 / zone["YWIDTH"],
    )
    if max(away) > 1.05:
        raise ArchiveError(f"the star shapes are in an unknown order in {file.url}")
    shape = zone["EPSF"].reshape(33, 33).astype(float)
    return shape / shape.sum()
