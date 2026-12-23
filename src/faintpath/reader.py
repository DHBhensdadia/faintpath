"""Read small pieces of SPHEREx images without loading the complete files.

A complete image has about 66 MB. For a small field we ask only for the rows that show it.
"""

import io
import re
from dataclasses import dataclass

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from numpy.typing import NDArray

from faintpath.archive import CLOUD_COPY, NASA_SERVER, ArchiveError, RemoteFile
from faintpath.exposure import Exposure
from faintpath.flags import unknown_meaning
from faintpath.square import SquareField

BLOCK = 2880
"""FITS files are divided into blocks of this many bytes."""
GRID = 9
"""Places along each side of a field that tell us where it is on the detector."""
SKY_MAP = re.compile(r"(CRVAL|CRPIX|CDELT|CD|PC|[AB]P?_)[\d_]+")
"""Entries of a header that place the image in the sky. The library only warns if one of them is
not a number, and then takes a wrong place."""
ZONES = {441: (21, 21), 451: (11, 41)}
"""Zones with a star shape of their own, across and along the detector, by their number.
Detector 3 has narrower ones along the spectrum."""


@dataclass(frozen=True)
class _Layer:
    """Where one layer of a file is."""

    header: fits.Header
    start: int
    """First byte after the header."""

    @property
    def end(self) -> int:
        h = self.header
        size = abs(h["BITPIX"]) // 8 * (h.get("PCOUNT", 0) + h["NAXIS1"] * h["NAXIS2"])
        return self.start + -(-size // BLOCK) * BLOCK


@dataclass(frozen=True)
class _Tables:
    """What is the same in all images of a detector: its wavelengths, and where the shapes are."""

    shapes: int
    """Distance of the star shapes from the end of the noise layer."""
    zone: np.dtype
    zones: tuple[int, int]
    end: int
    """Distance of the end of the file from the end of the noise layer."""
    wave: np.void


_tables: dict[tuple[str, ...], _Tables] = {}


def read_piece(
    name: str,
    field: SquareField,
    *,
    extra_rows: int = 0,
    extra_columns: int = 0,
    partly: bool = False,
) -> Exposure | None:
    """Read the piece of an image that shows a square field.

    If the cloud copy cannot be read or is damaged, the file on NASA's own server is used.

    Parameters
    ----------
    name
        Path of the image in the cloud copy.
    field
        The area of the sky to read.
    extra_rows, extra_columns
        Pixels to add on each side, as far as the detector reaches.
    partly
        Also read images that show only a part of the field.

    Returns
    -------
    Exposure or None
        None if the image does not show the field, or only a part of it without `partly`.
    """
    margin = extra_rows, extra_columns
    problems = []
    for server in (CLOUD_COPY, NASA_SERVER):
        file = RemoteFile(server + name)
        try:
            return _read(file, name, field, margin, partly=partly)
        except ArchiveError as problem:
            problems.append(str(problem))
        except Exception as problem:  # noqa: BLE001 (damaged files break the libraries in many ways)
            problems.append(f"{file.url} is damaged: {problem!r}")
    raise ArchiveError("; ".join(problems))


def field_area(exposure: Exposure, field: SquareField) -> tuple[slice, slice]:
    """Return the rows and columns of a piece that show a field."""
    x, y = exposure.wcs.all_world2pix(*field.grid(GRID), 0, quiet=True)
    height, width = exposure.image.shape
    return _range(y - exposure.row, 0, height), _range(x - exposure.column, 0, width)


def _read(
    file: RemoteFile,
    name: str,
    field: SquareField,
    margin: tuple[int, int],
    *,
    partly: bool,
) -> Exposure | None:
    image = _first_layer(file)
    header = image.header
    if header["BUNIT"] != "MJy / sr":
        raise ArchiveError(f"the brightness has an unknown unit in {file.url}")
    height, width = header["NAXIS2"], header["NAXIS1"]
    if any(isinstance(header[key], str) for key in header if SKY_MAP.fullmatch(key)):
        raise ArchiveError(f"the sky map is damaged in {file.url}")
    x, y = WCS(header).celestial.all_world2pix(*field.grid(GRID), 0, quiet=True)
    if not np.isfinite(x + y).any():
        raise ArchiveError(f"the sky map is damaged in {file.url}")
    inside = (x >= 1) & (y >= 1) & (x <= width - 2) & (y <= height - 2)
    if not (inside.any() if partly else inside.all()):
        return None
    rows = _range(y, margin[0], height)
    columns = _range(x, margin[1], width)

    flags, packed = _flags(file, image.end, rows)
    variance = _layer(file, flags.end, 4)
    if (variance.header["EXTNAME"], variance.header["BUNIT"]) != ("VARIANCE", "MJy2 / sr2"):
        raise ArchiveError(f"the noise is not where it should be in {file.url}")
    tables = _tables_of(file, header, variance.end)
    middle = float(np.median(x[inside])), float(np.median(y[inside]))
    return Exposure(
        name=name,
        detector=int(header["DETECTOR"]),
        mjd=float(header["MJD-AVG"]),
        image=_rows(file, image, rows)[:, columns],
        flags=packed[:, columns],
        variance=_rows(file, variance, rows)[:, columns],
        row=rows.start,
        column=columns.start,
        header=header.tostring(),
        spacecraft=np.array([header[f"{axis}_SC"] for axis in "XYZ"], float),
        pixel_area=float(header["OMEGA_MEDIAN"]),
        star_shape=_nearest_shape(file, tables, variance.end, middle, (width, height)),
        wavelength_columns=tables.wave["X"].astype(np.int32),
        wavelength_rows=tables.wave["Y"].astype(np.int32),
        wavelengths=tables.wave["VALUES"]
        .reshape(len(tables.wave["Y"]), len(tables.wave["X"]), 2)
        .astype(np.float32),
        version=file.version,
    )


def _range(places: NDArray[np.float64], margin: int, length: int) -> slice:
    """Return the detector rows or columns that contain all places."""
    low, high = float(np.nanmin(places)), float(np.nanmax(places))
    return slice(max(0, int(low) - margin), min(length, int(high) + 2 + margin))


def _header(data: bytes) -> tuple[fits.Header, int] | None:
    """Return the header at the beginning of the data, and where it ends."""
    for block in range(0, len(data), BLOCK):
        if re.search(rb"(?:^|.{80})END {77}", data[block : block + BLOCK], re.DOTALL):
            end = block + BLOCK
            return fits.Header.fromstring(data[:end].decode("ascii")), end
    return None


def _first_layer(file: RemoteFile) -> _Layer:
    """Read the short header of the file and the long one of the brightness in one go."""
    data = file.read(0, 10 * BLOCK)
    if not data.startswith(b"SIMPLE  =") or not (first := _header(data)):
        raise ArchiveError(f"{file.url} is not a FITS file")
    layer = _layer(file, first[1], 9, data[first[1] :])
    if layer.header["EXTNAME"] != "IMAGE":
        raise ArchiveError(f"the brightness is not where it should be in {file.url}")
    return layer


def _layer(file: RemoteFile, start: int, blocks: int, known: bytes = b"") -> _Layer:
    """Read the header that begins at a position. Most of them have a known length."""
    data = known or file.read(start, blocks * BLOCK)
    if not data.startswith(b"XTENSION="):
        raise ArchiveError(f"a layer is not where it should be in {file.url}")
    while (found := _header(data)) is None:
        if len(data) > 40 * BLOCK:
            raise ArchiveError(f"a header does not end in {file.url}")
        data += file.read(start + len(data), 2 * BLOCK)
    return _Layer(found[0], start + found[1])


def _rows(file: RemoteFile, layer: _Layer, rows: slice) -> NDArray[np.float32]:
    """Read some rows of an uncompressed layer."""
    header = layer.header
    if (header["BITPIX"], header.get("BSCALE", 1), header.get("BZERO", 0)) != (-32, 1, 0):
        raise ArchiveError(f"the numbers are stored in an unknown way in {file.url}")
    width = header["NAXIS1"]
    data = file.read(layer.start + rows.start * width * 4, (rows.stop - rows.start) * width * 4)
    return np.frombuffer(data, ">f4").reshape(-1, width).astype(np.float32)


def _flags(file: RemoteFile, start: int, rows: slice) -> tuple[_Layer, NDArray[np.int32]]:
    """Read some rows of the flags. Every row is compressed on its own."""
    layer = _layer(file, start, 6)
    header = layer.header
    if (header["EXTNAME"], header["ZTILE1"], header["ZTILE2"], header["NAXIS1"]) != (
        "FLAGS",
        header["ZNAXIS1"],
        1,
        8,
    ):
        raise ArchiveError(f"the flags are packed in an unknown way in {file.url}")
    if changed := unknown_meaning(header):
        raise ArchiveError(f"NASA has changed the flags in {file.url}: {'; '.join(changed)}")
    return layer, _unpack(file, layer, rows)


def _unpack(file: RemoteFile, layer: _Layer, rows: slice) -> NDArray[np.int32]:
    header, count = layer.header, rows.stop - rows.start
    table = np.frombuffer(file.read(layer.start + rows.start * 8, count * 8), ">i4")
    sizes, offsets = table.reshape(-1, 2).T
    first, last = int(offsets.min()), int((offsets + sizes).max())
    if sizes.min() <= 0 or first < 0 or last > header["PCOUNT"]:
        raise ArchiveError(f"the flags are damaged in {file.url}")
    heap = layer.start + header.get("THEAP", header["NAXIS2"] * 8)
    packed = file.read(heap + first, last - first)

    # The same rows as a small complete file, so that the library can unpack them.
    small = header.copy()
    small["NAXIS2"] = small["ZNAXIS2"] = count
    small["PCOUNT"] = len(packed)
    small.pop("THEAP", None)
    places = np.stack([sizes, offsets - first], axis=1).astype(">i4").tobytes()
    text = fits.PrimaryHDU().header.tostring() + small.tostring()
    data = text.encode("ascii") + places + packed
    with fits.open(io.BytesIO(data + bytes(-len(data) % BLOCK))) as unpacked:
        flags = np.asarray(unpacked[1].data, np.int32)
    named = sum(1 << int(key[4:]) for key in header if key.startswith("MSKN"))
    if np.any(flags & ~named):
        raise ArchiveError(f"the flags are damaged in {file.url}")
    return flags


def _tables_of(file: RemoteFile, header: fits.Header, start: int) -> _Tables:
    """Return the tables behind the noise layer. They are read once for every calibration."""
    history = [str(line) for line in header.get("HISTORY", [])]
    used = {line for line in history if re.search(r"\b(epsf|spectral_wcs)\b", line)}
    key = (str(header["DETECTOR"]), *sorted(used))
    known = _tables.get(key)
    if known and used and start + known.end == file.size:
        return known
    glow = _layer(file, start, 4)
    shapes = _layer(file, glow.end, 2)
    waves = _layer(file, shapes.end, 1)
    if [layer.header["EXTNAME"] for layer in (shapes, waves)] != ["EPSF", "WCS-WAVE"]:
        raise ArchiveError(f"the layers are in an unknown order in {file.url}")
    kind = _row_type(waves.header)
    wave = np.frombuffer(file.read(waves.start, kind.itemsize), kind)[0]
    found = _Tables(
        shapes=shapes.start - start,
        zone=_row_type(shapes.header),
        zones=ZONES[shapes.header["NAXIS2"]],
        end=waves.end - start,
        wave=wave,
    )
    if start + found.end == file.size:
        _tables[key] = found
    return found


def _row_type(header: fits.Header) -> np.dtype:
    """Return how the numbers are stored in one row of a binary table."""
    names = [header[f"TTYPE{i + 1}"] for i in range(header["TFIELDS"])]
    forms = [header[f"TFORM{i + 1}"].strip() for i in range(header["TFIELDS"])]
    kinds = {"J": ">i4", "E": ">f4", "D": ">f8"}
    return np.dtype(
        [(n, kinds[f[-1]], int(f[:-1] or 1)) for n, f in zip(names, forms, strict=True)]
    )


def _nearest_shape(
    file: RemoteFile,
    tables: _Tables,
    start: int,
    place: tuple[float, float],
    detector: tuple[int, int],
) -> NDArray[np.float64]:
    """Return the star shape of the detector zone that contains a pixel."""
    across, along = tables.zones
    column, row = place
    number = int(row / detector[1] * along) * across + int(column / detector[0] * across)
    size = tables.zone.itemsize
    zone = np.frombuffer(file.read(start + tables.shapes + number * size, size), tables.zone)[0]
    away = (
        abs(zone["XCENTER"] - column) * 2 / zone["XWIDTH"],
        abs(zone["YCENTER"] - row) * 2 / zone["YWIDTH"],
    )
    shape = zone["EPSF"].reshape(33, 33).astype(float)
    if not (max(away) <= 1.05 and np.isfinite(shape).all() and shape.sum() > 0):
        raise ArchiveError(f"the star shapes are damaged or in an unknown order in {file.url}")
    return shape / shape.sum()
