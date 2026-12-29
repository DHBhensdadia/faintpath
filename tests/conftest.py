"""A small artificial sky and a small archive, so that no test needs NASA's images."""

import hashlib
import io
import re
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from faintpath.bench.fields import FieldPlan, KnownObject, fingerprint
from faintpath.bench.planets import draw, earth, star_image
from faintpath.exposure import Exposure
from faintpath.flags import Flag

RA, DEC = 40.0, 5.0
VISIT = 60000.0
"""Middle of the searched visit. The other visit is half a year later."""


def path_of_a_world() -> KnownObject:
    """Return a world on a circular orbit that crosses the field during the visit."""
    world = draw("near-circular", 5, seed=8, ra=RA, dec=DEC, size=300, mjd=VISIT)[:1]
    days = np.arange(VISIT - 10, VISIT + 11)
    places = [world.seen_from(earth(day), day) for day in days]
    path = tuple(
        (float(d), float(ra[0]), float(dec[0])) for d, (ra, dec) in zip(days, places, strict=True)
    )
    return KnownObject("a bright world", "invented", path)


MOVER = path_of_a_world()


def round_star() -> np.ndarray:
    """Return the shape of a star that is 1.4 pixels wide, five samples per pixel."""
    steps = np.arange(-16, 17) / 5
    line = np.exp(-(steps**2) / (2 * 0.6**2))
    return np.outer(line, line) / line.sum() ** 2


def photo(mjd: float, seed: int, detector: int = 1, turn: float = 0.0) -> Exposure:
    """Return an artificial photo with 25 fixed stars, noise, and one world that moves."""
    rng = np.random.default_rng(seed)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [RA, DEC]
    wcs.wcs.crpix = [1001, 1001]
    pixel = 6.15 / 3600
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    wcs.wcs.cd = pixel * np.array([[-c, s], [s, c]])
    side = 151
    exposure = Exposure(
        name=f"test/{mjd:.4f}D{detector}.fits",
        detector=detector,
        mjd=mjd,
        image=(0.2 + rng.normal(0, 0.01, (side, side))).astype(np.float32),
        flags=np.zeros((side, side), np.int32),
        variance=np.full((side, side), 1e-4, np.float32),
        row=1000 - side // 2,
        column=1000 - side // 2,
        header=wcs.to_header().tostring(),
        spacecraft=np.array([7000.0, 0.0, 0.0]),
        pixel_area=6.15**2,
        star_shape=round_star(),
        wavelength_columns=np.array([1, 2040], np.int32),
        wavelength_rows=np.array([1, 2040], np.int32),
        wavelengths=np.ones((2, 2, 2), np.float32),
    )
    stars = np.random.default_rng(99)
    ra = RA + stars.uniform(-0.08, 0.08, 25)
    dec = DEC + stars.uniform(-0.08, 0.08, 25)
    light = 10 ** stars.uniform(-1, 1, 25)
    if abs(mjd - VISIT) < 10:
        times, ras, decs = np.array(MOVER.path).T
        ra = np.append(ra, np.interp(mjd, times, ras))
        dec = np.append(dec, np.interp(mjd, times, decs))
        light = np.append(light, 0.12)
    image = exposure.image.copy()
    places = exposure.pixel(ra, dec).tolist()
    for (row, column), amount in zip(places, light.tolist(), strict=True):
        pixels, shares = star_image(exposure, row, column)
        image[pixels] += amount * shares
    return replace(exposure, image=image)


@pytest.fixture(scope="session")
def photos() -> list[Exposure]:
    """Return 16 photos of the searched visit and 6 of another one."""
    first = [photo(VISIT - 8 + k, k, 1 + k % 2, turn=20) for k in range(16)]
    return first + [photo(VISIT + 180 + k, 100 + k, 1 + k % 2, turn=200) for k in range(6)]


@pytest.fixture
def plan(
    photos: list[Exposure], tmp_path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., FieldPlan]:
    """Return a function that stores the artificial field as a test field."""

    def make(name: str = "artificial", *, locked: bool = False) -> FieldPlan:
        definition = FieldPlan(
            name=name,
            sky="artificial",
            locked=locked,
            ra=RA,
            dec=DEC,
            visit=(VISIT - 9, VISIT + 9),
            images={p.name: fingerprint(p) for p in photos},
            known=(MOVER,),
        )
        folder = tmp_path / "data" / name
        folder.mkdir(parents=True)
        for p in photos:
            p.save(folder / p.name.removeprefix("test/").replace(".fits", ".npz"))
        definitions = tmp_path / "fields"
        definitions.mkdir(exist_ok=True)
        (definitions / f"{name}.json").write_text(definition.to_json())
        monkeypatch.setattr("faintpath.bench.fields._folder", lambda: definitions)
        monkeypatch.setenv("FAINTPATH_DATA", str(tmp_path / "data"))
        return definition

    return make


@pytest.fixture(autouse=True)
def paces(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return the file for the times of earlier runs. The one of the user is never touched."""
    path = tmp_path_factory.mktemp("paces") / "pace.json"
    monkeypatch.setattr("faintpath.pace._path", lambda: path)
    return path


@pytest.fixture(autouse=True)
def kept(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return the folder for results and stored images. Those of the user are never touched."""
    path = tmp_path_factory.mktemp("kept")
    monkeypatch.setattr("faintpath.results.folder", lambda: path / "results")
    monkeypatch.setattr("faintpath.pieces.data_folder", lambda: path)
    monkeypatch.setattr("faintpath.storage.data_folder", lambda: path)
    return path


SIDE = 210
"""Rows and columns of the artificial detector."""
PLACE = 150.0, 2.0
"""The middle of the artificial image in the sky."""
IMAGE = "test/level2_2026W01_1A_0001_1D2_spx.fits"


def wavelength_table() -> fits.BinTableHDU:
    """Return the small table that NASA puts into images and calibration files."""
    nodes = np.array([1, 71, 141, 210])
    waves = 1.1 + 0.002 * nodes[:, None] + 1e-5 * nodes
    values = np.stack([waves, waves / 40], axis=-1)[None]
    return fits.BinTableHDU.from_columns(
        [
            fits.Column("X", "4J", array=nodes[None]),
            fits.Column("Y", "4J", array=nodes[None]),
            fits.Column("VALUES", "32E", dim="(2,4,4)", array=values),
        ],
        name="WCS-WAVE",
    )


def complete_image(seed: int = 1) -> bytes:
    """Return a file with the same layers as a real one, but smaller."""
    rng = np.random.default_rng(seed)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = PLACE
    wcs.wcs.crpix = [105.5, 105.5]
    wcs.wcs.cdelt = [-6.15 / 3600, 6.15 / 3600]
    header = wcs.to_header()
    header["DETECTOR"] = 2
    header["FINAST"] = 0
    header["BUNIT"] = "MJy / sr"
    header["MJD-AVG"] = 60900.5
    header["HIERARCH OMEGA_MEDIAN"] = 37.9
    for axis in "XYZ":
        header[f"{axis}_SC"] = 7000.0
    for k in range(200):  # as long as a real header
        header[f"K{k}"] = k
    header["HISTORY"] = "[CALIB] epsf 1234"
    header["HISTORY"] = f"[CALIB] spectral_wcs {seed}"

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
    rows = np.arange(SIDE)[:, None]
    glow = 0.3 + 0.2 * np.exp(-(((rows - 90) / 25) ** 2)) * (1 + np.arange(SIDE) / 1000)
    image = (glow + rng.normal(0, 0.01, (SIDE, SIDE))).astype(np.float32)
    variance = rng.uniform(0.9e-4, 1.1e-4, (SIDE, SIDE)).astype(np.float32)
    image[100, 100] = variance[100, 100] = np.nan
    flags = np.where(rng.random((SIDE, SIDE)) < 0.1, rng.choice(list(Flag), (SIDE, SIDE)), 0)
    meaning = fits.Header()
    for flag in Flag:
        meaning[f"MSKN{flag.bit_length() - 1:04d}"] = flag.name
    noise = fits.Header({"BUNIT": "MJy2 / sr2"})
    file = fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(image, header, name="IMAGE"),
            fits.CompImageHDU(
                flags.astype(np.int32), meaning, name="FLAGS", compression_type="RICE_1"
            ),
            fits.ImageHDU(variance, noise, name="VARIANCE"),
            fits.ImageHDU(glow.astype(np.float32), name="ZODI"),
            shapes,
            wavelength_table(),
        ]
    )
    stored = io.BytesIO()
    file.writeto(stored)
    return stored.getvalue()


@pytest.fixture(scope="session")
def stored() -> bytes:
    return complete_image()


@dataclass
class Archive:
    """A small archive with the cloud copy and NASA's server, on this computer."""

    address: str
    files: dict[str, bytes] = field(default_factory=dict)
    fault: Callable[[str, int], str] = lambda _path, _number: ""
    """What goes wrong in a request, by its path and number."""
    requests: list[str] = field(default_factory=list)
    sent: int = 0
    page: int = 4
    """Most names in one answer when somebody asks for a list of the cloud copy."""

    def listing(self, query: str) -> bytes:
        """Return a part of the list of files, like the cloud copy."""
        wanted = {key: value[0] for key, value in parse_qs(query).items()}
        prefix, delimiter = wanted.get("prefix", ""), wanted.get("delimiter")
        found = {}
        for path, data in sorted(self.files.items()):
            name = path.removeprefix("/cloud/")
            if name == path or not name.startswith(prefix):
                continue
            inner, cut, _ = name.removeprefix(prefix).partition(delimiter or "\n")
            if cut:
                folder = f"{prefix}{inner}{delimiter}"
                found[folder] = f"<CommonPrefixes><Prefix>{folder}</Prefix></CommonPrefixes>"
            else:
                code = f"<ETag>&quot;{fingerprint_of(data)}&quot;</ETag>"
                found[name] = (
                    f"<Contents><Key>{name}</Key>{code}<Size>{len(data)}</Size></Contents>"
                )
        first = int(wanted.get("continuation-token", 0))
        part = list(found.values())[first : first + self.page]
        more = first + self.page < len(found)
        token = f"<NextContinuationToken>{first + self.page}</NextContinuationToken>" * more
        return (
            f"<ListBucketResult><Prefix>{prefix}</Prefix>{token}<KeyCount>{len(part)}</KeyCount>"
            f"<IsTruncated>{str(more).lower()}</IsTruncated>{''.join(part)}</ListBucketResult>"
        ).encode()

    def put(self, name: str, data: bytes) -> None:
        """Store a file in both copies."""
        self.files[f"/cloud/{name}"] = self.files[f"/nasa/{name}"] = data


def fingerprint_of(data: bytes) -> str:
    """Return the version of a file, as the cloud copy names it."""
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


class Answers(BaseHTTPRequestHandler):
    """Answers like NASA's servers, or fails in the way a test asks for."""

    protocol_version = "HTTP/1.1"
    archive: Archive

    def do_GET(self) -> None:
        archive = self.archive
        archive.requests.append(self.path)
        fault = archive.fault(self.path, len(archive.requests))
        path, _, query = self.path.partition("?")
        data = archive.files.get(self.path) or archive.files.get(path)
        if path == "/cloud/":
            data = archive.listing(query)
            if fault == "forgets one":
                data = re.sub(b"<Contents>.*?</Contents>", b"", data, count=1)
        if fault == "drop":
            self.close_connection = True
            return
        if fault.isdigit() or data is None:
            self.reply(int(fault or 404), b"an explanation")
            return
        code = fingerprint_of(data)
        if "exchanged" in fault:
            code = "another"
        if (
            fault != "silently exchanged"
            and self.headers.get("If-Match", f'"{code}"') != f'"{code}"'
        ):
            self.reply(412, b"")
            return
        wanted = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        if not wanted or fault == "complete":
            self.reply(200, data, half=fault == "half")
            return
        first, last = int(wanted[1]), min(int(wanted[2]), len(data) - 1)
        if fault == "other part":
            first, last = first + 1, last + 1
        headers = {"Content-Range": f"bytes {first}-{last}/{len(data)}", "ETag": f'"{code}"'}
        self.reply(206, data[first : last + 1], headers, half=fault == "half")

    def reply(
        self, status: int, body: bytes, headers: dict[str, str] | None = None, *, half: bool = False
    ) -> None:
        self.send_response(status)
        for key, value in {"Content-Length": str(len(body)), **(headers or {})}.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body[: len(body) // 2] if half else body)
        self.archive.sent += len(body)
        self.close_connection = half

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the output of the tests clean."""


@pytest.fixture
def archive(monkeypatch: pytest.MonkeyPatch) -> Iterator[Archive]:
    """Return an archive on this computer, which takes the place of NASA's."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Answers)
    server.daemon_threads = True
    here = Archive(f"http://127.0.0.1:{server.server_port}")
    server.RequestHandlerClass = type("Here", (Answers,), {"archive": here})
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}).start()
    for module in ("reader", "calibration"):
        monkeypatch.setattr(f"faintpath.{module}.CLOUD_COPY", f"{here.address}/cloud/")
        monkeypatch.setattr(f"faintpath.{module}.NASA_SERVER", f"{here.address}/nasa/")
    monkeypatch.setattr("faintpath.index_update.CLOUD_COPY", f"{here.address}/cloud/")
    monkeypatch.setattr("faintpath.index_update.PUBLISHED", f"{here.address}/images.fits.gz")
    monkeypatch.setattr("faintpath.worlds.NAMES", f"{here.address}/names")
    monkeypatch.setattr("faintpath.worlds.HORIZONS", f"{here.address}/horizons")
    monkeypatch.setattr("faintpath.worlds.SMALL_BODIES", f"{here.address}/bodies")
    monkeypatch.setattr("faintpath.reader._tables", {})
    monkeypatch.setattr("faintpath.field.bend", lambda _: 0.0)  # the artificial detector is flat
    monkeypatch.setattr("urllib3.util.retry.time.sleep", lambda _: None)
    yield here
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def artificial() -> Iterator[None]:
    """Use the wavelengths, star shapes and halos of the artificial sky."""
    import artificial_sky as sky

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("faintpath.stack.exact_wavelengths", sky.waves)
        patch.setattr("faintpath.planting.exact_wavelengths", sky.waves)
        patch.setattr("faintpath.apart.exact_wavelengths", sky.waves)
        patch.setattr("faintpath.strip.exact_wavelengths", sky.waves)
        patch.setattr("faintpath.stack.StarShapes.of", lambda _: sky.SHAPES)
        patch.setattr("faintpath.stack.Halo.of", lambda _: sky.halo())
        yield
