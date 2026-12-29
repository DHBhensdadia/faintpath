"""Artificial images of a fixed sky, whose truth is known exactly."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pytest
from astropy.io.fits import Header
from astropy.wcs import WCS
from conftest import DEC, RA, VISIT, round_star
from test_shapes import NONE, table

from faintpath.archive import ImageEntry
from faintpath.exposure import Exposure
from faintpath.field import FieldImages, Piece
from faintpath.halo import Halo
from faintpath.image_index import code
from faintpath.light import GROWTH, NOISE_FACTOR
from faintpath.shapes import WINDOW, StarShapes
from faintpath.square import SquareField
from faintpath.stars import Stars

PIXEL = 6.15
FIELD = SquareField(RA, DEC, 40 * PIXEL)
SHAPES = StarShapes(table(0.6, 0.7), NONE)
QUIET = 1e-4
"""Variance of a pixel without any light, as NASA states it."""
GLOW = 0.2
SIDE = 81
"""Rows and columns of an image."""
LOW, HIGH = 0.75, 1.1
"""Shortest and longest wavelength."""
TIMES = [VISIT - 4 + k for k in range(8)] + [VISIT + 180 + k for k in range(14)]
"""Eight images of the searched visit and fourteen of another one."""
FOLDER = "test/level2/2026W01_1A/l2b-v20-2026-001"


def name_of(mjd: float) -> str:
    """Return the name of an image, in the same way as NASA names them."""
    day, part = divmod(round(10 * mjd), 10)
    return f"{FOLDER}/1/level2_2026W01_1A_{day - 59000:04d}_{part}D1_spx_l2b-v20-2026-001.fits"


SEARCHED = {name_of(mjd) for mjd in TIMES[:8]}


def waves(exposure: Exposure) -> np.ndarray:
    """Return the wavelength and the band width of every pixel, which only depend on the row."""
    rows, _ = np.indices(exposure.image.shape)
    wave = wave_of_row(exposure.row + rows)
    return np.stack([wave, wave / 40], axis=-1).astype(np.float32)


def wave_of_row(row: np.ndarray) -> np.ndarray:
    """Return the wavelength in a row of the detector."""
    return LOW + (HIGH - LOW) * (row - 900) / 200


def halo() -> Halo:
    """Return a halo that falls off with the distance and is stronger on one side."""
    rows, columns = (np.indices((61, 61)) - 30) / 2
    return Halo(5e-4 / (1 + np.hypot(rows, columns) ** 2) * (1 - columns / 40))


def bent(exposure: Exposure) -> Exposure:
    """Return an image whose optics bend the sky as much as the real ones do."""
    header = Header.fromstring(exposure.header)
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN-SIP", "DEC--TAN-SIP"
    header["A_ORDER"] = header["B_ORDER"] = 3
    header["A_2_0"], header["A_0_2"], header["A_3_0"] = 1e-6, 5e-6, 1e-9
    header["B_1_1"], header["B_0_3"] = 5e-6, 1e-9
    return replace(exposure, header=header.tostring())


def place(north: float, west: float) -> tuple[float, float]:
    """Return right ascension and declination of a place, given in pixels from the middle."""
    dec = DEC + north * PIXEL / 3600
    return RA - west * PIXEL / 3600 / float(np.cos(np.radians(dec))), dec


@dataclass(frozen=True)
class Sky:
    """Everything that shines in the artificial images."""

    ra: np.ndarray
    dec: np.ndarray
    light: np.ndarray
    colour: np.ndarray
    """Change of the light from the shortest to the longest wavelength, as a share."""
    condition: dict[int, Sequence[float]] = field(default_factory=dict)
    """Extra light, shifts and smears of some images, by their number."""

    @classmethod
    def random(cls, count: int, seed: int = 1, brightest: float = 30.0) -> "Sky":
        """Return stars at random places in and around the field."""
        rng = np.random.default_rng(seed)
        places = [place(north, west) for north, west in rng.uniform(-28, 28, (count, 2))]
        ra, dec = np.array(places).reshape(-1, 2).T
        light = np.geomspace(brightest, 0.05, count)
        return cls(ra, dec, light, rng.uniform(-0.6, 0.6, count))

    @classmethod
    def empty(cls) -> "Sky":
        """Return a sky without a single star."""
        return cls(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))

    def add(self, north: float, west: float, light: float) -> "Sky":
        """Return the same sky with one more point, given in pixels from the middle."""
        ra, dec = place(north, west)
        return replace(
            self,
            ra=np.append(self.ra, ra),
            dec=np.append(self.dec, dec),
            light=np.append(self.light, light),
            colour=np.append(self.colour, 0),
        )

    def stars(self) -> Stars:
        """Return the points as a catalogue would list them."""
        unknown = np.full(len(self.ra), np.nan)
        rest = dict.fromkeys(
            ("motion_east", "motion_north", "parallax", "speed_away", "g", "bp", "rp"), unknown
        )
        return Stars(np.arange(len(self.ra)), self.ra, self.dec, **rest, epoch=unknown + 2020)

    def images(
        self, times: Sequence[float] = TIMES, seed: int = 0, noise: float = 1
    ) -> list[Piece]:
        """Return an image for every time."""
        return [self.image(k, mjd, seed, noise) for k, mjd in enumerate(times)]

    def image(self, k: int, mjd: float, seed: int = 0, noise: float = 1) -> Piece:
        """Return one image.

        Each visit has its own direction of the camera, and each image shows the field on other
        rows, so with other wavelengths.
        """
        turn = np.radians(20 if abs(mjd - VISIT) < 20 else 155)
        rng = np.random.default_rng([seed, k])
        middle = np.array([960 + (37 * k) % 80, 1000]) + rng.uniform(-0.5, 0.5, 2)
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [RA, DEC]
        wcs.wcs.crpix = middle[::-1] + 1
        c, s = np.cos(turn), np.sin(turn)
        wcs.wcs.cd = PIXEL / 3600 * np.array([[-c, s], [s, c]])
        corner = np.rint(middle).astype(int) - SIDE // 2
        nothing = np.zeros((SIDE, SIDE), np.float32)
        exposure = Exposure(
            name=name_of(mjd),
            detector=1,
            mjd=mjd,
            image=nothing,
            flags=nothing.astype(np.int32),
            variance=nothing,
            row=int(corner[0]),
            column=int(corner[1]),
            header=wcs.to_header().tostring(),
            spacecraft=np.array([7000.0, 0.0, 0.0]),
            pixel_area=PIXEL**2,
            star_shape=round_star(),
            wavelength_columns=np.array([1, 2040], np.int32),
            wavelength_rows=np.array([1, 2040], np.int32),
            wavelengths=np.array([[[LOW, 0.02]] * 2, [[HIGH, 0.03]] * 2], np.float32),
        )
        true = self._light(exposure, np.array(self.condition.get(k, np.zeros(7))))
        spread = NOISE_FACTOR[1] * np.sqrt(QUIET + GROWTH[1] * np.maximum(true, 0))
        image = true + noise * spread * rng.normal(size=true.shape)
        exposure = replace(
            exposure,
            image=(image + GLOW).astype(np.float32),
            variance=(QUIET + GROWTH[1] * image).astype(np.float32),
        )
        return Piece(exposure, np.full(true.shape, GLOW, np.float32), 0.0)

    def _light(self, exposure: Exposure, condition: np.ndarray) -> np.ndarray:
        """Return the light in every pixel without noise."""
        corner = np.array([exposure.row, exposure.column])
        places = exposure.pixel(self.ra, self.dec)
        away = (wave_of_row(places[:, 0] + exposure.row) - (LOW + HIGH) / 2) / (HIGH - LOW)
        light = self.light * (1 + self.colour * away)
        shares = SHAPES.changes(places + corner)
        whole = shares[0] + np.einsum("c,cprk->prk", condition, shares)
        middle = np.rint(places + corner).astype(int) - corner + 40  # with a border around it
        true = np.zeros((SIDE + 80, SIDE + 80))
        for (row, column), amount, share in zip(middle, light, whole, strict=True):
            true[np.ix_(row + WINDOW, column + WINDOW)] += amount * share
        true = true[40:-40, 40:-40]
        for k, amount in enumerate(light.tolist()):
            rows, columns, share = halo().light(places[k], (SIDE, SIDE))
            true[rows, columns] += amount * share
        return true


def planted(pieces: list[Piece], north: float, west: float, light: float) -> list[Piece]:
    """Return the images with a planet in those of the searched visit. It does not move."""
    return moving(pieces, lambda _: place(north, west), light)


def moving(
    pieces: list[Piece], path: Callable[[float], tuple[float, float]], light: float
) -> list[Piece]:
    """Return the images with a planet in those of the searched visit.

    The path gives its right ascension and declination at a time.
    """
    result = []
    for piece in pieces:
        exposure = piece.exposure
        if exposure.name in SEARCHED:
            ra, dec = path(exposure.mjd)
            planet = Sky(np.array([ra]), np.array([dec]), np.array([light]), np.zeros(1))
            more = planet._light(exposure, np.zeros(7)).astype(np.float32)
            exposure = replace(
                exposure,
                image=exposure.image + more,
                variance=exposure.variance + GROWTH[1] * more,
            )
        result.append(replace(piece, exposure=exposure))
    return result


def offer(
    monkeypatch: pytest.MonkeyPatch,
    sky: Sky,
    pieces: list[Piece],
    failed: dict[str, str] | None = None,
) -> None:
    """Let the commands find these images and the stars of this sky."""
    listed = [
        ImageEntry(e.mjd, e.detector, e.name, code(e.version) if e.version else None)
        for e in (piece.exposure for piece in pieces)
    ]

    def find(
        _: SquareField,
        *,
        detectors: tuple[int, ...],
        first: float | None,
        last: float | None,
        **_more: object,
    ) -> list[ImageEntry]:
        days = first or 0, last or np.inf
        return [e for e in listed if e.detector in detectors and days[0] <= e.mjd < days[1]]

    def load(names: list[str], field: SquareField, report: Callable[[int], None]) -> FieldImages:
        report(len(names))
        lost = {name: reason for name, reason in (failed or {}).items() if name in names}
        shown = [p for p in pieces if p.exposure.name in names and p.exposure.name not in lost]
        assert [p.exposure.name for p in shown] == [name for name in names if name not in lost]
        return FieldImages(field, shown, lost)

    monkeypatch.setattr("faintpath.options.find_images", find)
    monkeypatch.setattr("faintpath.pieces.load_field", load)
    monkeypatch.setattr("faintpath.study.field_stars", lambda *_: (sky.stars(), "DR4"))
    monkeypatch.setattr("faintpath.study.bright_stars", lambda *_: (sky.stars(), "DR4"))
