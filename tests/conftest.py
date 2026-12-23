"""A small artificial sky, so that no test needs NASA's images."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from astropy.wcs import WCS

from faintpath.bench.fields import FieldPlan, KnownObject, fingerprint
from faintpath.bench.planets import draw, earth, star_image
from faintpath.exposure import Exposure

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
