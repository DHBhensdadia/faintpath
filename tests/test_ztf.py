"""Images of another telescope: how they are found, loaded and read."""

import io
import os
import re
from collections.abc import Mapping
from datetime import date, timedelta

import numpy as np
import pytest
import urllib3
from astropy.io import fits

from faintpath import ztf
from faintpath.archive import ArchiveError, data_folder
from faintpath.ztf import COLOURS, Shot, area, factors, point_light, real, shots

RA, DEC = 134.12, 27.23
FIRST = 61124.0
HEAD = "field,ccdid,qid,filtercode,filefracday,obsjd,exptime,seeing,infobits"
PIXELS = 220


def place(mjd: float) -> tuple[float, float]:
    """Return a path that moves 30 arcseconds to the north in ten days."""
    return RA, DEC + 30 / 3600 * (mjd - FIRST - 5) / 10


def line(mjd: float, band: str = "zr", infobits: int = 0) -> str:
    """Return a line of the list of images."""
    day = f"{date(2026, 3, 25) + timedelta(int(mjd - FIRST)):%Y%m%d}{round(mjd % 1 * 1e6):06d}"
    return f"618,11,2,{band},{day},{mjd + 2400000.5:.6f},30,2.0,{infobits}"


def image(mjd: float, light: float, seed: int, *, empty: int = 0, level: int = 0) -> bytes:
    """Return a difference image with a body of so many µJy on the path, and noise of 1.5 µJy.

    The sky is at a level that is not zero close to bright stars.
    """
    wcs = fits.Header()
    wcs.update(
        CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=RA, CRVAL2=DEC, CRPIX1=110.5, CRPIX2=110.5
    )
    wcs.update(CD1_1=-1.01 / 3600, CD1_2=0.0, CD2_1=0.0, CD2_2=1.01 / 3600, MAGZP=26.0)
    rows, columns = np.mgrid[:PIXELS, :PIXELS]
    north = (place(mjd)[1] - DEC) * 3600 / 1.01 + 109.5
    shape = np.exp(-4 * np.log(2) * ((rows - north) ** 2 + (columns - 109.5) ** 2) / 1.98**2)
    counts = 10 ** (0.4 * (26.0 - 23.9))
    random = np.random.default_rng(seed)
    sky = random.normal(
        scale=1.5 * counts * np.sqrt(np.sum(shape**2)) / shape.sum(), size=shape.shape
    )
    values = sky + level + light * counts * shape / shape.sum()
    # The compression of the real images changes the mark for "no data" by up to 0.3.
    values[:, :empty] = -14334.65 + random.uniform(-0.3, 0.3, (PIXELS, empty))
    file = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(values.astype("f4"), wcs)]).writeto(file)
    return file.getvalue()


class Server:
    """Answers like the archive of ZTF."""

    def __init__(self) -> None:
        self.list = [line(FIRST + day + 0.25 + k / 100) for day in range(10) for k in range(2)]
        self.files: dict[str, tuple[int, bytes]] = {}
        self.asked: list[str] = []
        self.status = 200

    def __call__(
        self, url: str, *, fields: Mapping[str, str], **_: object
    ) -> tuple[int, urllib3.HTTPHeaderDict, bytes]:
        self.asked.append(url)
        if url == ztf.SEARCH:
            first, last = map(int, re.findall(r"=(\d+)", fields["WHERE"]))
            rows = [
                row for row in self.list if first <= float(row.split(",")[5]) - 2457754.5 < last + 1
            ]
            return self.status, urllib3.HTTPHeaderDict(), "\n".join([HEAD, *rows]).encode()
        name = url.rsplit("/", 1)[1]
        status, data = self.files.get(name, (404, b""))
        return status, urllib3.HTTPHeaderDict(), data


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> Server:
    answers = Server()
    monkeypatch.setenv("FAINTPATH_DATA", str(tmp_path_factory.mktemp("ztf")))
    monkeypatch.setattr("faintpath.storage.data_folder", data_folder)
    monkeypatch.setattr(ztf, "ask", answers)
    return answers


def filled(server: Server, light: float, **more: int) -> list[Shot]:
    """Put all images on the server, and return them."""
    found = shots(place, FIRST, FIRST + 10)
    for k, shot in enumerate(found):
        name = f"{shot.name}_scimrefdiffimg.fits.fz"
        server.files[name] = 200, image(shot.mjd, light * COLOURS[shot.band], k, **more)
    return found


def test_the_images_of_the_same_nights_are_found(server: Server):
    server.list += [line(FIRST + 3.5, infobits=1 << 25), line(FIRST + 3.6, band="zx")]
    server.list += [line(FIRST + 10.5)]

    found = shots(place, FIRST, FIRST + 10)

    assert len(found) == 20
    assert [shot.mjd for shot in found] == sorted(shot.mjd for shot in found)
    assert found[0].mjd == pytest.approx(FIRST + 0.25 + 15 / 86400, rel=0, abs=3e-6)
    assert found[0].seeing == 2.0
    assert found[0].address == (
        f"{ztf.IMAGES}/2026/0325/250000/ztf_20260325250000_000618_zr_c11_o_q2_"
        "scimrefdiffimg.fits.fz"
    )


def test_many_images_are_chosen_evenly(server: Server):
    server.list = [line(FIRST + day / 10) for day in range(300)]

    found = shots(place, FIRST, FIRST + 30)

    assert len(found) == ztf.MOST
    assert np.diff([shot.mjd for shot in found]).max() < 1.3
    assert len(server.asked) == 3


def test_a_list_that_fails_is_no_empty_list(server: Server):
    server.status = 503
    with pytest.raises(ArchiveError, match="list of ZTF"):
        shots(place, FIRST, FIRST + 10)


@pytest.mark.parametrize(("unit", "level"), [(1.0, 0), (800.0, 0), (1.0, -5), (1.0, 5)])
def test_a_body_is_measured_along_its_path(server: Server, unit: float, level: int):
    found = area(filled(server, 3.0, level=level), place, unit)
    assert found is not None
    maps, shown = found

    assert len(shown) == 20
    ground = maps.ground()
    path = np.array([[*maps.field.offsets(*map(np.array, place(shot.mjd)))] for shot in shown])
    _, light, weight, _ = ground.along(path[None])
    assert light.sum() / weight.sum() * unit == pytest.approx(3, abs=0.9)
    assert unit / np.sqrt(weight.sum()) == pytest.approx(1.5 / np.sqrt(20), rel=0.25)
    assert maps.field.size == pytest.approx(2 * ztf.AROUND + 29, abs=2)


def test_colours_are_taken_into_account(server: Server):
    """A body in the green images is fainter. It counts the same, but with more noise."""
    server.list = [line(FIRST + day + 0.25, band="zg") for day in range(10)]
    found = area(filled(server, 5.0), place, 1.0)
    assert found is not None
    maps, shown = found
    path = np.array([[*maps.field.offsets(*map(np.array, place(shot.mjd)))] for shot in shown])
    _, light, weight, _ = maps.ground().along(path[None])
    assert light.sum() / weight.sum() == pytest.approx(5, abs=1.9)
    noise = 1.5 / COLOURS["zg"] / np.sqrt(len(shown))
    assert 1 / np.sqrt(weight.sum()) == pytest.approx(noise, rel=0.25)


def test_images_are_loaded_once(server: Server):
    every = filled(server, 5.0)
    area(every, place, 1.0)
    asked = len(server.asked)
    area(every, place, 1.0)
    assert len(server.asked) == asked


def test_old_images_are_deleted_when_they_need_too_much_room(
    server: Server, monkeypatch: pytest.MonkeyPatch
):
    every = filled(server, 5.0)
    area(every, place, 1.0)
    (first,) = (data_folder() / "ztf").iterdir()
    assert len(list(first.iterdir())) == len(every)
    os.utime(first, (1, 1))
    monkeypatch.setattr(
        "faintpath.storage.LIMIT", 1.5 * sum(f.stat().st_size for f in first.iterdir())
    )

    area(every, lambda mjd: (place(mjd)[0], place(mjd)[1] + 1 / 3600), 1.0)

    (second,) = (data_folder() / "ztf").iterdir()
    assert second != first


def test_images_that_do_not_show_the_path_are_left_out(server: Server):
    every = filled(server, 5.0)
    first, second, third = (f"{shot.name}_scimrefdiffimg.fits.fz" for shot in every[:3])
    del server.files[first]
    server.files[second] = 500, b"<tt>Cutout does not overlap image</tt>"
    server.files[third] = 503, b"busy"

    found = area(every, place, 1.0)

    assert found is not None
    assert len(found[1]) == 17


def test_no_image_at_all(server: Server):
    every = filled(server, 5.0)
    assert area([], place, 1.0) is None
    for name in server.files:
        server.files[name] = 404, b""
    assert area(every, place, 1.0) is None
    for name in server.files:
        server.files[name] = 503, b"busy"
    with pytest.raises(ArchiveError, match="cannot be loaded now"):
        area(every, place, 1.0)


def test_a_damaged_image_is_named(server: Server):
    every = filled(server, 5.0)
    server.files = dict.fromkeys(server.files, (200, b"SIMPLE  = nothing"))
    with pytest.raises(ArchiveError, match="cannot be read"):
        area(every, place, 1.0)


def test_places_without_an_older_image_count_nothing(server: Server):
    found = area(filled(server, 20.0, empty=120), place, 1.0)
    # The path is in the empty part, which is more than half of the area.
    assert found is not None
    maps, _ = found
    side = maps.weight.shape[1]
    assert np.all(maps.weight[:, side // 2, side // 2] == 0)
    assert np.all(maps.weight[:, side // 2, -6] > 0)
    assert np.median(1 / np.sqrt(maps.weight[:, side // 2, -6])) == pytest.approx(1.5, rel=0.3)


def test_bad_pixels_are_removed():
    sky = np.random.default_rng(1).normal(scale=8, size=(200, 200))
    marked = sky.copy()
    marked[50:57, 50:57] = -15005.5
    found = real(marked)
    assert np.isnan(found).sum() == 49
    assert np.isfinite(real(sky)).all()
    marked[:, :150] = -15005.5 + np.random.default_rng(2).uniform(-0.3, 0.3, (200, 150))
    assert np.isnan(real(marked)).sum() == 200 * 150
    assert np.isnan(real(np.full((20, 20), -5.0))).all()


def test_the_light_of_a_point():
    rows, columns = np.mgrid[:41, :41]
    shape = np.exp(-4 * np.log(2) * ((rows - 20) ** 2 + (columns - 20) ** 2) / 2.5**2)
    image = 70 * shape / shape.sum()
    assert point_light(image, 2.5)[20, 20] == pytest.approx(70, rel=1e-3)
    image[20, 21] = np.nan
    assert point_light(image, 2.5)[20, 20] == pytest.approx(70, rel=1e-3)
    image[18:23, 18:23] = np.nan
    assert np.isnan(point_light(image, 2.5)[20, 20])


def test_factors_are_in_the_unit_of_the_maps():
    """60 µJy from the search are 0.05 units in the maps, or 0.04 if single images were limited."""
    values = factors(60, 1200, 0.05)
    assert values.min() == pytest.approx(0.35)
    assert values.max() == pytest.approx(20)
    assert np.mean(values < 1.61) == pytest.approx(0.8, abs=0.02)
    assert factors(60, 1200, 0.04).min() == pytest.approx(0.35 * 1.25)
