from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from conftest import IMAGE, PLACE, Archive, complete_image, photo
from test_images import FIELD, OTHER

from faintpath import cli, images, options
from faintpath.archive import ArchiveError, ImageEntry
from faintpath.exposure import Exposure
from faintpath.field import load_field
from faintpath.marks import star_tables, whereabouts, world_table
from faintpath.motion import AU, dynamical_time, earth, sun
from faintpath.square import SquareField
from faintpath.stars import Stars
from faintpath.worlds import World


def stars_at(ra: list[float], dec: list[float]) -> Stars:
    count = len(ra)
    zero, light = np.zeros(count), np.full(count, 12.0)
    numbers = np.arange(count) + 2**61 + 1  # too large for a float
    places = np.array(ra), np.array(dec)
    return Stars(numbers, *places, zero, zero, zero, zero, light, light, light, zero + 2016)


def world_at(exposure: Exposure, ra: float, dec: float, distance: float = 50.0) -> World:
    """Return a world that is seen at this place in one image, and stands still."""
    a, d = np.radians([ra, dec])
    towards = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    mjd = dynamical_time(exposure.mjd)
    here = earth(mjd) + exposure.spacecraft / AU
    days = np.floor(mjd) + np.arange(-12.0, 13.0)
    # It stands still in space, not beside the Sun.
    place = here + distance * towards - sun(days)
    return World("a world", days, place, np.gradient(place, days, axis=0), np.zeros((len(days), 2)))


def test_positions_outside_the_piece_are_left_out():
    exposure = photo(60000.0, 1).part(slice(20, 60), slice(10, 100))
    rows, columns = np.array([0, 39.4, 39.6, -0.4, -0.6, 5]), np.array([0, 89.4, 5, -0.4, 5, 90])
    place = exposure.wcs.all_pix2world(columns + exposure.column, rows + exposure.row, 0)

    found, places = exposure.inside(place[0], place[1])

    assert found.tolist() == [0, 1, 3]
    np.testing.assert_allclose(places, np.stack([rows, columns], 1)[found], atol=1e-6)
    far, none = exposure.inside(np.array([220.0, 41]), np.array([-5.0, 80]))
    assert len(far) == len(none) == 0


def test_stars_are_marked_where_a_viewer_expects_them():
    exposure = photo(60000.0, 1)
    ra, dec = (v.tolist() for v in exposure.wcs.all_pix2world([1000, 985.25], [1000, 1030.5], 0))
    tables = star_tables([exposure, exposure], stars_at([*ra, 41.0], [*dec, 5.0]), {"DR4"})

    catalogue, places = (fits.BinTableHDU.from_columns(t.columns) for t in tables)

    assert tables[0].header["CATALOG"] == "Gaia DR4"
    assert catalogue.data["ID"].tolist() == [2**61 + 1, 2**61 + 2]
    assert places.data["ID"].tolist() == [2**61 + 1, 2**61 + 2] * 2
    assert places.data["NUMBER"].tolist() == [1, 1, 2, 2]
    # A FITS viewer counts from 1.
    np.testing.assert_allclose(
        places.data["X"][:2], [1001 - exposure.column, 986.25 - exposure.column]
    )
    np.testing.assert_allclose(places.data["Y"][:2], [1001 - exposure.row, 1031.5 - exposure.row])


def test_worlds_are_marked_in_the_images_that_show_them():
    first, later = photo(60000.0, 1), photo(60004.0, 2)
    world = world_at(first, 40.01, 5.02)
    table = world_table([first, later], [world])

    assert table.data["NAME"].tolist()[0] == "a world"
    assert table.data["RA"][0] == pytest.approx(40.01, abs=1e-6)
    assert table.data["DEC"][0] == pytest.approx(5.02, abs=1e-6)
    assert table.data["DISTANCE"][0] == pytest.approx(50, abs=1e-6)
    row, column = first.pixel(np.array([40.01]), np.array([5.02]))[0]
    assert table.data["X"][0] == pytest.approx(column + 1, abs=1e-3)
    assert table.data["Y"][0] == pytest.approx(row + 1, abs=1e-3)
    assert whereabouts(world, [first]) == "a world: in 1 of 1 images, 50.00 to 50.00 AU away."


def test_a_world_that_is_elsewhere_is_not_marked():
    exposure = photo(60000.0, 1)
    world = world_at(exposure, 90.0, -20.0)
    assert len(world_table([exposure], [world]).data) == 0
    assert "none of the images" in whereabouts(world, [exposure])
    assert "90.0000 -20.0000" in whereabouts(world, [exposure])


def test_without_images_there_are_empty_tables():
    world = world_at(photo(60000.0, 1), 40, 5)
    assert [len(t.data) for t in star_tables([], stars_at([40.0], [5.0]), {"DR3"})] == [0, 0]
    assert len(world_table([], [world]).data) == 0
    assert "no images" in whereabouts(world, [])


@pytest.fixture
def filled(archive: Archive, stored: bytes, monkeypatch: pytest.MonkeyPatch) -> Archive:
    """Return an archive with two images, and a catalogue with one star in the middle."""
    archive.put(IMAGE, stored)
    archive.put(OTHER, complete_image(2))
    entries = [ImageEntry(60900.5, 2, IMAGE), ImageEntry(60900.5, 2, OTHER)]
    monkeypatch.setattr(options, "find_images", lambda *_, **__: entries)

    def stars(field: SquareField, faintest: float) -> tuple[Stars, set[str]]:
        assert field == FIELD
        assert faintest == 16.5
        return stars_at([PLACE[0]], [PLACE[1]]), {"DR3"}

    def world(name: str, mjd: np.ndarray) -> World:
        assert name == "a world"
        assert mjd.tolist() == pytest.approx([60900.5 + 69.184 / 86400] * 2)
        return world_at(load_field([IMAGE], FIELD).pieces[0].exposure, PLACE[0] + 0.02, PLACE[1])

    monkeypatch.setattr(images, "field_stars", stars)
    monkeypatch.setattr(images, "known_world", world)
    return archive


@pytest.mark.usefixtures("filled")
def test_command_stores_the_marks(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    target = tmp_path / "field.fits"
    call = ["images", "150", "2", "--stars", "16.5", "--worlds", " a world,", "--save", str(target)]
    assert cli.main(call) == 0

    said = capsys.readouterr().out
    assert "1 stars marked, from Gaia DR3." in said
    assert "a world: in 2 of 2 images" in said
    with fits.open(target) as file:
        assert [layer.name for layer in file][-3:] == ["STARS", "STAR_PLACES", "WORLD_PLACES"]
        star, world = file["STAR_PLACES"].data[1], file["WORLD_PLACES"].data[1]
        place = fits.getheader(target, "IMAGE", 2)
    assert (star["X"], star["Y"]) == pytest.approx((place["CRPIX1"], place["CRPIX2"]), abs=1e-3)
    assert star["X"] - world["X"] == pytest.approx(
        0.02 * 3600 / 6.15 * np.cos(np.radians(2)), abs=0.01
    )


def test_command_stops_before_loading_when_marks_are_impossible(
    filled: Archive,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    assert cli.main(["images", "150", "2", "--stars"]) == 2
    assert "--save" in capsys.readouterr().err

    def broken(*_: object) -> None:
        raise ArchiveError("no archive has sent the stars")

    monkeypatch.setattr(images, "field_stars", broken)
    assert cli.main(["images", "150", "2", "--stars", "--save", str(tmp_path / "x.fits")]) == 1
    assert "no archive has sent" in capsys.readouterr().err
    assert not filled.requests
