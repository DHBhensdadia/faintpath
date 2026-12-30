from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from artificial_sky import Sky, bent
from astropy.wcs.utils import proj_plane_pixel_area
from conftest import photo, wavelength_table

from faintpath.exposure import Exposure
from faintpath.flags import Flag


@pytest.fixture
def exposure() -> Exposure:
    table = wavelength_table().data[0]
    return replace(
        photo(60000, 1),
        wavelength_rows=table["Y"],
        wavelength_columns=table["X"],
        wavelengths=table["VALUES"],
        row=60,
        column=30,
    )


def test_flags_that_mark_faint_objects_and_stars_reject_nothing(exposure: Exposure):
    flags = exposure.flags.copy()
    flags[0, :4] = Flag.OUTLIER, Flag.SOURCE, Flag.FULLSAMPLE, Flag.OUTLIER | Flag.SOURCE
    flags[1, :4] = Flag.HOT, Flag.HOT | Flag.OUTLIER, Flag.TRANSIENT, 1 << 5
    image, variance = exposure.image.copy(), exposure.variance.copy()
    image[1, 4], variance[1, 5], variance[1, 6] = np.nan, 0, np.nan

    good = replace(exposure, image=image, flags=flags, variance=variance).usable()

    assert good[0].all()
    assert not good[1, :7].any()
    assert good.sum() == good.size - 7


def test_wavelengths_follow_the_table_which_counts_pixels_from_one(exposure: Exposure):
    waves = exposure.approximate_wavelengths()

    row, column = 60 + 1 + np.arange(151)[:, None], 30 + 1 + np.arange(151)
    np.testing.assert_allclose(waves[..., 0], 1.1 + 0.002 * row + 1e-5 * column, atol=1e-6)
    np.testing.assert_allclose(waves[..., 1], waves[..., 0] / 40, atol=1e-6)


def test_pixel_areas_belong_to_the_sky_map(exposure: Exposure):
    areas = exposure.pixel_areas()

    assert areas.shape == exposure.image.shape
    rows, columns = np.mgrid[60:211, 30:181]
    away = np.hypot(rows - 1000, columns - 1000) * 6.15 / 3600  # degrees on the flat map
    flat = proj_plane_pixel_area(exposure.wcs) * 3600**2
    np.testing.assert_allclose(areas, flat * np.cos(np.arctan(np.radians(away))) ** 3, rtol=1e-6)


def test_a_part_keeps_its_place_in_the_sky(exposure: Exposure):
    part = exposure.part(slice(20, 50), slice(40, 80))

    assert part.image.shape == part.flags.shape == part.variance.shape == (30, 40)
    np.testing.assert_array_equal(part.image, exposure.image[20:50, 40:80])
    place = np.array([40.01]), np.array([5.01])
    moved = np.array([20, 40])
    np.testing.assert_allclose(part.pixel(*place) + moved, exposure.pixel(*place))


def test_other_flags_leave_the_rest_as_it_is(exposure: Exposure):
    flags = exposure.flags | int(Flag.CROSSTALK)

    before = exposure.marked(flags)
    relation = exposure.wcs
    after = exposure.marked(flags)

    for other in (before, after):
        np.testing.assert_array_equal(other.flags, flags)
        assert other.image is exposure.image
        assert not np.array_equal(other.flags, exposure.flags)
    assert "wcs" not in vars(before)
    assert after.wcs is relation  # not calculated again


def test_positions_far_away_from_the_image_have_no_pixel():
    exposure = bent(Sky.empty().image(0, 60000).exposure)
    inside = np.array([[3.0, 5.0], [40.0, 60.0]])
    ra, dec = exposure.position(inside)
    far = np.random.default_rng(2).uniform([[60], [-90]], [[380], [90]], (2, 50))

    places = exposure.pixel(np.append(ra, far[0]), np.append(dec, far[1]))

    np.testing.assert_allclose(places[:2], inside, atol=1e-3)
    assert np.isnan(places[2:]).all()
    assert np.isnan(exposure.pixel(*far)).all()


def test_a_stored_piece_is_the_same_and_older_files_can_be_read(exposure: Exposure, tmp_path: Path):
    path = tmp_path / "piece.npz"
    replace(exposure, version='"abc"').save(path)
    assert Exposure.load(path).version == '"abc"'

    with np.load(path) as stored:
        np.savez(path, **{name: stored[name] for name in stored.files if name != "version"})
    older = Exposure.load(path)
    assert older.version == ""
    np.testing.assert_array_equal(older.image, exposure.image)
