from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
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


def test_a_part_keeps_its_place_in_the_sky(exposure: Exposure):
    part = exposure.part(slice(20, 50), slice(40, 80))

    assert part.image.shape == part.flags.shape == part.variance.shape == (30, 40)
    np.testing.assert_array_equal(part.image, exposure.image[20:50, 40:80])
    place = np.array([40.01]), np.array([5.01])
    moved = np.array([20, 40])
    np.testing.assert_allclose(part.pixel(*place) + moved, exposure.pixel(*place))


def test_a_stored_piece_is_the_same_and_older_files_can_be_read(exposure: Exposure, tmp_path: Path):
    path = tmp_path / "piece.npz"
    replace(exposure, version='"abc"').save(path)
    assert Exposure.load(path).version == '"abc"'

    with np.load(path) as stored:
        np.savez(path, **{name: stored[name] for name in stored.files if name != "version"})
    older = Exposure.load(path)
    assert older.version == ""
    np.testing.assert_array_equal(older.image, exposure.image)
