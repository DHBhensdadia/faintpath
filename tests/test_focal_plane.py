from dataclasses import replace

import numpy as np
import pytest
from conftest import photo
from real_sky_maps import SKY_MAPS, sky_map

from faintpath.focal_plane import (
    BENT,
    CORNERS,
    bend,
    detector_map,
    directions,
    frames,
    pixels,
    pointings,
    shifted,
    shifts,
)

ROWS, COLUMNS = (g.ravel() for g in np.meshgrid(*[np.linspace(-0.5, 2039.5, 9)] * 2, indexing="ij"))
PLACES = np.stack([ROWS, COLUMNS], axis=-1)
STRANGE = "2026W16_1A_0108_4", 6
"""NASA's sky map of this image is up to ten pixels off."""
SLIGHTLY = "2025W25_1B_0140_4", 6
"""And this one by one pixel."""


def corners(exposure: str) -> np.ndarray:
    """Return the corners of six real images, from NASA's sky maps."""
    found = np.full((1, 6, 4, 3), np.nan)
    for detector in range(1, 7):
        sky = sky_map(exposure, detector)
        found[0, detector - 1] = directions(*sky.all_pix2world(CORNERS[:, 1], CORNERS[:, 0], 0))
    return found


@pytest.mark.parametrize("exposure", SKY_MAPS)
def test_direction_and_turn_tell_the_pixel_of_every_place(exposure: str):
    axes = frames(*pointings(corners(exposure)))[0]

    for detector in range(1, 7):
        if (exposure, detector) == STRANGE:
            continue
        seen = directions(*sky_map(exposure, detector).all_pix2world(COLUMNS, ROWS, 0)) @ axes.T
        found = pixels(seen)[:, detector - 1]
        assert np.hypot(*(found - PLACES).T).max() < 1.2
        assert np.median(np.hypot(*(found - PLACES).T)) < 0.4


def test_an_image_with_a_strange_sky_map_gets_its_own_shift():
    exposure, detector = STRANGE
    known = corners(exposure)
    axes = frames(*pointings(known))
    shift = shifts(known, axes)[0]
    seen = directions(*sky_map(exposure, detector).all_pix2world(COLUMNS, ROWS, 0)) @ axes[0].T
    found = pixels(seen)[:, detector - 1]

    assert abs(shift[detector - 1]).max() > 5
    assert abs(np.delete(shift, detector - 1, axis=0)).max() < 0.5, "it must not turn the others"
    repaired = shifted(found[None], shift[detector - 1][None])[0]
    before, after = (np.hypot(*(p - PLACES).T).max() for p in (found, repaired))
    assert after < before / 2
    np.testing.assert_allclose(repaired[[0, 8, 80, 72]], CORNERS, atol=0.06)


@pytest.mark.parametrize("exposure", SKY_MAPS)
def test_only_a_wrong_sky_map_is_bent(exposure: str):
    for detector in range(1, 7):
        header = sky_map(exposure, detector).to_header(relax=True).tostring()
        image = replace(photo(60000, 1, detector), header=header)

        if (exposure, detector) in {STRANGE, SLIGHTLY}:
            assert bend(image) > 2 * BENT
        else:
            assert bend(image) < 0.7 * BENT


def test_the_pointing_is_found_everywhere_in_the_sky():
    rng = np.random.default_rng(1)
    ra, roll = rng.uniform(0, 360, (2, 200))
    dec = np.concatenate([np.degrees(np.arcsin(rng.uniform(-1, 1, 198))), [89.9999, -89.9999]])
    places = detector_map().corners @ frames(ra, dec, roll)[:, None]
    places[::3, 2:] = np.nan  # exposures with only two images

    found = pointings(places)

    np.testing.assert_allclose(frames(*found), frames(ra, dec, roll), atol=1e-9)
    np.testing.assert_allclose(found[1], dec, atol=1e-7)


def test_the_axes_point_to_where_they_should():
    x, y, z = frames(np.array(30.0), np.array(0.0), np.array(90.0))

    np.testing.assert_allclose(z, directions(np.array(30.0), np.array(0.0)), atol=1e-12)
    np.testing.assert_allclose(y, directions(np.array(120.0), np.array(0.0)), atol=1e-12)
    np.testing.assert_allclose(x, np.cross(y, z), atol=1e-12)


def test_nothing_is_seen_behind_the_telescope():
    assert np.isnan(pixels(np.array([[0.05, 0.0, -1.0]]))).all()
